from __future__ import annotations

import json
import logging
import re
from typing import Any

from extract_graph import _extract_json_text
from graph_store import CommunityReport, EntityRecord, Neo4jGraphStore
from llm_client import SiliconFlowClient
from models import GraphTriple


logger = logging.getLogger(__name__)


COMMUNITY_REPORT_SYSTEM_PROMPT = """你是社区摘要助手。给定一组实体和它们之间的关系，请生成一份社区报告。

要求：
1. 只输出 JSON，不要输出解释。
2. title 用一个短语概括这个社区的主题，10 字以内。
3. summary 用一段话总结这个社区里的实体和它们的关系结构，覆盖关键人物/事件/概念，约 100~200 字。
4. key_findings 列 3~6 条关键发现，每条是一句简短陈述。
5. 不要编造给定材料以外的信息。

输出格式：
{
  "title": "投资方阵营",
  "summary": "...",
  "key_findings": ["发现1", "发现2", "发现3"]
}
"""


def detect_communities(graph_store: Neo4jGraphStore) -> dict[str, int]:
    """从 Neo4j 导出实体图，跑 Louvain 社区检测，把 community_id 写回。

    Louvain 是基于模块度优化的贪心算法，把"内部连接密集、跨社区稀疏"的子图聚成簇。
    networkx 自带实现，不需要额外引入 igraph。

    返回 {normalized_name: community_id}，调用方可以用它做后续处理。
    """

    try:
        import networkx as nx
    except ImportError as exc:
        raise RuntimeError("缺少 networkx 依赖，请先安装: pip install networkx") from exc

    entities, edges = graph_store.export_entity_graph()
    logger.info("图谱导出: entities=%s edges=%s", len(entities), len(edges))

    if not entities:
        logger.warning("图谱为空，跳过社区检测")
        return {}

    graph = nx.Graph()
    for entity in entities:
        graph.add_node(entity.normalized_name)
    for source, target, weight in edges:
        if source == target:
            continue
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += weight
        else:
            graph.add_edge(source, target, weight=weight)

    # 孤立节点（没有任何关系的实体）单独归到一个特殊社区，避免下游误判
    isolated = list(nx.isolates(graph))
    if isolated:
        logger.info("孤立节点数: %s（将归入 -1 社区）", len(isolated))

    connected = graph.subgraph(n for n in graph.nodes if n not in isolated).copy()

    assignments: dict[str, int] = {}
    if connected.number_of_nodes() > 0:
        communities = nx.community.louvain_communities(connected, weight="weight", seed=42)
        for cid, members in enumerate(communities):
            for normalized_name in members:
                assignments[normalized_name] = cid
        logger.info("Louvain 检测完成: 社区数=%s", len(communities))

    for normalized_name in isolated:
        assignments[normalized_name] = -1

    graph_store.write_community_ids(assignments)
    logger.info("社区 ID 写回 Neo4j 完成: 实体数=%s", len(assignments))
    return assignments


def generate_community_reports(
    *,
    graph_store: Neo4jGraphStore,
    llm_client: SiliconFlowClient,
    min_size: int = 2,
) -> list[CommunityReport]:
    """对每个社区让 LLM 生成 title/summary/key_findings，存回 Neo4j。

    min_size 过滤掉只有 1 个实体的社区（通常是孤立节点或检测噪声），
    不值得花一次 LLM 调用。
    """

    assignments = _load_community_assignments(graph_store)
    community_ids = sorted({cid for cid in assignments.values() if cid >= 0})
    logger.info("准备生成社区报告: 候选社区数=%s", len(community_ids))

    reports: list[CommunityReport] = []
    for cid in community_ids:
        entities, triples = graph_store.fetch_community_members(cid)
        if len(entities) < min_size:
            logger.info("跳过过小的社区: cid=%s 实体数=%s", cid, len(entities))
            continue

        logger.info("生成社区报告: cid=%s 实体数=%s 关系数=%s", cid, len(entities), len(triples))
        try:
            report = _build_report_for_community(
                llm_client=llm_client,
                community_id=cid,
                entities=entities,
                triples=triples,
            )
        except Exception as exc:
            logger.exception("社区报告生成失败: cid=%s error=%s", cid, exc)
            continue

        graph_store.upsert_community_report(report)
        reports.append(report)

    logger.info("社区报告生成完成: 成功=%s", len(reports))
    return reports


def _load_community_assignments(graph_store: Neo4jGraphStore) -> dict[str, int]:
    """从 Neo4j 重新读 community_id（社区检测后即时返回的结果可以传入，
    但抽到独立函数可以让 generate_community_reports 也能单独跑）。
    """

    with graph_store.driver.session() as session:
        result = session.run(
            "MATCH (e:Entity) WHERE e.community_id IS NOT NULL RETURN e.normalized_name AS name, e.community_id AS cid"
        )
        return {record["name"]: record["cid"] for record in result}


def _build_report_for_community(
    *,
    llm_client: SiliconFlowClient,
    community_id: int,
    entities: list[EntityRecord],
    triples: list[GraphTriple],
) -> CommunityReport:
    user_prompt = _format_community_payload(community_id, entities, triples)
    raw = llm_client.chat(
        [
            {"role": "system", "content": COMMUNITY_REPORT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    title, summary, findings = _parse_report_response(raw)
    return CommunityReport(
        community_id=community_id,
        title=title or f"社区 {community_id}",
        summary=summary,
        key_findings=findings,
        entity_count=len(entities),
    )


def _format_community_payload(
    community_id: int,
    entities: list[EntityRecord],
    triples: list[GraphTriple],
) -> str:
    entity_lines = "\n".join(
        f"- {entity.name} ({entity.type})" for entity in entities
    )
    triple_lines = "\n".join(
        _format_triple_line(triple) for triple in triples
    )
    return (
        f"社区 ID: {community_id}\n\n"
        f"实体列表（{len(entities)} 个）:\n{entity_lines or '无'}\n\n"
        f"关系列表（{len(triples)} 条）:\n{triple_lines or '无'}"
    )


def _format_triple_line(triple: GraphTriple) -> str:
    evidence = f"  证据: {triple.evidence}" if triple.evidence else ""
    return f"- {triple.source} -[{triple.relation}]-> {triple.target}{evidence}"


def _parse_report_response(raw: str) -> tuple[str, str, list[str]]:
    json_text = _extract_json_text(raw)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        # 解析失败时退化为把原始文本当 summary，避免整批社区报告全部失败。
        return "", raw.strip()[:500], []

    if not isinstance(payload, dict):
        return "", "", []

    title = str(payload.get("title", "")).strip()
    summary = str(payload.get("summary", "")).strip()
    findings_raw: Any = payload.get("key_findings", [])
    findings: list[str] = []
    if isinstance(findings_raw, list):
        for item in findings_raw:
            text = str(item).strip()
            if text:
                findings.append(text)
    return title, summary, findings
