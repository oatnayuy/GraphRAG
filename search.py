from __future__ import annotations

import json
import logging
from typing import Protocol, overload

from extract_graph import _extract_json_text
from graph_store import (
    CommunityReport,
    EntityNeighborhood,
    EntityRecord,
    Neo4jGraphStore,
)
from llm_client import SiliconFlowClient
from models import Chunk, GraphTriple


logger = logging.getLogger(__name__)


class EntityVectorStoreProtocol(Protocol):
    def search(self, query_embedding: list[float], *, top_k: int = 5) -> list[EntityRecord]:
        ...


# ---------------------------------------------------------------------------
# contexts 收集
#
# RAGAS 评估需要 retrieved_contexts: list[str]——也就是"喂给 LLM 的每一条独立证据"。
# 我们把 GraphRAG 真实用到的三类证据都拆成独立字符串：原文 chunk、图谱三元组、
# 社区摘要。这样 RAGAS 的 context precision / recall 才能反映 GraphRAG 的全部检索
# 收益，而不是只看原文 chunk（那样体现不出图谱和社区摘要的价值）。
# ---------------------------------------------------------------------------


def _triples_to_context(triples: list[GraphTriple]) -> str:
    lines = [
        f"{t.source} -[{t.relation}]-> {t.target}"
        + (f"（{t.evidence}）" if t.evidence else "")
        for t in triples
    ]
    return "图谱关系:\n" + "\n".join(lines)


def _report_to_context(report: CommunityReport) -> str:
    findings = "；".join(report.key_findings) if report.key_findings else ""
    parts = [f"社区[{report.title}]摘要: {report.summary}"]
    if findings:
        parts.append(f"关键发现: {findings}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Local Search
# ---------------------------------------------------------------------------

LOCAL_SEARCH_SYSTEM_PROMPT = (
    "你是基于本地知识图谱回答问题的助手。给定的上下文包含三类信息："
    "实体卡片、与实体相关的关系、所属社区的背景摘要、以及原始文本片段。"
    "请优先使用给定证据，不要编造来源；如果证据不足，请直接说明。"
)


@overload
def local_search(
    *,
    question: str,
    llm_client: SiliconFlowClient,
    entity_vector_store: EntityVectorStoreProtocol,
    graph_store: Neo4jGraphStore,
    seed_top_k: int = ...,
    hops: int = ...,
    triple_limit: int = ...,
    embedding_dimensions: int | None = ...,
    return_contexts: bool = False,
) -> str:
    ...


@overload
def local_search(
    *,
    question: str,
    llm_client: SiliconFlowClient,
    entity_vector_store: EntityVectorStoreProtocol,
    graph_store: Neo4jGraphStore,
    seed_top_k: int = ...,
    hops: int = ...,
    triple_limit: int = ...,
    embedding_dimensions: int | None = ...,
    return_contexts: bool = True,
) -> tuple[str, list[str]]:
    ...


def local_search(
    *,
    question: str,
    llm_client: SiliconFlowClient,
    entity_vector_store: EntityVectorStoreProtocol,
    graph_store: Neo4jGraphStore,
    seed_top_k: int = 5,
    hops: int = 1,
    triple_limit: int = 30,
    embedding_dimensions: int | None = None,
    return_contexts: bool = False,
) -> str | tuple[str, list[str]]:
    """Local Search：围绕具体实体的局部问答。

    流程：
    1. 把问题向量化，在实体向量库里找种子实体
    2. 对每个种子实体拉邻居 + 关系 + 所属社区报告
    3. 反查关系涉及的原文 chunk
    4. 组装"实体卡 + 关系列表 + 社区摘要 + 原文"四区上下文
    5. LLM 生成答案

    return_contexts=True 时额外返回拆分后的证据列表，供 RAGAS 评估用。
    """

    logger.info(
        "Local Search 开始: question=%r seed_top_k=%s hops=%s triple_limit=%s",
        question,
        seed_top_k,
        hops,
        triple_limit,
    )

    logger.info("Local 阶段 1/6: 问题向量化")
    query_embedding = llm_client.embed_text(question, dimensions=embedding_dimensions)

    logger.info("Local 阶段 2/6: 实体向量召回 top_k=%s", seed_top_k)
    seeds = entity_vector_store.search(query_embedding, top_k=seed_top_k)
    logger.info(
        "Local 种子实体: count=%s names=%s",
        len(seeds),
        [e.name for e in seeds],
    )

    logger.info("Local 阶段 3/6: 图邻域扩展 hops=%s triple_limit=%s", hops, triple_limit)
    neighborhoods: list[EntityNeighborhood] = []
    for seed in seeds:
        neighborhood = graph_store.get_entity_neighborhood(
            seed.normalized_name,
            hops=hops,
            triple_limit=triple_limit,
        )
        if neighborhood is not None:
            neighborhoods.append(neighborhood)
            logger.info(
                "Local 图邻域: seed=%s type=%s community=%s neighbors=%s triples=%s chunks=%s",
                neighborhood.seed.name,
                neighborhood.seed.type,
                neighborhood.seed.community_id,
                len(neighborhood.neighbors),
                len(neighborhood.triples),
                len(neighborhood.chunk_ids),
            )
        else:
            logger.info(
                "Local 图邻域: seed=%s normalized=%s 未在 Neo4j 命中",
                seed.name,
                seed.normalized_name,
            )
    logger.info(
        "Local 图邻域扩展完成: seeds=%s neighborhoods=%s",
        len(seeds),
        len(neighborhoods),
    )

    community_ids = {
        nb.seed.community_id
        for nb in neighborhoods
        if nb.seed.community_id is not None and nb.seed.community_id >= 0
    }
    logger.info("Local 阶段 4/6: 社区报告读取 candidate_ids=%s", sorted(community_ids))
    community_reports: list[CommunityReport] = []
    for cid in community_ids:
        report = graph_store.get_community_report(cid)
        if report is not None:
            community_reports.append(report)
            logger.info(
                "Local 社区报告: cid=%s title=%r entity_count=%s",
                report.community_id,
                report.title,
                report.entity_count,
            )
        else:
            logger.info("Local 社区报告: cid=%s 未找到报告", cid)
    logger.info(
        "Local 命中社区报告: count=%s ids=%s",
        len(community_reports),
        [r.community_id for r in community_reports],
    )

    chunk_ids = sorted({cid for nb in neighborhoods for cid in nb.chunk_ids})
    logger.info("Local 阶段 5/6: 原文 chunk 反查 candidate_ids=%s", len(chunk_ids))
    logger.debug("Local 候选 chunk ids: %s", chunk_ids)
    chunks = graph_store.get_chunks_by_ids(chunk_ids)
    logger.info(
        "Local 反查 chunks: count=%s ids=%s",
        len(chunks),
        [chunk.chunk_id for chunk in chunks],
    )

    context = _build_local_context(
        question=question,
        neighborhoods=neighborhoods,
        community_reports=community_reports,
        chunks=chunks,
    )
    logger.info(
        "Local 上下文组装: neighborhoods=%s communities=%s triples=%s chunks=%s chars=%s",
        len(neighborhoods),
        len(community_reports),
        _count_unique_triples(neighborhoods),
        len(chunks),
        len(context),
    )
    messages = [
        {"role": "system", "content": LOCAL_SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": f"问题：{question}\n\n证据上下文：\n{context}"},
    ]
    logger.info("Local 阶段 6/6: LLM 生成答案")
    answer = llm_client.chat(messages, temperature=0.0)
    logger.info("Local Search 完成: answer_chars=%s", len(answer))

    if not return_contexts:
        return answer

    contexts: list[str] = [chunk.text for chunk in chunks]
    all_triples = [triple for nb in neighborhoods for triple in nb.triples]
    if all_triples:
        contexts.append(_triples_to_context(all_triples))
    contexts.extend(_report_to_context(report) for report in community_reports)
    return answer, contexts


def _count_unique_triples(neighborhoods: list[EntityNeighborhood]) -> int:
    seen_triple_keys: set[tuple[str, str, str]] = set()
    for nb in neighborhoods:
        for triple in nb.triples:
            seen_triple_keys.add((triple.source, triple.relation, triple.target))
    return len(seen_triple_keys)


def _build_local_context(
    *,
    question: str,
    neighborhoods: list[EntityNeighborhood],
    community_reports: list[CommunityReport],
    chunks: list[Chunk],
) -> str:
    parts: list[str] = []

    parts.append("【种子实体与邻居】")
    if neighborhoods:
        for index, nb in enumerate(neighborhoods, start=1):
            neighbor_names = ", ".join(n.name for n in nb.neighbors) or "无"
            parts.append(
                f"{index}. {nb.seed.name} ({nb.seed.type}) "
                f"[community={nb.seed.community_id}]\n   邻居: {neighbor_names}"
            )
    else:
        parts.append("未命中实体。")

    parts.append("\n【实体间关系】")
    all_triples: list[GraphTriple] = []
    seen_triple_keys: set[tuple[str, str, str]] = set()
    for nb in neighborhoods:
        for triple in nb.triples:
            key = (triple.source, triple.relation, triple.target)
            if key in seen_triple_keys:
                continue
            seen_triple_keys.add(key)
            all_triples.append(triple)
    if all_triples:
        for index, triple in enumerate(all_triples, start=1):
            evidence = f"\n   证据: {triple.evidence}" if triple.evidence else ""
            parts.append(
                f"{index}. {triple.source} -[{triple.relation}]-> {triple.target}{evidence}"
            )
    else:
        parts.append("无相关关系。")

    parts.append("\n【相关社区背景】")
    if community_reports:
        for index, report in enumerate(community_reports, start=1):
            findings = "\n   - ".join(report.key_findings) if report.key_findings else "无"
            parts.append(
                f"{index}. {report.title} (cid={report.community_id})\n"
                f"   摘要: {report.summary}\n"
                f"   关键点:\n   - {findings}"
            )
    else:
        parts.append("无相关社区报告。")

    parts.append("\n【原文证据】")
    if chunks:
        for index, chunk in enumerate(chunks, start=1):
            heading = " / ".join(
                item for item in [chunk.section, chunk.subsection, chunk.subsubsection] if item
            )
            parts.append(
                f"{index}. 来源: {chunk.source_file} ({chunk.chunk_id}) {heading}\n"
                f"内容:\n{chunk.text}"
            )
    else:
        parts.append("无原文证据。")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Global Search
# ---------------------------------------------------------------------------

GLOBAL_MAP_SYSTEM_PROMPT = """你是 Global Search 的 Map 阶段助手。给定一份社区报告和一个问题，
判断这份报告对回答问题能做出多大贡献，并写出能用上的关键信息。

要求：
1. 只输出 JSON，不要输出解释。
2. score 是 0~100 的整数，0 表示完全无关。
3. partial_answer 是用这份报告能贡献的关键信息片段。如果完全无关请留空字符串。

输出格式：
{
  "score": 80,
  "partial_answer": "..."
}
"""

GLOBAL_REDUCE_SYSTEM_PROMPT = (
    "你是 Global Search 的 Reduce 阶段助手。给定一个问题和若干来自不同社区的部分答案，"
    "请综合它们生成最终答案。优先使用给定材料，不要编造来源；如果信息不足请直接说明。"
)


def global_search(
    *,
    question: str,
    llm_client: SiliconFlowClient,
    graph_store: Neo4jGraphStore,
    min_score: int = 30,
    max_reports_in_reduce: int = 10,
    return_contexts: bool = False,
) -> str | tuple[str, list[str]]:
    """Global Search：聚合性、主题性问题。

    Map-Reduce 范式：
    - Map：对每份社区报告让 LLM 评分 + 写部分答案
    - Reduce：把高分部分答案拼起来让 LLM 综合

    return_contexts=True 时额外返回参与 reduce 的部分答案列表，供 RAGAS 评估用。
    """

    reports = graph_store.list_community_reports()
    logger.info("Global 候选社区报告: %s", len(reports))
    if not reports:
        msg = "图谱中尚未生成社区报告，无法执行 Global Search。请先运行 ingest。"
        return (msg, []) if return_contexts else msg

    partial_answers: list[tuple[int, int, str]] = []  # (cid, score, text)
    for report in reports:
        try:
            score, partial = _map_one_report(llm_client, question, report)
        except Exception as exc:
            logger.exception("Map 阶段失败: cid=%s error=%s", report.community_id, exc)
            continue
        if score >= min_score and partial:
            partial_answers.append((report.community_id, score, partial))
            logger.info("Map 命中: cid=%s score=%s", report.community_id, score)

    if not partial_answers:
        msg = "没有任何社区报告与该问题足够相关，可能问题与文档主题无关或文档尚未充分覆盖。"
        return (msg, []) if return_contexts else msg

    partial_answers.sort(key=lambda item: item[1], reverse=True)
    selected = partial_answers[:max_reports_in_reduce]

    reduce_payload = "\n\n".join(
        f"[社区 {cid} | 评分 {score}]\n{text}" for cid, score, text in selected
    )
    messages = [
        {"role": "system", "content": GLOBAL_REDUCE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"问题：{question}\n\n来自各社区的部分答案：\n{reduce_payload}",
        },
    ]
    answer = llm_client.chat(messages, temperature=0.0)

    if not return_contexts:
        return answer
    contexts = [text for _cid, _score, text in selected]
    return answer, contexts


def _map_one_report(
    llm_client: SiliconFlowClient,
    question: str,
    report: CommunityReport,
) -> tuple[int, str]:
    findings = "\n- ".join(report.key_findings) if report.key_findings else "无"
    user_prompt = (
        f"问题：{question}\n\n"
        f"社区报告：\n"
        f"标题: {report.title}\n"
        f"摘要: {report.summary}\n"
        f"关键发现:\n- {findings}"
    )
    raw = llm_client.chat(
        [
            {"role": "system", "content": GLOBAL_MAP_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    payload_text = _extract_json_text(raw)
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return 0, ""
    if not isinstance(payload, dict):
        return 0, ""
    score_raw = payload.get("score", 0)
    try:
        score = int(score_raw)
    except (TypeError, ValueError):
        score = 0
    partial = str(payload.get("partial_answer", "")).strip()
    return score, partial


# ---------------------------------------------------------------------------
# DRIFT Search（简化版：Global → 抽关键实体 → Local → 综合）
# ---------------------------------------------------------------------------

DRIFT_KEY_ENTITY_SYSTEM_PROMPT = """你是 DRIFT Search 的中间阶段助手。给定一个问题和初步答案，
请从初步答案中挑出 2~4 个最值得深入挖掘的关键实体（人物/组织/产品/事件等）。

要求：
1. 只输出 JSON，不要输出解释。
2. 只挑实际出现在初步答案里的实体名字。
3. 优先选与问题最相关的实体。

输出格式：
{
  "entities": ["实体A", "实体B"]
}
"""

DRIFT_FINAL_SYSTEM_PROMPT = (
    "你是 DRIFT Search 的最终综合助手。给定一个问题、来自 Global 的全局视角答案、"
    "和来自 Local 的若干实体细节，请综合两者，给出既有全局结构又有细节支撑的最终答案。"
    "不要编造来源；如果某些信息冲突，请如实指出。"
)


def drift_search(
    *,
    question: str,
    llm_client: SiliconFlowClient,
    entity_vector_store: EntityVectorStoreProtocol,
    graph_store: Neo4jGraphStore,
    seed_top_k: int = 3,
    hops: int = 1,
    triple_limit: int = 20,
    min_score: int = 30,
    embedding_dimensions: int | None = None,
    return_contexts: bool = False,
) -> str | tuple[str, list[str]]:
    """简化版 DRIFT：用 Global 找方向，再对方向里的关键实体做 Local。

    完整版 DRIFT 是迭代式：Global → 子问题 → Local → 检查是否充分 → 再迭代。
    这里只做一轮，足够展示"先粗后细、由全局漂移到局部"的思路。

    return_contexts=True 时额外返回全局 + 局部两部分证据，供 RAGAS 评估用。
    """

    logger.info("DRIFT 阶段 1: Global Search")
    global_answer, global_contexts = global_search(
        question=question,
        llm_client=llm_client,
        graph_store=graph_store,
        min_score=min_score,
        return_contexts=True,
    )

    logger.info("DRIFT 阶段 2: 提取关键实体")
    key_entity_names = _extract_key_entities(llm_client, question, global_answer)
    logger.info("DRIFT 关键实体: %s", key_entity_names)

    local_findings: list[tuple[str, str]] = []
    if key_entity_names:
        query_text = " ".join(key_entity_names) + " " + question
        query_embedding = llm_client.embed_text(query_text, dimensions=embedding_dimensions)
        candidate_seeds = entity_vector_store.search(query_embedding, top_k=seed_top_k * 2)
        candidate_by_norm = {seed.normalized_name: seed for seed in candidate_seeds}

        for name in key_entity_names:
            # 用 LLM 抽出的名字做模糊匹配：先精确，再做包含/被包含。
            seed = _match_entity_by_name(name, candidate_by_norm, candidate_seeds)
            if seed is None:
                continue
            neighborhood = graph_store.get_entity_neighborhood(
                seed.normalized_name,
                hops=hops,
                triple_limit=triple_limit,
            )
            if neighborhood is None:
                continue
            local_findings.append(
                (
                    seed.name,
                    _format_neighborhood_brief(neighborhood),
                )
            )
            if len(local_findings) >= seed_top_k:
                break

    logger.info("DRIFT 阶段 3: 综合")
    detail_payload = "\n\n".join(
        f"[实体: {name}]\n{detail}" for name, detail in local_findings
    ) or "未能提取到任何关键实体的细节。"
    messages = [
        {"role": "system", "content": DRIFT_FINAL_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"问题：{question}\n\n"
                f"【全局视角答案】\n{global_answer}\n\n"
                f"【关键实体细节】\n{detail_payload}"
            ),
        },
    ]
    answer = llm_client.chat(messages, temperature=0.0)

    if not return_contexts:
        return answer
    # DRIFT 的证据 = 全局视角（社区部分答案）+ 局部细节（关键实体邻域）
    contexts = list(global_contexts)
    contexts.extend(f"实体[{name}]的图谱邻域:\n{detail}" for name, detail in local_findings)
    return answer, contexts


def _extract_key_entities(
    llm_client: SiliconFlowClient,
    question: str,
    global_answer: str,
) -> list[str]:
    raw = llm_client.chat(
        [
            {"role": "system", "content": DRIFT_KEY_ENTITY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"问题：{question}\n\n初步答案：\n{global_answer}",
            },
        ],
        temperature=0.0,
    )
    payload_text = _extract_json_text(raw)
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []
    names_raw = payload.get("entities", [])
    if not isinstance(names_raw, list):
        return []
    return [str(name).strip() for name in names_raw if str(name).strip()]


def _match_entity_by_name(
    name: str,
    candidate_by_norm: dict[str, EntityRecord],
    candidates: list[EntityRecord],
) -> EntityRecord | None:
    """把 LLM 抽出的名字匹配到向量库找到的候选实体上。

    顺序：精确匹配 normalized_name → 名称字符串相互包含 → 第一个候选兜底。
    简化匹配，避免再发一次向量请求。
    """

    from extract_graph import normalize_entity_name

    normalized = normalize_entity_name(name)
    if normalized in candidate_by_norm:
        return candidate_by_norm[normalized]
    for candidate in candidates:
        if normalized in candidate.normalized_name or candidate.normalized_name in normalized:
            return candidate
    return None


def _format_neighborhood_brief(neighborhood: EntityNeighborhood) -> str:
    neighbors = ", ".join(n.name for n in neighborhood.neighbors) or "无"
    triples_text = "\n".join(
        f"  - {t.source} -[{t.relation}]-> {t.target}"
        for t in neighborhood.triples[:10]
    ) or "  无"
    return (
        f"类型: {neighborhood.seed.type}, 社区: {neighborhood.seed.community_id}\n"
        f"邻居: {neighbors}\n"
        f"关系（节选）:\n{triples_text}"
    )
