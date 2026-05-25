from __future__ import annotations

import json
import re
from typing import Any

from llm_client import SiliconFlowClient
from models import Chunk, Entity, GraphExtraction, Relation


FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


EXTRACTION_SYSTEM_PROMPT = """你是知识图谱抽取助手。请只基于用户提供的文本抽取实体和关系。

要求：
1. 只输出 JSON，不要输出解释。
2. entities 中的实体要来自原文，避免凭空补充。
3. relations 中的 source 和 target 必须能在 entities 中找到。
4. relation 用简短英文动词或蛇形命名，例如 uses、depends_on、differs_from。
5. evidence 写一句能支持该关系的原文证据或简短改写。

输出格式：
{
  "entities": [
    {"name": "RAG", "type": "Concept"}
  ],
  "relations": [
    {"source": "RAG", "relation": "uses", "target": "Embedding", "evidence": "..."}
  ]
}
"""


def extract_graph_from_chunk(client: SiliconFlowClient, chunk: Chunk) -> GraphExtraction:
    """调用 LLM 从一个 chunk 中抽取实体和关系。

    这个函数只负责单 chunk 抽取。批量重试、限速和进度显示放在 pipeline 层，
    这样外部服务策略不会污染抽取 prompt 和解析逻辑。
    """

    user_prompt = (
        f"来源文件: {chunk.source_file}\n"
        f"标题层级: {chunk.section} / {chunk.subsection} / {chunk.subsubsection}\n\n"
        f"文本:\n{chunk.text}"
    )
    raw = client.chat(
        [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return parse_graph_extraction_response(raw)


def parse_graph_extraction_response(raw: str) -> GraphExtraction:
    """解析 LLM 输出的实体关系 JSON。

    LLM 偶尔会把 JSON 包在 ```json 代码块里。这里先剥离 Markdown 包裹，
    再做 JSON 解析。解析失败时返回空结果，让 ingest 可以继续处理其他 chunk。
    """

    json_text = _extract_json_text(raw)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        return GraphExtraction(entities=[], relations=[])

    if not isinstance(payload, dict):
        return GraphExtraction(entities=[], relations=[])

    entities = _parse_entities(payload.get("entities", []))
    relations = _parse_relations(payload.get("relations", []))
    return GraphExtraction(entities=entities, relations=relations)


def _extract_json_text(raw: str) -> str:
    match = FENCED_JSON_RE.search(raw.strip())
    if match:
        return match.group(1).strip()
    return raw.strip()


def _parse_entities(items: Any) -> list[Entity]:
    if not isinstance(items, list):
        return []

    entities: list[Entity] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        entity_type = str(item.get("type", "Unknown")).strip() or "Unknown"
        if not name:
            continue

        normalized_name = normalize_entity_name(name)
        if normalized_name in seen:
            continue
        seen.add(normalized_name)
        entities.append(Entity(name=name, type=entity_type, normalized_name=normalized_name))

    return entities


def _parse_relations(items: Any) -> list[Relation]:
    if not isinstance(items, list):
        return []

    relations: list[Relation] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        relation = str(item.get("relation", "")).strip()
        target = str(item.get("target", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        if not source or not relation or not target:
            continue
        relations.append(
            Relation(
                source=source,
                relation=relation,
                target=target,
                evidence=evidence,
            )
        )

    return relations


def normalize_entity_name(name: str) -> str:
    """第一版实体归一化。

    这里只做大小写和空白归一，避免过早引入复杂别名系统。对中文实体来说，
    lower 基本无影响；对 OpenAI/openai 这类英文实体可以先合并。
    """

    return " ".join(name.strip().lower().split())
