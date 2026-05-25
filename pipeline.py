from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from chunking import split_markdown_documents
from community import detect_communities, generate_community_reports
from documents import load_markdown_documents
from extract_graph import extract_graph_from_chunk
from graph_store import EntityRecord, Neo4jGraphStore
from llm_client import SiliconFlowClient
from models import Chunk


logger = logging.getLogger(__name__)


class VectorStore(Protocol):
    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        ...


class EntityVectorStore(Protocol):
    @staticmethod
    def entity_to_text(entity: EntityRecord) -> str:
        ...

    def upsert_entities(
        self,
        entities: list[EntityRecord],
        embeddings: list[list[float]],
    ) -> None:
        ...


def ingest_documents(
    *,
    docs_dir: str | Path,
    doc_files: list[str] | None = None,
    llm_client: SiliconFlowClient,
    vector_store: VectorStore,
    entity_vector_store: EntityVectorStore,
    graph_store: Neo4jGraphStore,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    embedding_dimensions: int | None = None,
    embedding_batch_size: int = 32,
    community_min_size: int = 2,
) -> dict[str, int]:
    """A 模式 ingest 全流程。

    顺序：
    1. 读 Markdown 切分
    2. chunks 向量化 → Chroma
    3. chunks 写入 Neo4j
    4. LLM 抽实体关系 → Neo4j
    5. Louvain 社区检测 → community_id 写回 Entity
    6. 遍历社区，LLM 生成社区报告 → 写入 Community 节点
    7. 拉全量实体 → 向量化 → 写入 Chroma 实体 collection

    社区相关步骤（5-6）必须放在抽取（4）之后，因为它们读取的是 Neo4j 里聚合后的全图。
    实体向量化（7）放最后，确保向量库里只有真实存在的实体。
    """

    logger.info("开始读取 Markdown 文档: %s", docs_dir)
    documents = load_markdown_documents(docs_dir, include_files=doc_files)
    logger.info("文档读取完成: documents=%s", len(documents))
    if doc_files:
        logger.info("本次只处理指定 Markdown: %s", ", ".join(doc_files))

    chunks = split_markdown_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info("文档切分完成: chunks=%s", len(chunks))

    # 1) chunks 向量化
    chunk_embeddings = _embed_texts_in_batches(
        llm_client=llm_client,
        texts=[chunk.text for chunk in chunks],
        dimensions=embedding_dimensions,
        batch_size=embedding_batch_size,
        label="chunk",
    )
    vector_store.upsert_chunks(chunks, chunk_embeddings)
    logger.info("Chroma chunk 向量写入完成")

    # 2) Neo4j schema + chunk 节点
    graph_store.ensure_schema()
    graph_store.upsert_chunks(chunks)
    logger.info("Neo4j chunk 节点写入完成")

    # 3) LLM 抽实体关系
    relation_extractions = 0
    failed_extractions = 0
    for index, chunk in enumerate(chunks, start=1):
        logger.info("抽取实体关系: %s/%s chunk_id=%s", index, len(chunks), chunk.chunk_id)
        try:
            extraction = extract_graph_from_chunk(llm_client, chunk)
        except Exception as exc:
            failed_extractions += 1
            logger.exception("抽取失败: chunk_id=%s error=%s", chunk.chunk_id, exc)
            continue
        if extraction.entities or extraction.relations:
            relation_extractions += 1
        graph_store.upsert_extraction(chunk, extraction)
    logger.info(
        "实体关系抽取完成: 成功=%s 失败=%s", relation_extractions, failed_extractions
    )

    # 4) 社区检测
    assignments = detect_communities(graph_store)
    community_count = len({cid for cid in assignments.values() if cid >= 0})
    logger.info("社区检测完成: 非孤立社区数=%s", community_count)

    # 5) 社区摘要
    reports = generate_community_reports(
        graph_store=graph_store,
        llm_client=llm_client,
        min_size=community_min_size,
    )
    logger.info("社区报告生成完成: 报告数=%s", len(reports))

    # 6) 实体向量化
    entity_count = _vectorize_entities(
        graph_store=graph_store,
        entity_vector_store=entity_vector_store,
        llm_client=llm_client,
        dimensions=embedding_dimensions,
        batch_size=embedding_batch_size,
    )
    logger.info("实体向量化完成: 实体数=%s", entity_count)

    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "extracted_chunks": relation_extractions,
        "failed_extractions": failed_extractions,
        "communities": community_count,
        "community_reports": len(reports),
        "entities_vectorized": entity_count,
    }


def _vectorize_entities(
    *,
    graph_store: Neo4jGraphStore,
    entity_vector_store: EntityVectorStore,
    llm_client: SiliconFlowClient,
    dimensions: int | None,
    batch_size: int,
) -> int:
    entities, _ = graph_store.export_entity_graph()
    if not entities:
        return 0
    texts = [entity_vector_store.entity_to_text(entity) for entity in entities]
    embeddings = _embed_texts_in_batches(
        llm_client=llm_client,
        texts=texts,
        dimensions=dimensions,
        batch_size=batch_size,
        label="entity",
    )
    entity_vector_store.upsert_entities(entities, embeddings)
    return len(entities)


def _embed_texts_in_batches(
    *,
    llm_client: SiliconFlowClient,
    texts: list[str],
    dimensions: int | None,
    batch_size: int,
    label: str = "text",
) -> list[list[float]]:
    """分批调用 embedding 接口。

    一次性发全量容易超过服务端限制或被限流；分批同时也方便日志显示进度。
    """

    if batch_size <= 0:
        raise ValueError("embedding_batch_size 必须大于 0")
    embeddings: list[list[float]] = []
    total = len(texts)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        logger.info("%s embedding: %s-%s/%s", label, start + 1, end, total)
        embeddings.extend(
            llm_client.embed_texts(texts[start:end], dimensions=dimensions)
        )
    return embeddings
