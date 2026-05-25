from __future__ import annotations

from pathlib import Path

from graph_store import EntityRecord
from models import Chunk


class ChromaVectorStore:
    """Chroma 向量库封装。

    这个类只处理“chunk + embedding”的持久化和召回，不负责调用 embedding
    模型。这样可以清楚地区分模型调用成本和向量库读写行为，也方便后续把
    Chroma 换成 Milvus 或其他向量库。
    """

    def __init__(
        self,
        *,
        persist_dir: str | Path,
        collection_name: str = "graphrag_chunks",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("缺少 Chroma 依赖，请先安装: pip install chromadb") from exc

        self.persist_dir = str(Path(persist_dir).expanduser())
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks 和 embeddings 数量不一致")
        if not chunks:
            return

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata() for chunk in chunks],
            embeddings=embeddings,
        )

    def search(self, query_embedding: list[float], *, top_k: int = 5) -> list[Chunk]:
        if top_k <= 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        chunks: list[Chunk] = []
        for text, metadata in zip(documents, metadatas, strict=False):
            metadata = metadata or {}
            chunks.append(
                Chunk(
                    chunk_id=str(metadata.get("chunk_id", "")),
                    text=text or "",
                    source_file=str(metadata.get("source_file", "")),
                    section=str(metadata.get("section", "")),
                    subsection=str(metadata.get("subsection", "")),
                    subsubsection=str(metadata.get("subsubsection", "")),
                )
            )
        return chunks


class ChromaEntityVectorStore:
    """实体向量库。

    Local Search 的入口：用户问题向量化后在这里检索 top-k 种子实体。
    单独开一个 collection（而不是塞进 chunks 那个），让"实体相关性"和
    "原文相关性"互不污染。
    """

    def __init__(
        self,
        *,
        persist_dir: str | Path,
        collection_name: str = "graphrag_entities",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("缺少 Chroma 依赖，请先安装: pip install chromadb") from exc

        self.persist_dir = str(Path(persist_dir).expanduser())
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def entity_to_text(entity: EntityRecord) -> str:
        """实体的"可向量化文本表示"。

        目前抽取阶段没有为实体生成 description，所以只用 name + type。
        如果以后给实体加 description 字段，这里把它一并拼上即可。
        """

        return f"{entity.name} ({entity.type})"

    def upsert_entities(
        self,
        entities: list[EntityRecord],
        embeddings: list[list[float]],
    ) -> None:
        if len(entities) != len(embeddings):
            raise ValueError("entities 和 embeddings 数量不一致")
        if not entities:
            return

        self.collection.upsert(
            ids=[entity.normalized_name for entity in entities],
            documents=[self.entity_to_text(entity) for entity in entities],
            metadatas=[
                {
                    "normalized_name": entity.normalized_name,
                    "name": entity.name,
                    "type": entity.type,
                }
                for entity in entities
            ],
            embeddings=embeddings,
        )

    def search(self, query_embedding: list[float], *, top_k: int = 5) -> list[EntityRecord]:
        if top_k <= 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["metadatas"],
        )
        metadatas = result.get("metadatas", [[]])[0]
        entities: list[EntityRecord] = []
        for metadata in metadatas:
            metadata = metadata or {}
            entities.append(
                EntityRecord(
                    normalized_name=str(metadata.get("normalized_name", "")),
                    name=str(metadata.get("name", "")),
                    type=str(metadata.get("type", "Unknown")),
                )
            )
        return entities
