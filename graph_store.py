from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from extract_graph import normalize_entity_name
from models import Chunk, GraphExtraction, GraphTriple


@dataclass(frozen=True)
class EntityRecord:
    """从图谱里取出的实体，用于社区检测和 Local Search。"""

    normalized_name: str
    name: str
    type: str
    community_id: int | None = None


@dataclass(frozen=True)
class EntityNeighborhood:
    """Local Search 用：一个种子实体及其邻居和相关三元组。"""

    seed: EntityRecord
    neighbors: list[EntityRecord]
    triples: list[GraphTriple]
    chunk_ids: list[str]


@dataclass(frozen=True)
class CommunityReport:
    """LLM 生成的社区报告。"""

    community_id: int
    title: str
    summary: str
    key_findings: list[str]
    entity_count: int


class Neo4jGraphStore:
    """Neo4j 图谱存储封装（A 模式：包含社区检测、社区报告所需的全部读写）。

    第一版统一用 `RELATED_TO` 关系类型，把 LLM 输出的语义放在 `type` 属性里，
    避免动态生成 Neo4j 关系类型导致 schema 失控。
    """

    def __init__(self, *, uri: str, username: str, password: str) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError("缺少 Neo4j 依赖，请先安装: pip install neo4j") from exc

        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    def close(self) -> None:
        self.driver.close()

    # ----------------------------------------------------------------------
    # Schema 与写入
    # ----------------------------------------------------------------------

    def ensure_schema(self) -> None:
        """创建唯一约束。

        Community 节点用 community_id 作为唯一键。重新跑社区检测时直接 MERGE，
        旧报告会被新报告覆盖。
        """

        queries = [
            "CREATE CONSTRAINT document_path IF NOT EXISTS FOR (d:Document) REQUIRE d.path IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_normalized_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.normalized_name IS UNIQUE",
            "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.id IS UNIQUE",
        ]
        with self.driver.session() as session:
            for query in queries:
                session.run(query)

    def upsert_chunks(self, chunks: Iterable[Chunk]) -> None:
        with self.driver.session() as session:
            for chunk in chunks:
                session.run(
                    """
                    MERGE (d:Document {path: $source_file})
                    SET d.name = $source_file
                    MERGE (c:Chunk {id: $chunk_id})
                    SET c.text = $text,
                        c.source_file = $source_file,
                        c.section = $section,
                        c.subsection = $subsection,
                        c.subsubsection = $subsubsection
                    MERGE (d)-[:HAS_CHUNK]->(c)
                    """,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source_file=chunk.source_file,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    subsubsection=chunk.subsubsection,
                )

    def upsert_extraction(self, chunk: Chunk, extraction: GraphExtraction) -> None:
        """写入一个 chunk 的实体提及和实体关系。"""

        with self.driver.session() as session:
            for entity in extraction.entities:
                session.run(
                    """
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (e:Entity {normalized_name: $normalized_name})
                    ON CREATE SET e.name = $name, e.type = $type
                    ON MATCH SET e.name = coalesce(e.name, $name),
                                 e.type = coalesce(e.type, $type)
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    chunk_id=chunk.chunk_id,
                    normalized_name=entity.normalized_name,
                    name=entity.name,
                    type=entity.type,
                )

            for relation in extraction.relations:
                source_norm = normalize_entity_name(relation.source)
                target_norm = normalize_entity_name(relation.target)
                session.run(
                    """
                    MERGE (s:Entity {normalized_name: $source_norm})
                    ON CREATE SET s.name = $source, s.type = 'Unknown'
                    MERGE (t:Entity {normalized_name: $target_norm})
                    ON CREATE SET t.name = $target, t.type = 'Unknown'
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (c)-[:MENTIONS]->(s)
                    MERGE (c)-[:MENTIONS]->(t)
                    MERGE (s)-[r:RELATED_TO {
                        type: $relation,
                        chunk_id: $chunk_id,
                        target_normalized_name: $target_norm
                    }]->(t)
                    SET r.evidence = $evidence,
                        r.source_file = $source_file
                    """,
                    source_norm=source_norm,
                    target_norm=target_norm,
                    source=relation.source,
                    target=relation.target,
                    relation=relation.relation,
                    evidence=relation.evidence,
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                )

    # ----------------------------------------------------------------------
    # 社区检测：导出 + 写回
    # ----------------------------------------------------------------------

    def export_entity_graph(self) -> tuple[list[EntityRecord], list[tuple[str, str, float]]]:
        """导出实体节点和实体间的边，用于在 networkx 中跑社区检测。

        边的权重 = 同一对实体之间 RELATED_TO 关系的条数。出现多次说明关联更紧密，
        Louvain 会把它们倾向于划到同一个社区。
        """

        with self.driver.session() as session:
            entity_result = session.run(
                "MATCH (e:Entity) RETURN e.normalized_name AS normalized_name, e.name AS name, e.type AS type"
            )
            entities = [
                EntityRecord(
                    normalized_name=record["normalized_name"],
                    name=record["name"] or record["normalized_name"],
                    type=record["type"] or "Unknown",
                )
                for record in entity_result
            ]

            edge_result = session.run(
                """
                MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity)
                RETURN s.normalized_name AS source, t.normalized_name AS target, count(r) AS weight
                """
            )
            edges = [
                (record["source"], record["target"], float(record["weight"]))
                for record in edge_result
            ]

        return entities, edges

    def write_community_ids(self, assignments: dict[str, int]) -> None:
        """把每个实体的 community_id 写回 Neo4j。"""

        if not assignments:
            return
        payload = [
            {"normalized_name": name, "community_id": cid}
            for name, cid in assignments.items()
        ]
        with self.driver.session() as session:
            session.run(
                """
                UNWIND $rows AS row
                MATCH (e:Entity {normalized_name: row.normalized_name})
                SET e.community_id = row.community_id
                """,
                rows=payload,
            )

    def fetch_community_members(self, community_id: int) -> tuple[list[EntityRecord], list[GraphTriple]]:
        """拉一个社区里的所有实体和它们之间的关系。

        关系限定为"两端都在本社区"，这样社区报告聚焦于内部结构。
        跨社区的边由 Global Search 的 map-reduce 自然覆盖。
        """

        with self.driver.session() as session:
            entity_result = session.run(
                """
                MATCH (e:Entity {community_id: $cid})
                RETURN e.normalized_name AS normalized_name,
                       e.name AS name,
                       e.type AS type
                """,
                cid=community_id,
            )
            entities = [
                EntityRecord(
                    normalized_name=record["normalized_name"],
                    name=record["name"] or record["normalized_name"],
                    type=record["type"] or "Unknown",
                    community_id=community_id,
                )
                for record in entity_result
            ]

            triple_result = session.run(
                """
                MATCH (s:Entity {community_id: $cid})-[r:RELATED_TO]->(t:Entity {community_id: $cid})
                RETURN s.name AS source,
                       r.type AS relation,
                       t.name AS target,
                       r.evidence AS evidence,
                       r.chunk_id AS chunk_id,
                       r.source_file AS source_file
                """,
                cid=community_id,
            )
            triples = [
                GraphTriple(
                    source=record["source"] or "",
                    relation=record["relation"] or "",
                    target=record["target"] or "",
                    evidence=record["evidence"] or "",
                    chunk_id=record["chunk_id"] or "",
                    source_file=record["source_file"] or "",
                )
                for record in triple_result
            ]
        return entities, triples

    # ----------------------------------------------------------------------
    # 社区报告：写入 + 读取
    # ----------------------------------------------------------------------

    def upsert_community_report(self, report: CommunityReport) -> None:
        with self.driver.session() as session:
            session.run(
                """
                MERGE (c:Community {id: $cid})
                SET c.title = $title,
                    c.summary = $summary,
                    c.key_findings = $key_findings,
                    c.entity_count = $entity_count
                """,
                cid=report.community_id,
                title=report.title,
                summary=report.summary,
                key_findings=report.key_findings,
                entity_count=report.entity_count,
            )

    def list_community_reports(self) -> list[CommunityReport]:
        """Global Search 用：取所有社区报告。"""

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (c:Community)
                RETURN c.id AS cid,
                       c.title AS title,
                       c.summary AS summary,
                       c.key_findings AS key_findings,
                       c.entity_count AS entity_count
                ORDER BY c.entity_count DESC
                """
            )
            return [
                CommunityReport(
                    community_id=record["cid"],
                    title=record["title"] or "",
                    summary=record["summary"] or "",
                    key_findings=list(record["key_findings"] or []),
                    entity_count=record["entity_count"] or 0,
                )
                for record in result
            ]

    def get_community_report(self, community_id: int) -> CommunityReport | None:
        with self.driver.session() as session:
            record = session.run(
                """
                MATCH (c:Community {id: $cid})
                RETURN c.id AS cid,
                       c.title AS title,
                       c.summary AS summary,
                       c.key_findings AS key_findings,
                       c.entity_count AS entity_count
                """,
                cid=community_id,
            ).single()
            if record is None:
                return None
            return CommunityReport(
                community_id=record["cid"],
                title=record["title"] or "",
                summary=record["summary"] or "",
                key_findings=list(record["key_findings"] or []),
                entity_count=record["entity_count"] or 0,
            )

    # ----------------------------------------------------------------------
    # Local Search 用的查询
    # ----------------------------------------------------------------------

    def get_entity(self, normalized_name: str) -> EntityRecord | None:
        with self.driver.session() as session:
            record = session.run(
                """
                MATCH (e:Entity {normalized_name: $name})
                RETURN e.normalized_name AS normalized_name,
                       e.name AS name,
                       e.type AS type,
                       e.community_id AS community_id
                """,
                name=normalized_name,
            ).single()
            if record is None:
                return None
            return EntityRecord(
                normalized_name=record["normalized_name"],
                name=record["name"] or record["normalized_name"],
                type=record["type"] or "Unknown",
                community_id=record["community_id"],
            )

    def get_entity_neighborhood(
        self,
        normalized_name: str,
        *,
        hops: int = 1,
        triple_limit: int = 30,
    ) -> EntityNeighborhood | None:
        """Local Search 的核心查询：拉一个实体的邻居 + 关系 + 涉及的 chunk。

        hops=1 通常足够；2 跳会引入太多周边噪声。
        """

        seed = self.get_entity(normalized_name)
        if seed is None:
            return None

        hops = max(1, min(int(hops), 2))
        # 把字段显式 unwind 出来，而不是返回 Node 对象，避免驱动版本差异。
        cypher = f"""
            MATCH (seed:Entity {{normalized_name: $name}})
            OPTIONAL MATCH path = (seed)-[:RELATED_TO*1..{hops}]-(other:Entity)
            WITH seed,
                 [n IN collect(DISTINCT other) WHERE n IS NOT NULL AND n.normalized_name <> $name | {{
                     normalized_name: n.normalized_name,
                     name: n.name,
                     type: n.type,
                     community_id: n.community_id
                 }}] AS neighbors,
                 collect(path) AS paths
            UNWIND paths AS p
            UNWIND relationships(p) AS r
            WITH seed, neighbors, collect(DISTINCT r) AS rels
            RETURN neighbors,
                   [rel IN rels | {{
                       source: startNode(rel).name,
                       relation: rel.type,
                       target: endNode(rel).name,
                       evidence: rel.evidence,
                       chunk_id: rel.chunk_id,
                       source_file: rel.source_file
                   }}] AS triples
        """
        with self.driver.session() as session:
            record = session.run(cypher, name=normalized_name).single()
            if record is None:
                return EntityNeighborhood(seed=seed, neighbors=[], triples=[], chunk_ids=[])

            neighbor_records = record["neighbors"] or []
            neighbors = [
                EntityRecord(
                    normalized_name=n.get("normalized_name") or "",
                    name=n.get("name") or n.get("normalized_name") or "",
                    type=n.get("type") or "Unknown",
                    community_id=n.get("community_id"),
                )
                for n in neighbor_records
                if n is not None
            ]

            triple_dicts = record["triples"] or []
            triples = [
                GraphTriple(
                    source=t.get("source") or "",
                    relation=t.get("relation") or "",
                    target=t.get("target") or "",
                    evidence=t.get("evidence") or "",
                    chunk_id=t.get("chunk_id") or "",
                    source_file=t.get("source_file") or "",
                )
                for t in triple_dicts
                if t is not None
            ][:triple_limit]

            chunk_ids = list({t.chunk_id for t in triples if t.chunk_id})
            return EntityNeighborhood(seed=seed, neighbors=neighbors, triples=triples, chunk_ids=chunk_ids)

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        """Local Search 用：根据 chunk_id 反查原文。"""

        if not chunk_ids:
            return []
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (c:Chunk) WHERE c.id IN $ids
                RETURN c.id AS chunk_id,
                       c.text AS text,
                       c.source_file AS source_file,
                       c.section AS section,
                       c.subsection AS subsection,
                       c.subsubsection AS subsubsection
                """,
                ids=chunk_ids,
            )
            return [
                Chunk(
                    chunk_id=record["chunk_id"],
                    text=record["text"] or "",
                    source_file=record["source_file"] or "",
                    section=record["section"] or "",
                    subsection=record["subsection"] or "",
                    subsubsection=record["subsubsection"] or "",
                )
                for record in result
            ]
