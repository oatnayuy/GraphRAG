import unittest

from graph_store import CommunityReport, EntityNeighborhood, EntityRecord
from models import Chunk, GraphTriple
from search import local_search


class FakeLlmClient:
    def embed_text(self, text, *, dimensions=None):
        return [0.1, 0.2]

    def chat(self, messages, *, temperature=0.0):
        return "answer"


class FakeEntityVectorStore:
    def search(self, query_embedding, *, top_k=5):
        return [
            EntityRecord(
                normalized_name="xinghai",
                name="星海科技",
                type="Organization",
            )
        ]


class FakeGraphStore:
    def get_entity_neighborhood(self, normalized_name, *, hops=1, triple_limit=30):
        seed = EntityRecord(
            normalized_name=normalized_name,
            name="星海科技",
            type="Organization",
            community_id=2,
        )
        neighbor = EntityRecord(
            normalized_name="linxia",
            name="林夏",
            type="Person",
            community_id=2,
        )
        triple = GraphTriple(
            source="林夏",
            relation="founded",
            target="星海科技",
            evidence="林夏联合创办星海科技。",
            chunk_id="starsea.md::0000",
            source_file="starsea.md",
        )
        return EntityNeighborhood(
            seed=seed,
            neighbors=[neighbor],
            triples=[triple],
            chunk_ids=["starsea.md::0000"],
        )

    def get_community_report(self, community_id):
        return CommunityReport(
            community_id=community_id,
            title="创始团队",
            summary="星海科技的创始团队与早期产品。",
            key_findings=["林夏联合创办星海科技。"],
            entity_count=2,
        )

    def get_chunks_by_ids(self, chunk_ids):
        return [
            Chunk(
                chunk_id="starsea.md::0000",
                text="星海科技成立于 2018 年。",
                source_file="starsea.md",
                section="一、创立与早期",
            )
        ]


class LocalSearchLoggingTests(unittest.TestCase):
    def test_local_search_logs_each_major_stage(self):
        with self.assertLogs("search", level="INFO") as logs:
            answer = local_search(
                question="星海科技是什么",
                llm_client=FakeLlmClient(),
                entity_vector_store=FakeEntityVectorStore(),
                graph_store=FakeGraphStore(),
                seed_top_k=1,
                hops=1,
                triple_limit=5,
            )

        self.assertEqual("answer", answer)
        log_text = "\n".join(logs.output)
        self.assertIn("Local Search 开始", log_text)
        self.assertIn("Local 阶段 1/6: 问题向量化", log_text)
        self.assertIn("Local 阶段 2/6: 实体向量召回", log_text)
        self.assertIn("Local 阶段 3/6: 图邻域扩展", log_text)
        self.assertIn("Local 图邻域: seed=星海科技", log_text)
        self.assertIn("neighbors=1", log_text)
        self.assertIn("triples=1", log_text)
        self.assertIn("Local 阶段 4/6: 社区报告读取", log_text)
        self.assertIn("Local 阶段 5/6: 原文 chunk 反查", log_text)
        self.assertIn("Local 上下文组装", log_text)
        self.assertIn("Local 阶段 6/6: LLM 生成答案", log_text)
        self.assertIn("Local Search 完成", log_text)


if __name__ == "__main__":
    unittest.main()
