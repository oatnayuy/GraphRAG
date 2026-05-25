import unittest

from extract_graph import parse_graph_extraction_response
from llm_client import SiliconFlowClient


class GraphExtractionParsingTests(unittest.TestCase):
    def test_parse_graph_extraction_response_accepts_markdown_fenced_json(self):
        raw = """```json
{
  "entities": [
    {"name": "RAG", "type": "Concept"},
    {"name": "Embedding", "type": "Technique"}
  ],
  "relations": [
    {
      "source": "RAG",
      "relation": "uses",
      "target": "Embedding",
      "evidence": "RAG 会使用 Embedding 做语义检索。"
    }
  ]
}
```"""

        extraction = parse_graph_extraction_response(raw)

        self.assertEqual(["RAG", "Embedding"], [entity.name for entity in extraction.entities])
        self.assertEqual("uses", extraction.relations[0].relation)
        self.assertEqual("Embedding", extraction.relations[0].target)

    def test_parse_graph_extraction_response_returns_empty_result_for_invalid_json(self):
        extraction = parse_graph_extraction_response("模型没有按 JSON 输出")

        self.assertEqual([], extraction.entities)
        self.assertEqual([], extraction.relations)


class SiliconFlowClientTests(unittest.TestCase):
    def test_chat_posts_to_chat_completions_endpoint(self):
        calls = []

        def fake_post_json(url, payload, headers, timeout):
            calls.append((url, payload, headers, timeout))
            return {"choices": [{"message": {"content": "回答"}}]}

        client = SiliconFlowClient(
            api_key="test-key",
            chat_model="test-chat",
            embedding_model="test-embedding",
            base_url="https://api.siliconflow.cn/v1",
            post_json=fake_post_json,
        )

        content = client.chat([{"role": "user", "content": "你好"}])

        self.assertEqual("回答", content)
        self.assertEqual("https://api.siliconflow.cn/v1/chat/completions", calls[0][0])
        self.assertEqual("Bearer test-key", calls[0][2]["Authorization"])
        self.assertEqual("test-chat", calls[0][1]["model"])

    def test_embed_texts_posts_to_embeddings_endpoint(self):
        calls = []

        def fake_post_json(url, payload, headers, timeout):
            calls.append((url, payload, headers, timeout))
            return {
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            }

        client = SiliconFlowClient(
            api_key="test-key",
            chat_model="test-chat",
            embedding_model="test-embedding",
            base_url="https://api.siliconflow.cn/v1/",
            post_json=fake_post_json,
        )

        embeddings = client.embed_texts(["a", "b"], dimensions=1024)

        self.assertEqual([[0.1, 0.2], [0.3, 0.4]], embeddings)
        self.assertEqual("https://api.siliconflow.cn/v1/embeddings", calls[0][0])
        self.assertEqual(["a", "b"], calls[0][1]["input"])
        self.assertEqual(1024, calls[0][1]["dimensions"])


if __name__ == "__main__":
    unittest.main()
