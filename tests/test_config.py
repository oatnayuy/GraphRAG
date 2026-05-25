import unittest

from config import load_settings


class ConfigTests(unittest.TestCase):
    def test_load_settings_fails_with_clear_message_when_required_values_missing(self):
        with self.assertRaisesRegex(ValueError, "SILICONFLOW_API_KEY"):
            load_settings(env={}, env_file=None)

    def test_load_settings_builds_settings_from_environment(self):
        settings = load_settings(
            env={
                "SILICONFLOW_API_KEY": "sk-test",
                "SILICONFLOW_CHAT_MODEL": "chat-model",
                "SILICONFLOW_EMBEDDING_MODEL": "embedding-model",
                "NEO4J_PASSWORD": "password",
                "DOC_FILES": "03.RAG.md, 04.LangChain&Agents.md",
            },
            env_file=None,
        )

        self.assertEqual("sk-test", settings.siliconflow_api_key)
        self.assertEqual("chat-model", settings.siliconflow_chat_model)
        self.assertEqual("embedding-model", settings.siliconflow_embedding_model)
        self.assertEqual(["03.RAG.md", "04.LangChain&Agents.md"], settings.doc_files)
        self.assertEqual("https://api.siliconflow.cn/v1", settings.siliconflow_base_url)
        self.assertEqual("bolt://localhost:7687", settings.neo4j_uri)
        self.assertEqual(1200, settings.chunk_size)
        self.assertEqual(5, settings.top_k)
        self.assertEqual(32, settings.embedding_batch_size)
        self.assertEqual("INFO", settings.log_level)
        self.assertEqual(120, settings.siliconflow_timeout)
        self.assertEqual(2, settings.siliconflow_max_retries)

    def test_load_settings_uses_starsea_sample_document_by_default(self):
        settings = load_settings(
            env={
                "SILICONFLOW_API_KEY": "sk-test",
                "SILICONFLOW_CHAT_MODEL": "chat-model",
                "SILICONFLOW_EMBEDDING_MODEL": "embedding-model",
                "NEO4J_PASSWORD": "password",
            },
            env_file=None,
        )

        self.assertEqual("data/sample_docs", str(settings.docs_dir))
        self.assertEqual(["starsea.md"], settings.doc_files)


if __name__ == "__main__":
    unittest.main()
