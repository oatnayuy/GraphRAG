import builtins
import unittest
from unittest.mock import patch

from evaluation import evaluate_dataset


class EvaluationDependencyTests(unittest.TestCase):
    def test_evaluate_dataset_reports_original_ragas_import_error(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "ragas":
                raise ImportError(
                    "No module named 'langchain_community.chat_models.vertexai'"
                )
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaisesRegex(
                RuntimeError,
                "langchain_community.chat_models.vertexai",
            ):
                evaluate_dataset(
                    dataset=[],
                    settings=None,
                    llm_client=None,
                    entity_vector_store=None,
                    graph_store=None,
                )


if __name__ == "__main__":
    unittest.main()
