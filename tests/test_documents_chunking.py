import tempfile
import unittest
from pathlib import Path

from chunking import split_markdown_document
from documents import load_markdown_documents
from models import Document


class DocumentLoadingTests(unittest.TestCase):
    def test_load_markdown_documents_reads_only_top_level_markdown_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "01.RAG.md").write_text("## RAG\n正文", encoding="utf-8")
            (root / "02.Agent.md").write_text("## Agent\n正文", encoding="utf-8")
            (root / "Attachments").mkdir()
            (root / "Attachments" / "image.png").write_bytes(b"png")
            (root / "Attachments" / "nested.md").write_text("不应该读取", encoding="utf-8")

            documents = load_markdown_documents(root)

        self.assertEqual(["01.RAG.md", "02.Agent.md"], [doc.source_file for doc in documents])
        self.assertTrue(all(doc.text.startswith("##") for doc in documents))

    def test_load_markdown_documents_fails_when_no_markdown_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Attachments").mkdir()
            (root / "Attachments" / "image.png").write_bytes(b"png")

            with self.assertRaisesRegex(ValueError, "没有找到 Markdown 文件"):
                load_markdown_documents(root)

    def test_load_markdown_documents_can_filter_explicit_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "01.Fundamentals.md").write_text("## 基础\n正文", encoding="utf-8")
            (root / "03.RAG.md").write_text("## RAG\n正文", encoding="utf-8")
            (root / "07.Safety.md").write_text("## 安全\n正文", encoding="utf-8")

            documents = load_markdown_documents(
                root,
                include_files=["03.RAG.md", "01.Fundamentals.md"],
            )

        self.assertEqual(["03.RAG.md", "01.Fundamentals.md"], [doc.source_file for doc in documents])


class MarkdownChunkingTests(unittest.TestCase):
    def test_split_markdown_document_preserves_heading_metadata(self):
        document = Document(
            path=Path("/notes/03.RAG.md"),
            source_file="03.RAG.md",
            text=(
                "## 2 文档处理与索引\n"
                "总览内容。\n\n"
                "### 2.8 Embedding 和向量数据库\n"
                "Embedding 内容。\n\n"
                "#### 2.8.1 常见 Embedding 模型\n"
                "模型内容。"
            ),
        )

        chunks = split_markdown_document(document, chunk_size=200, chunk_overlap=0)

        self.assertEqual(3, len(chunks))
        self.assertEqual("03.RAG.md::0000", chunks[0].chunk_id)
        self.assertEqual("2 文档处理与索引", chunks[0].section)
        self.assertEqual("", chunks[0].subsection)
        self.assertEqual("2.8 Embedding 和向量数据库", chunks[1].subsection)
        self.assertEqual("2.8.1 常见 Embedding 模型", chunks[2].subsubsection)
        self.assertIn("### 2.8 Embedding 和向量数据库", chunks[1].text)

    def test_split_markdown_document_splits_oversized_sections_with_overlap(self):
        document = Document(
            path=Path("/notes/long.md"),
            source_file="long.md",
            text="## 长章节\n" + ("甲乙丙丁戊己庚辛壬癸" * 20),
        )

        chunks = split_markdown_document(document, chunk_size=60, chunk_overlap=10)

        self.assertGreater(len(chunks), 1)
        self.assertEqual("long.md::0000", chunks[0].chunk_id)
        self.assertEqual("long.md::0001", chunks[1].chunk_id)
        self.assertTrue(all(chunk.section == "长章节" for chunk in chunks))
        self.assertTrue(all(len(chunk.text) <= 60 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
