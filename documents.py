from collections.abc import Sequence
from pathlib import Path

from models import Document


def load_markdown_documents(
    docs_dir: str | Path,
    *,
    include_files: Sequence[str] | None = None,
) -> list[Document]:
    """读取目录顶层的 Markdown 文件。

    只读取顶层 `*.md` 是刻意的：Obsidian 的附件目录里可能有图片、导出文件、
    临时材料甚至嵌套笔记。第一版 GraphRAG 先保持输入边界明确，避免把附件
    或无关笔记混进索引，影响实体抽取质量。
    """

    root = Path(docs_dir).expanduser()
    if not root.exists():
        raise ValueError(f"文档目录不存在: {root}")
    if not root.is_dir():
        raise ValueError(f"文档路径不是目录: {root}")

    if include_files:
        paths = [root / filename for filename in include_files]
    else:
        paths = sorted(root.glob("*.md"))

    documents: list[Document] = []
    missing_files: list[str] = []
    for path in paths:
        if not path.is_file():
            if include_files:
                missing_files.append(path.name)
            continue

        documents.append(
            Document(
                path=path,
                source_file=path.name,
                text=path.read_text(encoding="utf-8"),
            )
        )

    if missing_files:
        raise ValueError(f"指定的 Markdown 文件不存在: {', '.join(missing_files)}")
    if not documents:
        raise ValueError(f"没有找到 Markdown 文件: {root}")

    return documents
