from __future__ import annotations

import re
from dataclasses import dataclass

from models import Chunk, Document


HEADING_RE = re.compile(r"^(#{2,4})\s+(.+?)\s*$")


@dataclass(frozen=True)
class _SectionBlock:
    """Markdown 标题切分后的临时块。

    这是模块内部结构，不暴露给外部调用方。它的作用是把“标题层级识别”
    和“超长文本二次切分”拆开，便于分别测试和调整。
    """

    text: str
    section: str = ""
    subsection: str = ""
    subsubsection: str = ""


def split_markdown_document(
    document: Document,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """按 Markdown 标题结构切分文档，并对过长块做二次切分。

    第一层按 `##`、`###`、`####` 切，是为了保留 Obsidian 笔记里天然存在
    的知识层级；第二层按长度切，是为了控制 embedding 和 LLM 抽取时的输入
    大小。GraphRAG 里这两个目标都重要：标题层级有利于图谱语义，长度控制
    有利于模型稳定性和成本。
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    blocks = _split_into_section_blocks(document.text)
    chunks: list[Chunk] = []

    for block in blocks:
        for piece in _split_oversized_text(
            block.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            chunk_index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.source_file}::{chunk_index:04d}",
                    text=piece,
                    source_file=document.source_file,
                    section=block.section,
                    subsection=block.subsection,
                    subsubsection=block.subsubsection,
                )
            )

    return chunks


def split_markdown_documents(
    documents: list[Document],
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """批量切分文档。

    这里保持简单拼接，不做跨文档重排。这样 `chunk_id` 仍然只依赖源文件和
    文件内顺序，重复入库时更稳定。
    """

    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            split_markdown_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks


def _split_into_section_blocks(text: str) -> list[_SectionBlock]:
    current_section = ""
    current_subsection = ""
    current_subsubsection = ""
    current_lines: list[str] = []
    current_block_section = ""
    current_block_subsection = ""
    current_block_subsubsection = ""
    blocks: list[_SectionBlock] = []

    def flush_current_block() -> None:
        block_text = "\n".join(current_lines).strip()
        if not block_text:
            return
        blocks.append(
            _SectionBlock(
                text=block_text,
                section=current_block_section,
                subsection=current_block_subsection,
                subsubsection=current_block_subsubsection,
            )
        )

    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush_current_block()
            current_lines = []

            marker, title = match.groups()
            if marker == "##":
                current_section = title
                current_subsection = ""
                current_subsubsection = ""
            elif marker == "###":
                current_subsection = title
                current_subsubsection = ""
            else:
                current_subsubsection = title

            current_block_section = current_section
            current_block_subsection = current_subsection
            current_block_subsubsection = current_subsubsection

        current_lines.append(line)

    flush_current_block()

    # 没有任何标题时也要返回一个 chunk，否则纯文本 Markdown 会被静默丢掉。
    if not blocks and text.strip():
        return [_SectionBlock(text=text.strip())]

    return blocks


def _split_oversized_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """对单个标题块做长度切分。

    这里没有引入复杂语义切分，原因是第一版输入是结构清晰的 Markdown。
    标题层级已经提供了主要语义边界；当章节仍然过长时，用带 overlap 的
    字符切分即可避免上下文在边界处完全断裂。
    """

    compact_text = text.strip()
    if len(compact_text) <= chunk_size:
        return [compact_text]

    pieces: list[str] = []
    start = 0
    while start < len(compact_text):
        end = min(start + chunk_size, len(compact_text))
        pieces.append(compact_text[start:end].strip())
        if end == len(compact_text):
            break
        start = end - chunk_overlap

    return [piece for piece in pieces if piece]
