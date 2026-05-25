from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """一个原始 Markdown 文档。

    这里保留 `path` 和 `source_file` 两个字段，是为了把“文件系统位置”和
    “对用户展示的来源名称”分开。后续回答引用来源时通常只需要文件名，
    但调试或重新入库时需要完整路径。

    字段说明：
    - `path`：文档在本地文件系统中的完整路径。主要用于调试、重新读取文件、
      定位输入来源，不直接展示给最终回答。
    - `source_file`：对外展示和写入索引时使用的来源文件名，例如
      `starsea.md`。它会进入 chunk metadata、Neo4j 节点属性和回答证据。
    - `text`：Markdown 文件的原始全文。后续会交给 `chunking.py` 按标题和
      长度切成多个 `Chunk`。
    """

    path: Path
    source_file: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """入库和问答共用的最小文本单元。

    GraphRAG 里 chunk 不只是向量检索的载体，也是图谱证据的来源。
    所以每个 chunk 必须有稳定 `chunk_id`，并保留标题层级，方便把
    Neo4j 中的关系追溯回原文位置。

    字段说明：
    - `chunk_id`：chunk 的稳定唯一标识，格式通常是
      `{source_file}::{index}`。它会作为 Chroma id、Neo4j `Chunk.id`，
      也是关系证据反查原文的连接键。
    - `text`：该 chunk 的正文内容。用于生成 embedding、LLM 实体关系抽取，
      以及最终回答中的原文证据。
    - `source_file`：chunk 所属的 Markdown 文件名。用于过滤、溯源和回答引用。
    - `section`：最近的二级标题 `##`。表示 chunk 所在的大章节。
    - `subsection`：最近的三级标题 `###`。表示 chunk 所在的子章节。
    - `subsubsection`：最近的四级标题 `####`。表示 chunk 所在的更细粒度小节。
    """

    chunk_id: str
    text: str
    source_file: str
    section: str = ""
    subsection: str = ""
    subsubsection: str = ""

    def metadata(self) -> dict[str, str]:
        """返回适合写入 Chroma 或 Neo4j 的扁平 metadata。

        Chroma 的 metadata 更适合简单标量值，因此这里不返回嵌套结构。
        """

        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "section": self.section,
            "subsection": self.subsection,
            "subsubsection": self.subsubsection,
        }


@dataclass(frozen=True)
class Entity:
    """LLM 从 chunk 中抽取出的实体。

    `normalized_name` 用于 Neo4j 合并节点。第一版先做轻量规范化，后续可以
    替换成别名表、向量相似度或人工审核流程。

    字段说明：
    - `name`：实体在原文或 LLM 抽取结果中的展示名，例如“陆向晚”或
      `NebulaCore`。回答和社区报告通常使用这个字段。
    - `type`：实体类型，例如 `Person`、`Organization`、`Concept`。用于
      实体卡片展示、实体向量文本表示和社区摘要的语义提示。
    - `normalized_name`：归一化后的实体名，用于 Neo4j `Entity` 节点合并和
      查询。它降低大小写、空白差异导致的重复实体问题。
    """

    name: str
    type: str
    normalized_name: str


@dataclass(frozen=True)
class Relation:
    """LLM 从 chunk 中抽取出的实体关系。

    `relation` 保留模型给出的语义标签，写入 Neo4j 时作为关系属性，而不是
    动态关系类型。这样可以避免模型输出的任意字符串破坏 Cypher 结构。

    字段说明：
    - `source`：关系起点实体的名称，必须能对应到同一次抽取中的某个
      `Entity.name`，写入 Neo4j 前会再做归一化。
    - `relation`：关系语义标签，例如 `founded`、`depends_on`、`competes_with`。
      Neo4j 里统一写成 `RELATED_TO` 关系的 `type` 属性。
    - `target`：关系终点实体的名称，写入图数据库时会和起点一样归一化后合并。
    - `evidence`：支持该关系的一句原文证据或简短改写。Local Search 会把它
      放进回答上下文，用来降低无依据推断。
    """

    source: str
    relation: str
    target: str
    evidence: str = ""


@dataclass(frozen=True)
class GraphExtraction:
    """一个 chunk 对应的实体关系抽取结果。

    字段说明：
    - `entities`：LLM 从当前 chunk 中识别出的实体列表。入库时会写成 Neo4j
      `Entity` 节点，并通过 `Chunk` - `MENTIONS` -> `Entity` 记录提及关系。
    - `relations`：LLM 从当前 chunk 中识别出的实体间关系列表。入库时会写成
      `Entity` - `RELATED_TO` -> `Entity`，并保留 `chunk_id` 和证据文本。
    """

    entities: list[Entity]
    relations: list[Relation]


@dataclass(frozen=True)
class GraphTriple:
    """从 Neo4j 查询出来、用于回答上下文的图谱三元组。

    字段说明：
    - `source`：三元组起点实体展示名，对应 Neo4j 中关系的 start node。
    - `relation`：三元组关系语义，对应 Neo4j `RELATED_TO.type` 属性。
    - `target`：三元组终点实体展示名，对应 Neo4j 中关系的 end node。
    - `evidence`：关系证据文本，来自抽取阶段的 `Relation.evidence`。回答时
      用它说明关系为什么成立。
    - `chunk_id`：该关系来源 chunk 的 id。Local Search 用它反查原文片段。
    - `source_file`：该关系来源的 Markdown 文件名。用于回答溯源和调试。
    """

    source: str
    relation: str
    target: str
    evidence: str = ""
    chunk_id: str = ""
    source_file: str = ""
