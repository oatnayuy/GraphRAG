from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DEFAULT_DOCS_DIR = Path("data/sample_docs")
DEFAULT_DOC_FILES = ["starsea.md"]


@dataclass(frozen=True)
class Settings:
    """运行 GraphRAG pipeline 所需的配置。

    配置集中在一个对象里，目的是避免 API Key、模型名、Neo4j 密码等值散落在
    业务代码中。后续如果要切换模型或换文档目录，只需要改 `.env` 或命令行参数。
    """

    docs_dir: Path
    doc_files: list[str] | None
    chroma_dir: Path
    chroma_collection: str
    entity_collection: str
    siliconflow_api_key: str
    siliconflow_base_url: str
    siliconflow_chat_model: str
    siliconflow_embedding_model: str
    siliconflow_embedding_dimensions: int | None
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    graph_hops: int
    community_min_size: int
    global_min_score: int
    embedding_batch_size: int
    log_level: str
    siliconflow_timeout: float
    siliconflow_max_retries: int
    eval_dataset_path: Path
    eval_chat_model: str
    eval_max_workers: int


def load_settings(
    *,
    env: Mapping[str, str] | None = None,
    env_file: str | Path | None = ".env",
) -> Settings:
    """从 `.env` 和环境变量加载配置。

    优先级：真实环境变量或测试传入的 `env` > `.env` 文件 > 代码默认值。
    这里没有引入 `python-dotenv`，是为了减少第一版依赖；解析规则只覆盖常见的
    `KEY=value` 写法，足够满足本项目本地运行。
    """

    raw: dict[str, str] = {}
    if env_file is not None:
        raw.update(_read_env_file(Path(env_file)))
    raw.update(dict(os.environ if env is None else env))

    missing = [
        key
        for key in [
            "SILICONFLOW_API_KEY",
            "SILICONFLOW_CHAT_MODEL",
            "SILICONFLOW_EMBEDDING_MODEL",
            "NEO4J_PASSWORD",
        ]
        if not raw.get(key)
    ]
    if missing:
        raise ValueError(
            "缺少必要配置: "
            + ", ".join(missing)
            + "。请参考 .env.example 创建 .env 文件。"
        )

    return Settings(
        docs_dir=Path(raw.get("DOCS_DIR", str(DEFAULT_DOCS_DIR))).expanduser(),
        doc_files=_optional_csv(raw.get("DOC_FILES", ",".join(DEFAULT_DOC_FILES))),
        chroma_dir=Path(raw.get("CHROMA_DIR", "data/chroma")).expanduser(),
        chroma_collection=raw.get("CHROMA_COLLECTION", "graphrag_chunks"),
        entity_collection=raw.get("ENTITY_COLLECTION", "graphrag_entities"),
        siliconflow_api_key=raw["SILICONFLOW_API_KEY"],
        siliconflow_base_url=raw.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/"),
        siliconflow_chat_model=raw["SILICONFLOW_CHAT_MODEL"],
        siliconflow_embedding_model=raw["SILICONFLOW_EMBEDDING_MODEL"],
        siliconflow_embedding_dimensions=_optional_int(raw.get("SILICONFLOW_EMBEDDING_DIMENSIONS")),
        neo4j_uri=raw.get("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_username=raw.get("NEO4J_USERNAME", "neo4j"),
        neo4j_password=raw["NEO4J_PASSWORD"],
        chunk_size=_int_value(raw.get("CHUNK_SIZE"), default=1200, name="CHUNK_SIZE"),
        chunk_overlap=_int_value(raw.get("CHUNK_OVERLAP"), default=150, name="CHUNK_OVERLAP"),
        top_k=_int_value(raw.get("TOP_K"), default=5, name="TOP_K"),
        graph_hops=_int_value(raw.get("GRAPH_HOPS"), default=1, name="GRAPH_HOPS"),
        community_min_size=_int_value(
            raw.get("COMMUNITY_MIN_SIZE"), default=2, name="COMMUNITY_MIN_SIZE"
        ),
        global_min_score=_int_value(
            raw.get("GLOBAL_MIN_SCORE"), default=30, name="GLOBAL_MIN_SCORE"
        ),
        embedding_batch_size=_int_value(
            raw.get("EMBEDDING_BATCH_SIZE"),
            default=32,
            name="EMBEDDING_BATCH_SIZE",
        ),
        log_level=raw.get("LOG_LEVEL", "INFO").upper(),
        siliconflow_timeout=float(raw.get("SILICONFLOW_TIMEOUT", "120")),
        siliconflow_max_retries=_int_value(
            raw.get("SILICONFLOW_MAX_RETRIES"),
            default=2,
            name="SILICONFLOW_MAX_RETRIES",
        ),
        eval_dataset_path=Path(
            raw.get("EVAL_DATASET_PATH", "data/sample_docs/starsea_evalset.jsonl")
        ).expanduser(),
        # 评估器默认复用主 chat 模型；想用更强的模型当裁判可以单独设 EVAL_CHAT_MODEL。
        eval_chat_model=raw.get("EVAL_CHAT_MODEL") or raw["SILICONFLOW_CHAT_MODEL"],
        eval_max_workers=_int_value(
            raw.get("EVAL_MAX_WORKERS"), default=2, name="EVAL_MAX_WORKERS"
        ),
    )


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    return int(value)


def _optional_csv(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def _int_value(value: str | None, *, default: int, name: str) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数，当前值: {value}") from exc
