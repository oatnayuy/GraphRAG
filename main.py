from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from config import Settings, load_settings
from graph_store import Neo4jGraphStore
from llm_client import SiliconFlowClient
from pipeline import ingest_documents
from search import drift_search, global_search, local_search
from vector_store import ChromaEntityVectorStore, ChromaVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="本地 GraphRAG（A 模式）：社区检测 + 摘要 + Local/Global/DRIFT 查询。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="读取 Markdown，建立向量索引、图谱、社区检测和社区报告。",
    )
    ingest_parser.add_argument("--docs-dir", type=Path, help="覆盖 .env 中的 DOCS_DIR。")
    ingest_parser.add_argument(
        "--files",
        help="只处理指定 Markdown，多个文件用英文逗号分隔。",
    )

    query_parser = subparsers.add_parser("query", help="向 GraphRAG 知识库提问。")
    query_parser.add_argument("question", help="要询问的问题。")
    query_parser.add_argument(
        "--mode",
        choices=["local", "global", "drift"],
        default="local",
        help=(
            "检索模式："
            "local 适合实体相关的具体问题；"
            "global 适合全局聚合/主题性问题；"
            "drift 先 global 再 local，适合既要全局又要细节的问题。"
        ),
    )
    query_parser.add_argument("--top-k", type=int, help="覆盖 .env 中的 TOP_K。")

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="用 RAGAS 评估检索质量（faithfulness / answer_relevancy / context_precision / context_recall）。",
    )
    eval_parser.add_argument(
        "--dataset",
        type=Path,
        help="评估集 jsonl 路径，覆盖 .env 中的 EVAL_DATASET_PATH。",
    )
    eval_parser.add_argument(
        "--mode",
        choices=["local", "global", "drift"],
        default=None,
        help="强制所有样本用同一模式；不指定则用每条样本自带的 mode 字段（缺省 local）。",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    graph_store: Neo4jGraphStore | None = None
    try:
        settings = load_settings()
        settings = _apply_cli_overrides(settings, args)
        _configure_logging(settings.log_level)

        llm_client = SiliconFlowClient(
            api_key=settings.siliconflow_api_key,
            base_url=settings.siliconflow_base_url,
            chat_model=settings.siliconflow_chat_model,
            embedding_model=settings.siliconflow_embedding_model,
            timeout=settings.siliconflow_timeout,
            max_retries=settings.siliconflow_max_retries,
        )
        vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.chroma_collection,
        )
        entity_vector_store = ChromaEntityVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.entity_collection,
        )
        graph_store = Neo4jGraphStore(
            uri=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
        )

        if args.command == "ingest":
            counts = ingest_documents(
                docs_dir=settings.docs_dir,
                doc_files=settings.doc_files,
                llm_client=llm_client,
                vector_store=vector_store,
                entity_vector_store=entity_vector_store,
                graph_store=graph_store,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_dimensions=settings.siliconflow_embedding_dimensions,
                embedding_batch_size=settings.embedding_batch_size,
                community_min_size=settings.community_min_size,
            )
            print(
                "入库完成: "
                + ", ".join(f"{key}={value}" for key, value in counts.items())
            )
            return 0

        if args.command == "query":
            if args.mode == "local":
                answer = local_search(
                    question=args.question,
                    llm_client=llm_client,
                    entity_vector_store=entity_vector_store,
                    graph_store=graph_store,
                    seed_top_k=settings.top_k,
                    hops=settings.graph_hops,
                    embedding_dimensions=settings.siliconflow_embedding_dimensions,
                )
            elif args.mode == "global":
                answer = global_search(
                    question=args.question,
                    llm_client=llm_client,
                    graph_store=graph_store,
                    min_score=settings.global_min_score,
                )
            else:  # drift
                answer = drift_search(
                    question=args.question,
                    llm_client=llm_client,
                    entity_vector_store=entity_vector_store,
                    graph_store=graph_store,
                    seed_top_k=settings.top_k,
                    hops=settings.graph_hops,
                    min_score=settings.global_min_score,
                    embedding_dimensions=settings.siliconflow_embedding_dimensions,
                )
            print(answer)
            return 0

        if args.command == "evaluate":
            from evaluation import evaluate_dataset, load_eval_dataset

            dataset_path = args.dataset or settings.eval_dataset_path
            dataset = load_eval_dataset(dataset_path)
            if args.mode is not None:
                dataset = [{**item, "mode": args.mode} for item in dataset]

            result = evaluate_dataset(
                dataset=dataset,
                settings=settings,
                llm_client=llm_client,
                entity_vector_store=entity_vector_store,
                graph_store=graph_store,
            )
            print("\n===== RAGAS 评估结果 =====")
            print(result)
            return 0

        parser.error(f"未知命令: {args.command}")
        return 2
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    finally:
        if graph_store is not None:
            graph_store.close()


def _apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """把命令行参数合并到配置对象。

    `.env` 适合放稳定配置，命令行参数适合临时覆盖。
    """

    updates = {}
    if getattr(args, "docs_dir", None) is not None:
        updates["docs_dir"] = args.docs_dir.expanduser()
    if getattr(args, "files", None):
        updates["doc_files"] = [item.strip() for item in args.files.split(",") if item.strip()]
    if getattr(args, "top_k", None) is not None:
        updates["top_k"] = args.top_k
    if not updates:
        return settings
    return replace(settings, **updates)


def _configure_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )


if __name__ == "__main__":
    # 清空 Neo4j: match (n) detach delete n
    raise SystemExit(main())
