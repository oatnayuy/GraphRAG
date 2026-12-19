from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config import Settings
from graph_store import Neo4jGraphStore
from llm_client import SiliconFlowClient
from search import drift_search, global_search, local_search
from vector_store import ChromaEntityVectorStore


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------


def load_eval_dataset(path: str | Path) -> list[dict[str, str]]:
    """读取评估集，返回样本列表。每个样本需要 question / ground_truth，可选 mode。

    刻意做得鲁棒：同时支持三种写法，避免编辑器把 .jsonl 自动格式化成多行后读不了。
    - jsonl：每行一个紧凑 JSON 对象
    - JSON 数组：[ {...}, {...} ]
    - 对象流：多个（可能多行缩进的）JSON 对象首尾相接
    """

    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise ValueError(f"评估集不存在: {file_path}")

    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"评估集为空: {file_path}")

    # 整体是一个 JSON 数组时直接解析；否则按"对象流"用 raw_decode 逐个扫描。
    if text.startswith("["):
        items = json.loads(text)
    else:
        items = _decode_json_object_stream(text)

    rows: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict) or "question" not in item or "ground_truth" not in item:
            raise ValueError(f"评估集每个样本需要 question 和 ground_truth: {item}")
        rows.append(item)
    return rows


def _decode_json_object_stream(text: str) -> list[dict[str, Any]]:
    """逐个解析首尾相接的 JSON 对象（兼容单行 jsonl 和多行 pretty 格式）。"""

    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        obj, end = decoder.raw_decode(text, index)
        items.append(obj)
        index = end
    return items


# ---------------------------------------------------------------------------
# 跑一条样本：根据 mode 调对应的 search，拿到 answer + contexts
# ---------------------------------------------------------------------------


def run_single(
    *,
    question: str,
    mode: str,
    settings: Settings,
    llm_client: SiliconFlowClient,
    entity_vector_store: ChromaEntityVectorStore,
    graph_store: Neo4jGraphStore,
) -> str | tuple[str, list[str]]:
    """对一个问题跑指定模式的检索，返回 (answer, contexts)。"""

    if mode == "local":
        return local_search(
            question=question,
            llm_client=llm_client,
            entity_vector_store=entity_vector_store,
            graph_store=graph_store,
            seed_top_k=settings.top_k,
            hops=settings.graph_hops,
            embedding_dimensions=settings.siliconflow_embedding_dimensions,
            return_contexts=True,
        )
    if mode == "global":
        return global_search(
            question=question,
            llm_client=llm_client,
            graph_store=graph_store,
            min_score=settings.global_min_score,
            return_contexts=True,
        )
    if mode == "drift":
        return drift_search(
            question=question,
            llm_client=llm_client,
            entity_vector_store=entity_vector_store,
            graph_store=graph_store,
            seed_top_k=settings.top_k,
            hops=settings.graph_hops,
            min_score=settings.global_min_score,
            embedding_dimensions=settings.siliconflow_embedding_dimensions,
            return_contexts=True,
        )
    raise ValueError(f"未知的检索模式: {mode}")


# ---------------------------------------------------------------------------
# RAGAS 评估器：把硅基流动接成 RAGAS 的 evaluator LLM / embeddings
# ---------------------------------------------------------------------------


def _build_ragas_evaluator(settings: Settings):
    """构造 RAGAS 用的 evaluator LLM 和 embeddings。

    RAGAS 默认调 OpenAI。硅基流动是 OpenAI 兼容接口，所以用 langchain-openai 的
    ChatOpenAI / OpenAIEmbeddings 指向硅基流动的 base_url 即可复用同一套 key。
    注意 evaluator 模型本身的能力会影响打分质量——它要判断"答案是否忠实于上下文"，
    建议用能力较强的 chat 模型。
    """

    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:
        raise RuntimeError(
            "缺少评估依赖，请先安装: pip install -e \".[eval]\""
            f"；原始导入错误: {exc}"
        ) from exc

    chat = ChatOpenAI(
        model=settings.eval_chat_model,
        base_url=settings.siliconflow_base_url,
        api_key=settings.siliconflow_api_key,
        temperature=0.0,
        timeout=settings.siliconflow_timeout,
    )
    embeddings = OpenAIEmbeddings(
        model=settings.siliconflow_embedding_model,
        base_url=settings.siliconflow_base_url,
        api_key=settings.siliconflow_api_key,
        # 硅基流动的 embedding 不是 OpenAI 官方模型，关掉 tiktoken 长度检查，
        # 否则 langchain 会试图用 OpenAI 的分词器去截断，导致报错或行为异常。
        check_embedding_ctx_length=False,
    )
    return (
        LangchainLLMWrapper(chat),
        LangchainEmbeddingsWrapper(embeddings),
    )


def evaluate_dataset(
    *,
    dataset: list[dict[str, str]],
    settings: Settings,
    llm_client: SiliconFlowClient,
    entity_vector_store: ChromaEntityVectorStore,
    graph_store: Neo4jGraphStore,
    default_mode: str = "local",
) -> Any:
    """对整个数据集跑检索 + RAGAS 评估，返回 RAGAS 的评估结果对象。

    指标：
    - faithfulness：答案是否忠实于检索到的上下文（不编造）
    - answer_relevancy：答案是否切题
    - context_precision：上下文里相关内容的占比（需要 ground_truth）
    - context_recall：标准答案的信息是否都被上下文覆盖（需要 ground_truth）
    """

    try:
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "缺少 ragas 依赖，请先安装: pip install -e \".[eval]\""
            f"；原始导入错误: {exc}"
        ) from exc

    evaluator_llm, evaluator_embeddings = _build_ragas_evaluator(settings)

    samples: list[Any] = []
    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        mode = item.get("mode", default_mode)
        logger.info("评估样本 %s/%s: mode=%s q=%r", index, len(dataset), mode, question)
        answer, contexts = run_single(
            question=question,
            mode=mode,
            settings=settings,
            llm_client=llm_client,
            entity_vector_store=entity_vector_store,
            graph_store=graph_store,
        )
        if not contexts:
            # RAGAS 在空上下文时会报错或给出无意义分数，这里塞个占位避免整批失败。
            contexts = ["（本次检索未召回任何证据）"]
        samples.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=item["ground_truth"],
            )
        )

    eval_dataset = EvaluationDataset(samples=samples)

    # 硅基流动有并发限流，把 worker 数压低，避免大量 429。
    run_config = RunConfig(max_workers=settings.eval_max_workers, timeout=settings.siliconflow_timeout)

    logger.info("开始 RAGAS 评估: 样本数=%s workers=%s", len(samples), settings.eval_max_workers)
    result = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
    )
    return result
