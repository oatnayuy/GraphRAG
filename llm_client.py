from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
import socket
from collections.abc import Callable
from typing import Any


PostJson = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]
logger = logging.getLogger(__name__)


class SiliconFlowClient:
    """硅基流动 HTTP REST 客户端。

    硅基流动的接口路径采用 OpenAI 兼容格式，但这里不使用 OpenAI SDK。
    原因是学习项目里直接看见 HTTP 请求更直观，也更贴近你之前的使用方式。
    业务代码只依赖这个小客户端，不需要关心 URL 拼接、请求头和响应解析。
    """

    def __init__(
        self,
        *,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        base_url: str = "https://api.siliconflow.cn/v1",
        timeout: float = 60.0,
        max_retries: int = 2,
        post_json: PostJson | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("缺少硅基流动 API Key")
        if not chat_model:
            raise ValueError("缺少硅基流动聊天模型名称")
        if not embedding_model:
            raise ValueError("缺少硅基流动 Embedding 模型名称")

        self.api_key = api_key
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._post_json = post_json or _urllib_post_json

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """调用 `/v1/chat/completions` 并返回 assistant 文本。"""

        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        response = self._post_with_retries(f"{self.base_url}/chat/completions", payload)

        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"硅基流动聊天接口响应格式异常: {response}") from exc

    def embed_texts(
        self,
        texts: list[str],
        *,
        dimensions: int | None = None,
    ) -> list[list[float]]:
        """调用 `/v1/embeddings` 为一组文本生成向量。

        硅基流动 embedding 接口支持一次传入字符串数组。响应里的 `data`
        可能不保证顺序，所以按 `index` 排序后再返回，避免 chunk 和向量错位。
        """

        if not texts:
            return []

        payload: dict[str, Any] = {
            "model": self.embedding_model,
            "input": texts,
            "encoding_format": "float",
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions

        response = self._post_with_retries(f"{self.base_url}/embeddings", payload)

        try:
            rows = sorted(response["data"], key=lambda item: item["index"])
            return [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"硅基流动 Embedding 接口响应格式异常: {response}") from exc

    def embed_text(self, text: str, *, dimensions: int | None = None) -> list[float]:
        """单条文本 embedding 的便捷方法。"""

        embeddings = self.embed_texts([text], dimensions=dimensions)
        return embeddings[0]

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post_with_retries(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """带重试的 POST。

        LLM 服务偶发超时很常见，特别是实体关系抽取这种输出较长的请求。
        这里只对网络类异常重试，不吞掉最终错误；如果所有重试都失败，调用方
        仍然能看到明确异常。
        """

        attempts = self.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._post_json(url, payload, self._headers(), self.timeout)
            except RuntimeError as exc:
                last_error = exc
                if attempt >= attempts or not _is_retryable_error(exc):
                    raise
                wait_seconds = min(2 ** (attempt - 1), 8)
                logger.warning(
                    "硅基流动请求失败，准备重试: attempt=%s/%s wait=%ss error=%s",
                    attempt,
                    attempts,
                    wait_seconds,
                    exc,
                )
                time.sleep(wait_seconds)

        raise RuntimeError(f"硅基流动请求失败: {last_error}")


def _urllib_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    """使用标准库发送 JSON POST 请求。

    单独抽出这个函数，是为了让测试可以注入 fake transport，不需要真实访问
    硅基流动，也不需要 monkeypatch 全局网络函数。
    """

    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"硅基流动 HTTP {exc.code}: {error_body}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"硅基流动请求超时: {timeout}s") from exc
    except socket.timeout as exc:
        raise RuntimeError(f"硅基流动请求超时: {timeout}s") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接硅基流动接口: {exc.reason}") from exc

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"硅基流动返回了非 JSON 内容: {body[:500]}") from exc


def _is_retryable_error(error: RuntimeError) -> bool:
    message = str(error)
    return (
        "超时" in message
        or "timed out" in message
        or "无法连接硅基流动接口" in message
        or "HTTP 429" in message
        or "HTTP 500" in message
        or "HTTP 502" in message
        or "HTTP 503" in message
        or "HTTP 504" in message
    )
