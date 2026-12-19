"""Gemini API embedding adapter implementing EmbedderProtocol (D-178).

The hosted embedder for the Railway free profile, where a local model does not fit in 0.5 GB.
Plain HTTP against the Gemini API's ``batchEmbedContents`` method; no vendor SDK (invariant I6).

* **Task types instead of a prefix.** Passages go as ``RETRIEVAL_DOCUMENT`` and queries as
  ``RETRIEVAL_QUERY``, so ``EMBEDDING_QUERY_PREFIX`` must be empty with this provider.
* **Normalized here.** Gemini returns unit vectors only at its full 3072 dimensions; at the
  768 the schema uses, the caller has to L2-normalize.
* **The key never leaves its header.** It is not logged, not in ``repr`` and not in any error
  message. Errors carry the HTTP status only, never the response body.
* **Retries only where nothing else retries.** ``embed`` (ingestion) retries 429, 5xx, timeouts
  and connection errors with backoff that honours ``Retry-After``. ``embed_query`` makes one
  attempt: on the query path the resilience layer owns retries and the time limit (D-148).
"""

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from kb.domain.protocols import (
    EmbedderProtocol,
    EmbedderUnavailableError,
    LLMError,
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MAX_INPUT_TOKENS = 2048
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 30.0


def _error_for_status(status: int) -> LLMError:
    """429 and 503 are overload, other 5xx and 408 transient, any other 4xx a refusal."""
    message = f"Gemini embedding error: HTTP {status}"
    if status in (429, 503):
        return LLMOverloadedError(message)
    if 400 <= status < 500 and status != 408:
        return LLMRejectedError(message)
    return LLMUnavailableError(message)


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds from a numeric ``Retry-After`` header, if the reply has one."""
    raw = response.headers.get("retry-after", "").strip()
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        raise EmbedderUnavailableError("Gemini returned an all-zero embedding.")
    return [v / norm for v in values]


class GeminiEmbedder(EmbedderProtocol):
    """Embeds text with a Gemini embedding model over HTTP.

    Args:
        api_key: Gemini API key (secret).
        model_name: Model id, e.g. ``gemini-embedding-001``.
        dimension: Output dimensionality requested and checked on every vector.
        base_url: API base URL (``.../v1beta``).
        batch_size: Most texts per ``batchEmbedContents`` request.
        timeout_seconds: Socket timeout for one HTTP request.
        max_retries: Retries per request in ``embed`` (ingestion); 0 disables them.
        transport: Optional httpx transport (tests).
        sleep: Optional sleep function (tests).

    Raises:
        ValueError: A required argument is missing or out of range.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        dimension: int,
        base_url: str = DEFAULT_BASE_URL,
        batch_size: int = 50,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A Gemini API key is required.")
        if not model_name.strip():
            raise ValueError("A Gemini embedding model id is required.")
        if dimension <= 0:
            raise ValueError("The embedding dimension must be positive.")
        if batch_size <= 0:
            raise ValueError("The batch size must be positive.")
        self._api_key = api_key
        self._model = model_name.strip().removeprefix("models/")
        self._dimension = dimension
        self._url = f"{base_url.rstrip('/')}/models/{self._model}:batchEmbedContents"
        self._batch_size = batch_size
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._transport = transport
        self._sleep = sleep or asyncio.sleep

    def __repr__(self) -> str:
        return f"GeminiEmbedder(model={self._model!r}, dimension={self._dimension})"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def max_input_tokens(self) -> int:
        """Gemini's input limit for ``gemini-embedding-001``; longer chunks are never made."""
        return MAX_INPUT_TOKENS

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for storage, in batches, retrying transient failures.

        Raises:
            EmbedderUnavailableError: The API failed after the retries, refused the request,
                or returned a malformed reply.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                vectors.extend(await self._with_retries(batch, TASK_DOCUMENT))
            except EmbedderUnavailableError:
                raise
            except LLMError as exc:
                raise EmbedderUnavailableError(str(exc)) from exc
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        """Embed one search query in a single attempt (the resilience layer retries).

        Raises:
            LLMError: The mapped error for the failure (overloaded, rejected, timeout or
                unavailable).
        """
        try:
            return (await self._request([text], TASK_QUERY))[0]
        except _Retryable as exc:
            raise exc.error from exc

    async def _with_retries(self, batch: list[str], task: str) -> list[list[float]]:
        attempt = 0
        while True:
            try:
                return await self._request(batch, task)
            except _Retryable as exc:
                if attempt >= self._max_retries:
                    raise exc.error from exc
                delay = exc.retry_after
                if delay is None:
                    delay = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * 2**attempt)
                    delay *= 0.5 + random.random() / 2  # noqa: S311 (jitter, not security)
                attempt += 1
                logger.warning(
                    "Gemini embedding failed (%s); retry %d of %d in %.1f s",
                    type(exc.error).__name__,
                    attempt,
                    self._max_retries,
                    delay,
                )
                await self._sleep(min(delay, BACKOFF_CAP_SECONDS))

    async def _request(self, batch: list[str], task: str) -> list[list[float]]:
        """One ``batchEmbedContents`` call; raises ``_Retryable`` or a final LLMError."""
        if not batch:
            return []
        body = {
            "requests": [
                {
                    "model": f"models/{self._model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task,
                    "outputDimensionality": self._dimension,
                }
                for text in batch
            ]
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout), transport=self._transport
            ) as client:
                response = await client.post(
                    self._url, json=body, headers={"x-goog-api-key": self._api_key}
                )
        except httpx.TimeoutException as exc:
            raise _Retryable(LLMTimeoutError("Gemini embedding timed out")) from exc
        except httpx.HTTPError as exc:
            raise _Retryable(
                LLMUnavailableError(f"Gemini embedding connection error: {type(exc).__name__}")
            ) from exc
        if response.status_code != 200:
            error = _error_for_status(response.status_code)
            if isinstance(error, LLMRejectedError):
                raise error
            raise _Retryable(error, _retry_after(response))
        return self._vectors(response, len(batch))

    def _vectors(self, response: httpx.Response, expected: int) -> list[list[float]]:
        try:
            data: Any = response.json()
        except ValueError as exc:
            raise EmbedderUnavailableError("Gemini returned a non-JSON response.") from exc
        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != expected:
            raise EmbedderUnavailableError("Gemini returned an unexpected response shape.")
        vectors: list[list[float]] = []
        for item in embeddings:
            values = item.get("values") if isinstance(item, dict) else None
            if not isinstance(values, list) or len(values) != self._dimension:
                raise EmbedderUnavailableError(
                    f"Gemini returned a vector of the wrong size (expected {self._dimension})."
                )
            if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
                raise EmbedderUnavailableError("Gemini returned a non-numeric vector.")
            vectors.append(_normalize([float(v) for v in values]))
        return vectors


class _Retryable(Exception):
    """A transient failure: the error to raise if no retry is left, and the server's delay."""

    def __init__(self, error: LLMError, retry_after: float | None = None) -> None:
        super().__init__(type(error).__name__)
        self.error = error
        self.retry_after = retry_after
