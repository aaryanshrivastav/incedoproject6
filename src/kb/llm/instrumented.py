"""Tracing decorators for embedders and rerankers (I7: every model call is visible in one place).

The retriever and the ingestion pipeline hold an embedder or reranker directly, so each is wrapped
once where it is built (``llm/factory.py`` and the app factory). The wrappers record one
``embed.call`` or ``rerank.call`` span per call and forward everything else unchanged. With tracing
off they add one attribute lookup.
"""

from typing import Any

from kb.cache.embeddings import EmbeddingCache
from kb.domain.protocols import (
    EmbedderProtocol,
    EmbedderUnavailableError,
    LLMError,
    RerankerProtocol,
    ScoredCandidate,
    ServiceBusyError,
)
from kb.ingestion.tokens import ApproxTokenCounter
from kb.llm.resilience import Resilience, Target
from kb.observability.tracing import model_call

_FALLBACK_COUNTER = ApproxTokenCounter()


def _estimate_tokens(embedder: Any, texts: list[str]) -> tuple[int, bool]:
    """Token count for embedding input: the model's own tokenizer when it has one, else a guess."""
    counter = getattr(embedder, "count_tokens", None)
    if callable(counter):
        try:
            return sum(int(counter(t)) for t in texts), False
        except Exception:
            pass
    return sum(_FALLBACK_COUNTER.count_tokens(t) for t in texts), True


class InstrumentedEmbedder:
    """Wraps an EmbedderProtocol; embeddings report no usage, so tokens are counted here."""

    def __init__(
        self,
        inner: EmbedderProtocol,
        resilience: Resilience | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self._inner = inner
        self._resilience = resilience
        self._cache = cache

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def model_name(self) -> str:
        return str(getattr(self._inner, "model_name", "unknown"))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        with model_call("embed", "embed", self.model_name, texts=len(texts)) as call:
            vectors = await self._inner.embed(texts)
            tokens, estimated = _estimate_tokens(self._inner, texts)
            call.finish(tokens_in=tokens, tokens_out=0, estimated=estimated)
        return vectors

    async def _embed_query_resilient(self, text: str) -> list[float]:
        """One query embedding with a time limit and retries; any failure is a 503 upstream_error.

        Only the query path is bounded: ingestion embeds whole documents (``embed``) and may take
        far longer than a query timeout. There is no fallback embedder (a different model would
        search a different vector space).
        """
        assert self._resilience is not None

        async def op(_target: Target) -> list[float]:
            try:
                return await self._inner.embed_query(text)
            except LLMError:
                raise
            except Exception as exc:
                raise EmbedderUnavailableError(type(exc).__name__) from exc

        try:
            vector, _info = await self._resilience.call(
                "embed", [Target(self._inner, self.model_name)], op, gated=False
            )
        except (EmbedderUnavailableError, ServiceBusyError):
            raise
        except LLMError as exc:
            raise EmbedderUnavailableError(type(exc).__name__) from exc
        return vector

    async def embed_query(self, text: str) -> list[float]:
        """Embed one query: from the cache when it holds the vector, else from the model.

        A hit makes no model call (no span, no tokens, no breaker traffic). A Redis failure is a
        bypass, never an error (D-152).
        """
        if self._cache is not None:
            cached = await self._cache.get(text)
            if cached is not None:
                return cached
        with model_call("embed", "embed", self.model_name, texts=1) as call:
            if self._resilience is None:
                vector = await self._inner.embed_query(text)
            else:
                vector = await self._embed_query_resilient(text)
            tokens, estimated = _estimate_tokens(self._inner, [text])
            call.finish(tokens_in=tokens, tokens_out=0, estimated=estimated)
        if self._cache is not None:
            await self._cache.put(text, vector)
        return vector


class InstrumentedReranker:
    """Wraps a RerankerProtocol; rerank calls have no token cost."""

    def __init__(self, inner: RerankerProtocol, resilience: Resilience | None = None) -> None:
        self._inner = inner
        self._resilience = resilience

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def model_name(self) -> str:
        return str(getattr(self._inner, "model_name", "unknown"))

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        with model_call("rerank", "rerank", self.model_name, items=len(candidates)) as call:
            if self._resilience is None:
                scored = await self._inner.rerank(query, candidates)
            else:
                # One attempt: the stage falls back to the fused order, which is faster than a
                # retry. The time limit and the breaker still apply.
                async def op(_target: Target) -> list[ScoredCandidate]:
                    return await self._inner.rerank(query, candidates)

                scored, _info = await self._resilience.call(
                    "rerank", [Target(self._inner, self.model_name)], op, gated=False, attempts=1
                )
            call.finish(tokens_in=0, tokens_out=0)
        return scored


def instrument_embedder(
    embedder: EmbedderProtocol,
    resilience: Resilience | None = None,
    cache: EmbeddingCache | None = None,
) -> EmbedderProtocol:
    """Wrap an embedder once; an already wrapped one is returned as it is.

    ``cache`` is given only by the API app: the CLI, evaluation, red-team and prompt-compare
    runs never pass one, so they always measure the real embedder (D-152).
    """
    if isinstance(embedder, InstrumentedEmbedder):
        return embedder
    return InstrumentedEmbedder(embedder, resilience, cache)


def instrument_reranker(
    reranker: RerankerProtocol, resilience: Resilience | None = None
) -> RerankerProtocol:
    """Wrap a reranker once; an already wrapped one is returned as it is."""
    if isinstance(reranker, InstrumentedReranker):
        return reranker
    return InstrumentedReranker(reranker, resilience)
