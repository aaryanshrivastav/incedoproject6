"""Tracing decorators for embedders and rerankers (I7: every model call is visible in one place).

The retriever and the ingestion pipeline hold an embedder or reranker directly, so each is wrapped
once where it is built (``llm/factory.py`` and the app factory). The wrappers record one
``embed.call`` or ``rerank.call`` span per call and forward everything else unchanged. With tracing
off they add one attribute lookup.
"""

from typing import Any

from kb.domain.protocols import EmbedderProtocol, RerankerProtocol, ScoredCandidate
from kb.ingestion.tokens import ApproxTokenCounter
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

    def __init__(self, inner: EmbedderProtocol) -> None:
        self._inner = inner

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

    async def embed_query(self, text: str) -> list[float]:
        with model_call("embed", "embed", self.model_name, texts=1) as call:
            vector = await self._inner.embed_query(text)
            tokens, estimated = _estimate_tokens(self._inner, [text])
            call.finish(tokens_in=tokens, tokens_out=0, estimated=estimated)
        return vector


class InstrumentedReranker:
    """Wraps a RerankerProtocol; rerank calls have no token cost."""

    def __init__(self, inner: RerankerProtocol) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def model_name(self) -> str:
        return str(getattr(self._inner, "model_name", "unknown"))

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        with model_call("rerank", "rerank", self.model_name, items=len(candidates)) as call:
            scored = await self._inner.rerank(query, candidates)
            call.finish(tokens_in=0, tokens_out=0)
        return scored


def instrument_embedder(embedder: EmbedderProtocol) -> EmbedderProtocol:
    """Wrap an embedder once; an already wrapped one is returned as it is."""
    if isinstance(embedder, InstrumentedEmbedder):
        return embedder
    return InstrumentedEmbedder(embedder)


def instrument_reranker(reranker: RerankerProtocol) -> RerankerProtocol:
    """Wrap a reranker once; an already wrapped one is returned as it is."""
    if isinstance(reranker, InstrumentedReranker):
        return reranker
    return InstrumentedReranker(reranker)
