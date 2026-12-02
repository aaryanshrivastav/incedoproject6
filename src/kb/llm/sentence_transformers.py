"""Local embedding and reranking adapters using sentence-transformers (vendor-isolated)."""

import asyncio

from kb.domain.protocols import EmbedderProtocol, RerankerProtocol, ScoredCandidate


class SentenceTransformersEmbedder(EmbedderProtocol):
    """Local embedding generator using sentence-transformers models."""

    def __init__(self, model_name: str, dimension: int = 768, query_prefix: str = "") -> None:
        """Initialize sentence-transformers model.

        Args:
            model_name: Hugging Face model identifier.
            dimension: Expected vector dimensionality.
            query_prefix: Instruction prepended to search queries only, never to passages
                (``EMBEDDING_QUERY_PREFIX``). Empty for models without a query convention.
        """
        # Lazy import of vendor SDK strictly within src/kb/llm/ (Invariant I6)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers package is required for local embeddings. "
                "Install it via `uv add sentence-transformers`."
            ) from e

        self._model_name = model_name
        self._dimension = dimension
        self._query_prefix = query_prefix
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality."""
        return self._dimension

    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model_name

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embeddings asynchronously in thread pool."""
        if not texts:
            return []

        def _encode() -> list[list[float]]:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [[float(x) for x in vec] for vec in embeddings]

        return await asyncio.to_thread(_encode)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search query, with the configured query instruction in front."""
        return (await self.embed([f"{self._query_prefix}{text}"]))[0]


class SentenceTransformersReranker(RerankerProtocol):
    """Local cross-encoder reranker using sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        """Initialize cross-encoder model."""
        # Lazy import of vendor SDK strictly within src/kb/llm/ (Invariant I6)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "sentence-transformers package is required for local reranking. "
                "Install it via `uv add sentence-transformers`."
            ) from e

        self._model_name = model_name
        self._model = CrossEncoder(model_name)

    @property
    def model_name(self) -> str:
        """Return the cross-encoder model name."""
        return self._model_name

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        """Score and sort candidates by cross-encoder relevance descending."""
        if not candidates:
            return []

        def _predict() -> list[ScoredCandidate]:
            pairs = [(query, cand) for cand in candidates]
            scores = self._model.predict(pairs, show_progress_bar=False)
            scored = [
                ScoredCandidate(index=idx, text=candidates[idx], score=float(score))
                for idx, score in enumerate(scores)
            ]
            scored.sort(key=lambda c: (-c.score, c.index))
            return scored

        return await asyncio.to_thread(_predict)
