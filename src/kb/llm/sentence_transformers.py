"""Local embedding and reranking adapters using sentence-transformers (vendor-isolated)."""

import asyncio
import copy
import threading
from typing import Any

from kb.domain.protocols import EmbedderProtocol, RerankerProtocol, ScoredCandidate


class TokenizerCounter:
    """Counts tokens with a Hugging Face tokenizer (satisfies ``ingestion.tokens.TokenCounter``).

    The chunker needs the embedder's own wordpiece counts: a characters-divided-by-four estimate
    undercounts numbers, codes and table text, so a chunk the chunker thought fit in 512 tokens
    could be silently truncated when embedded (audit M7). Special tokens are not counted.
    A lock serializes calls because fast tokenizers are not safe to share across threads.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        """Return the number of wordpiece tokens in ``text``."""
        if not text:
            return 0
        with self._lock:
            ids = self._tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)[
                "input_ids"
            ]
        return len(ids)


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
        self._counter: TokenizerCounter | None = None
        self._counter_lock = threading.Lock()

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality."""
        return self._dimension

    def count_tokens(self, text: str) -> int:
        """Count the tokens this model's tokenizer produces for ``text`` (no special tokens)."""
        return self._token_counter().count_tokens(text)

    def _token_counter(self) -> TokenizerCounter:
        """Build the counter on first use (queries never need it).

        It owns a private copy of the tokenizer: the encoder's tokenizer runs in worker threads
        while chunking counts on the caller's thread, and one fast tokenizer must not be used by
        two threads at once.
        """
        with self._counter_lock:
            if self._counter is None:
                self._counter = TokenizerCounter(copy.deepcopy(self._model.tokenizer))
            return self._counter

    @property
    def max_input_tokens(self) -> int:
        """Longest text, in tokens, that is embedded without truncation (room for [CLS]/[SEP])."""
        return max(1, int(self._model.max_seq_length or 512) - 2)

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
