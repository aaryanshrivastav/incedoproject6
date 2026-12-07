"""End-to-end retriever orchestrating hybrid retrieval and reranking."""

from contextvars import ContextVar

from kb.domain.retrieval import AccessContext, ScoredChunk
from kb.observability.tracing import span
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage

# Best vector similarity of the current retrieval, set by ``Retriever.retrieve`` for the caller
# in the same task. A ContextVar keeps concurrent requests apart on a shared service.
_top_vector_similarity: ContextVar[float | None] = ContextVar("top_vector_similarity", default=None)


class Retriever:
    """Orchestrates hybrid candidate retrieval and subsequent candidate reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        rerank_stage: RerankStage,
    ) -> None:
        """Initialize retriever with hybrid retrieval and reranking components."""
        self.hybrid_retriever = hybrid_retriever
        self.rerank_stage = rerank_stage

    async def retrieve(
        self,
        query: str,
        access: AccessContext,
    ) -> list[ScoredChunk]:
        """Execute hybrid search and candidate reranking under access controls.

        Also records the best vector similarity seen before reranking trims the list, for
        ``retrieve_with_signal``. A word-overlap reranker can drop the chunk the vector search
        found most similar, so the relevance gate reads the signal from the full list (D-083).

        Args:
            query: User search query.
            access: Verified AccessContext (org_id, hub_id, user_tags). Required.

        Returns:
            List of ScoredChunk candidates sorted by final relevance score.
        """
        # 1. Fetch candidate chunks from vector and full-text search fused by RRF
        with span("retrieve") as retrieve_span:
            candidates = await self.hybrid_retriever.retrieve(query, access)
            retrieve_span.set(candidates=len(candidates))
        sims = [c.vector_similarity for c in candidates if c.vector_similarity is not None]
        _top_vector_similarity.set(max(sims) if sims else None)

        # 2. Score and reorder candidates via reranking stage
        with span("rerank") as rerank_span:
            reranked = await self.rerank_stage.rerank(query, candidates)
            rerank_span.set(
                items=len(candidates),
                candidates=len(reranked),
                reranker=str(getattr(self.rerank_stage.reranker, "model_name", "unknown")),
            )
        return reranked

    async def retrieve_with_signal(
        self,
        query: str,
        access: AccessContext,
    ) -> tuple[list[ScoredChunk], float | None]:
        """Run ``retrieve`` and return its chunks with the best pre-rerank vector similarity.

        Returns:
            ``(chunks, top_vector_similarity)``; the similarity is None when no candidate came
            from the vector search (or a subclass replaced ``retrieve`` without setting it).
        """
        _top_vector_similarity.set(None)
        chunks = await self.retrieve(query, access)
        return chunks, _top_vector_similarity.get()
