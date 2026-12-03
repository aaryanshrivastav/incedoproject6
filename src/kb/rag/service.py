"""High-level RAG service coordinating retrieval, context assembly, and answer generation."""

import logging
from collections.abc import AsyncIterator

from pydantic import BaseModel, Field

from kb.domain.answers import AnswerResult, RefusalReason
from kb.domain.retrieval import AccessContext, ContextBundle, ScoredChunk
from kb.generation.generator import Generator
from kb.retrieval.context import ContextAssembler
from kb.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

NO_CONTEXT_MESSAGE = (
    "I cannot answer this question because no relevant documents "
    "were found in your accessible knowledge base."
)
LOW_RELEVANCE_MESSAGE = (
    "I cannot answer this question because the retrieved evidence "
    "is below the required relevance confidence threshold."
)


class RagTrace(BaseModel):
    """Detailed intermediate retrieval and context artifacts for a single ask call."""

    candidates: list[ScoredChunk] = Field(default_factory=list)
    bundle: ContextBundle
    top_score: float | None = None


class RagService:
    """Service orchestrating end-to-end question answering pipeline."""

    def __init__(
        self,
        retriever: Retriever,
        assembler: ContextAssembler,
        generator: Generator,
        refusal_min_score: float | None = None,
    ) -> None:
        """Initialize RAG service with retrieval, assembly, and generation components.

        Args:
            retriever: Hybrid retrieval and rerank stage.
            assembler: Context assembler.
            generator: Cited answer generator.
            refusal_min_score: Relevance threshold. ``None`` turns gating off; any number,
                including 0.0 and negatives (cross-encoder logits), gates (audit M1, D-065).
        """
        self.retriever = retriever
        self.assembler = assembler
        self.generator = generator
        self.refusal_min_score = refusal_min_score

        if refusal_min_score is None:
            logger.warning(
                "Refusal gating is OFF (REFUSAL_MIN_SCORE is not set): every off-topic question "
                "costs a full model call and weak evidence reaches the model."
            )
        else:
            logger.info("Refusal gating is ON: top score below %.4f is refused.", refusal_min_score)

    def _precheck(self, bundle: ContextBundle) -> AnswerResult | None:
        """Return a refusal when the context cannot support an answer, else None.

        Runs before any LLM call so empty or weak context never reaches the model (I2).
        Shared by the JSON and streaming flows so both refuse identically.

        Args:
            bundle: Assembled context for the question.

        Returns:
            A ``no_context`` refusal when the bundle is empty, a ``low_relevance`` refusal
            when relevance gating is on (``refusal_min_score`` is not None) and the best score
            is missing or below it, otherwise None.
        """
        model_name = self.generator.client.model_name

        if not bundle.items:
            logger.info("Pre-check refusal: no eligible context found for query.")
            return self.generator.build_refusal(
                RefusalReason.no_context,
                NO_CONTEXT_MESSAGE,
                model=model_name,
                context_chunk_ids=[],
            )

        if self.refusal_min_score is not None and (
            bundle.top_score is None or bundle.top_score < self.refusal_min_score
        ):
            logger.info(
                "Pre-check refusal: top score %.4f is below threshold %.4f.",
                bundle.top_score or 0.0,
                self.refusal_min_score,
            )
            return self.generator.build_refusal(
                RefusalReason.low_relevance,
                LOW_RELEVANCE_MESSAGE,
                model=model_name,
                context_chunk_ids=[item.chunk_id for item in bundle.items],
            )

        return None

    async def ask_detailed(
        self,
        question: str,
        access: AccessContext,
    ) -> tuple[AnswerResult, RagTrace]:
        """Execute end-to-end RAG flow and return both AnswerResult and RagTrace."""
        candidates = await self.retriever.retrieve(question, access)
        bundle = await self.assembler.assemble(candidates)
        trace = RagTrace(
            candidates=candidates,
            bundle=bundle,
            top_score=bundle.top_score,
        )

        refusal = self._precheck(bundle)
        if refusal is not None:
            return refusal, trace

        # Generate cited answer via LLM
        result = await self.generator.generate(question, bundle)
        return result, trace

    async def ask(
        self,
        question: str,
        access: AccessContext,
    ) -> AnswerResult:
        """Execute end-to-end RAG answer flow under access control constraints."""
        result, _ = await self.ask_detailed(question, access)
        return result

    async def ask_stream(
        self,
        question: str,
        access: AccessContext,
    ) -> AsyncIterator[tuple[str, object]]:
        """Stream RAG execution: ('meta', trace), ('token', delta)*, ('final', (res, trace))."""
        candidates = await self.retriever.retrieve(question, access)
        bundle = await self.assembler.assemble(candidates)
        trace = RagTrace(
            candidates=candidates,
            bundle=bundle,
            top_score=bundle.top_score,
        )
        yield ("meta", trace)

        refusal = self._precheck(bundle)
        if refusal is not None:
            yield ("final", (refusal, trace))
            return

        async for kind, payload in self.generator.generate_stream(question, bundle):
            if kind == "token":
                yield ("token", payload)
            elif kind == "result":
                yield ("final", (payload, trace))
