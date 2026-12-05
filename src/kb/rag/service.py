"""High-level RAG service coordinating retrieval, context assembly, and answer generation."""

import logging
from collections.abc import AsyncIterator
from uuid import UUID

from pydantic import BaseModel, Field

from kb.domain.answers import AnswerResult, RefusalReason, ResponseKind
from kb.domain.retrieval import AccessContext, ContextBundle, ScoredChunk
from kb.generation.generator import Generator
from kb.rag.catalog import CATALOG_MODEL, CATALOG_PROMPT_VERSION, CatalogLister
from kb.rag.intent import is_catalog_question, parse_summary_request, split_parts
from kb.rag.multipart import MultiPartPlan, MultiPartRoute
from kb.rag.summary import DocumentSummarizer, SummaryPlan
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


def _with_note(result: AnswerResult, note: str | None) -> AnswerResult:
    """Append the coverage note to a real summary (not a refusal), after citations are checked."""
    if note is None or result.refusal:
        return result
    return result.model_copy(update={"answer": f"{result.answer.rstrip()}\n\n_{note}_"})


class RagTrace(BaseModel):
    """Detailed intermediate retrieval and context artifacts for a single ask call."""

    candidates: list[ScoredChunk] = Field(default_factory=list)
    bundle: ContextBundle
    top_score: float | None = None
    top_vector_similarity: float | None = None


class RagService:
    """Service orchestrating end-to-end question answering pipeline."""

    def __init__(
        self,
        retriever: Retriever,
        assembler: ContextAssembler,
        generator: Generator,
        refusal_min_score: float | None = None,
        refusal_min_vector_similarity: float | None = None,
        catalog: CatalogLister | None = None,
        summarizer: DocumentSummarizer | None = None,
        summary_generator: Generator | None = None,
        multipart: MultiPartRoute | None = None,
    ) -> None:
        """Initialize RAG service with retrieval, assembly, and generation components.

        Args:
            retriever: Hybrid retrieval and rerank stage.
            assembler: Context assembler.
            generator: Cited answer generator.
            refusal_min_score: Relevance threshold. ``None`` turns gating off; any number,
                including 0.0 and negatives (cross-encoder logits), gates (audit M1, D-065).
            refusal_min_vector_similarity: Refuse when the best vector similarity among the
                retrieved candidates is below this value. ``None`` turns it off (D-083).
            catalog: Answers questions that ask for the document list straight from the
                database, with no retrieval or model call (D-085). ``None`` turns it off.
            summarizer: Resolves and samples one document for "summarize the document"
                questions (D-086). ``None`` turns the summary route off.
            summary_generator: Generator with the summarize prompt; defaults to ``generator``.
            multipart: Answers prompts that ask several questions, one retrieval per part
                (D-087). ``None`` turns the multi-part route off.
        """
        self.retriever = retriever
        self.assembler = assembler
        self.generator = generator
        self.refusal_min_score = refusal_min_score
        self.refusal_min_vector_similarity = refusal_min_vector_similarity
        self.catalog = catalog
        self.summarizer = summarizer
        self.summary_generator = summary_generator or generator
        self.multipart = multipart

        if refusal_min_score is None:
            logger.warning(
                "Refusal gating is OFF (REFUSAL_MIN_SCORE is not set): every off-topic question "
                "costs a full model call and weak evidence reaches the model."
            )
        else:
            logger.info("Refusal gating is ON: top score below %.4f is refused.", refusal_min_score)

    def _precheck(
        self, bundle: ContextBundle, top_vector_similarity: float | None = None
    ) -> AnswerResult | None:
        """Return a refusal when the context cannot support an answer, else None.

        Runs before any LLM call so empty or weak context never reaches the model (I2).
        Shared by the JSON and streaming flows so both refuse identically.

        Args:
            bundle: Assembled context for the question.
            top_vector_similarity: Best vector similarity among the retrieved candidates.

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

        if self.refusal_min_vector_similarity is not None and (
            top_vector_similarity is None
            or top_vector_similarity < self.refusal_min_vector_similarity
        ):
            logger.info(
                "Pre-check refusal: best vector similarity %.4f is below threshold %.4f.",
                top_vector_similarity or 0.0,
                self.refusal_min_vector_similarity,
            )
            return self.generator.build_refusal(
                RefusalReason.low_relevance,
                LOW_RELEVANCE_MESSAGE,
                model=model_name,
                context_chunk_ids=[item.chunk_id for item in bundle.items],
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

    async def _summary_plan(
        self, question: str, access: AccessContext, focus_document_id: UUID | None
    ) -> SummaryPlan | None:
        """Return the summary plan when the question asks to summarize one document."""
        if self.summarizer is None:
            return None
        request = parse_summary_request(question)
        if request is None:
            return None
        return await self.summarizer.plan(access, request.title_hint, focus_document_id)

    async def _multipart_plan(self, question: str, access: AccessContext) -> MultiPartPlan | None:
        """Return the routed parts when the prompt asks several separate questions."""
        if self.multipart is None:
            return None
        split = split_parts(question, self.multipart.max_parts)
        if split is None:
            return None
        return await self.multipart.plan(split, access)

    def _message_result(self, text: str) -> AnswerResult:
        """A database-made reply (clarification or empty document): catalog kind, no model."""
        return AnswerResult(
            answer=text,
            kind=ResponseKind.catalog,
            prompt_version=CATALOG_PROMPT_VERSION,
            model=CATALOG_MODEL,
        )

    async def ask_detailed(
        self,
        question: str,
        access: AccessContext,
        focus_document_id: UUID | None = None,
    ) -> tuple[AnswerResult, RagTrace]:
        """Execute end-to-end RAG flow and return both AnswerResult and RagTrace."""
        if self.catalog is not None and is_catalog_question(question):
            return await self.catalog.list_documents(access), RagTrace(bundle=ContextBundle())

        plan = await self._summary_plan(question, access, focus_document_id)
        if plan is not None:
            if plan.bundle is None:
                return self._message_result(plan.message or ""), RagTrace(bundle=ContextBundle())
            result = await self.summary_generator.generate(question, plan.bundle)
            return _with_note(result, plan.note), RagTrace(bundle=plan.bundle)

        multi = await self._multipart_plan(question, access)
        if multi is not None and self.multipart is not None:
            multi_result: AnswerResult | None = None
            if multi.model_question is not None and multi.bundle.items:
                multi_result = await self.multipart.generator.generate(
                    multi.model_question, multi.bundle
                )
            return self.multipart.compose(multi, multi_result), RagTrace(bundle=multi.bundle)

        candidates, top_vec = await self.retriever.retrieve_with_signal(question, access)
        bundle = await self.assembler.assemble(candidates)
        trace = RagTrace(
            candidates=candidates,
            bundle=bundle,
            top_score=bundle.top_score,
            top_vector_similarity=top_vec,
        )

        refusal = self._precheck(bundle, top_vec)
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
        focus_document_id: UUID | None = None,
    ) -> AsyncIterator[tuple[str, object]]:
        """Stream RAG execution: ('meta', trace), ('token', delta)*, ('final', (res, trace))."""
        if self.catalog is not None and is_catalog_question(question):
            empty = RagTrace(bundle=ContextBundle())
            yield ("meta", empty)
            yield ("final", (await self.catalog.list_documents(access), empty))
            return

        plan = await self._summary_plan(question, access, focus_document_id)
        if plan is not None:
            if plan.bundle is None:
                empty = RagTrace(bundle=ContextBundle())
                yield ("meta", empty)
                yield ("final", (self._message_result(plan.message or ""), empty))
                return
            summary_trace = RagTrace(bundle=plan.bundle)
            yield ("meta", summary_trace)
            async for kind, payload in self.summary_generator.generate_stream(
                question, plan.bundle
            ):
                if kind == "token":
                    yield ("token", payload)
                elif kind == "result":
                    assert isinstance(payload, AnswerResult)
                    yield ("final", (_with_note(payload, plan.note), summary_trace))
            return

        multi = await self._multipart_plan(question, access)
        if multi is not None and self.multipart is not None:
            multi_trace = RagTrace(bundle=multi.bundle)
            yield ("meta", multi_trace)
            if multi.model_question is None or not multi.bundle.items:
                yield ("final", (self.multipart.compose(multi, None), multi_trace))
                return
            async for kind, payload in self.multipart.generator.generate_stream(
                multi.model_question, multi.bundle
            ):
                if kind == "token":
                    yield ("token", payload)
                elif kind == "result":
                    assert isinstance(payload, AnswerResult)
                    yield ("final", (self.multipart.compose(multi, payload), multi_trace))
            return

        candidates, top_vec = await self.retriever.retrieve_with_signal(question, access)
        bundle = await self.assembler.assemble(candidates)
        trace = RagTrace(
            candidates=candidates,
            bundle=bundle,
            top_score=bundle.top_score,
            top_vector_similarity=top_vec,
        )
        yield ("meta", trace)

        refusal = self._precheck(bundle, top_vec)
        if refusal is not None:
            yield ("final", (refusal, trace))
            return

        async for kind, payload in self.generator.generate_stream(question, bundle):
            if kind == "token":
                yield ("token", payload)
            elif kind == "result":
                yield ("final", (payload, trace))
