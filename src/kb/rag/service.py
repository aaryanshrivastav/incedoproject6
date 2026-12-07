"""High-level RAG service coordinating retrieval, context assembly, and answer generation."""

import logging
import re
from collections.abc import AsyncIterator, Iterator
from typing import cast
from uuid import UUID

from pydantic import BaseModel, Field

from kb.cache.answers import AnswerCache, CacheLookup
from kb.domain.answers import AnswerResult, RefusalReason, ResponseKind
from kb.domain.retrieval import AccessContext, ContextBundle, ScoredChunk
from kb.generation.generator import Generator
from kb.guardrails.context_guard import CandidateScreen, ContextGuard
from kb.guardrails.output_guard import OutputGuard
from kb.observability.tracing import note, record_guard, record_retrieval, span
from kb.rag.catalog import CATALOG_MODEL, CATALOG_PROMPT_VERSION, CatalogLister
from kb.rag.intent import is_catalog_question, parse_summary_request, split_parts
from kb.rag.multipart import MultiPartPlan, MultiPartRoute
from kb.rag.summary import DocumentSummarizer, SummaryPlan
from kb.retrieval.context import ContextAssembler
from kb.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

TOKEN_PIECE_CHARS = 40
_WORD_PIECE = re.compile(r"\S+\s*|\s+")


def token_pieces(text: str, size: int = TOKEN_PIECE_CHARS) -> Iterator[str]:
    """Cut ``text`` into pieces of about ``size`` characters, only at word boundaries.

    The pieces joined back together equal ``text`` exactly. A word longer than ``size`` stays
    whole. Used to stream an answer that has already been checked (D-095).
    """
    current = ""
    for word in _WORD_PIECE.findall(text):
        if current and len(current) + len(word) > size:
            yield current
            current = ""
        current += word
    if current:
        yield current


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
    cache_hit: bool = False
    """True when the answer came from the answer cache (D-153); the bundle is then empty."""
    cached_chunk_ids: list[UUID] | None = None
    """The context chunk IDs of a cached answer (the bundle itself is not stored)."""

    def context_chunk_ids(self) -> list[UUID]:
        """The chunk IDs the answer was built from: the bundle's, or the cached answer's."""
        if self.cached_chunk_ids is not None:
            return list(self.cached_chunk_ids)
        return [item.chunk_id for item in self.bundle.items]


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
        context_guard: ContextGuard | None = None,
        output_guard: OutputGuard | None = None,
        stream_mode: str = "provisional",
        answer_cache: AnswerCache | None = None,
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
            context_guard: Screens retrieved chunks before the model sees them (D-093).
                ``None`` turns it off.
            output_guard: Checks every model-written answer before it is returned (D-094).
                ``None`` turns it off.
            stream_mode: ``validated`` buffers the model's text, checks it, then streams the
                checked answer; ``provisional`` streams the raw model text as it is written
                and the ``final`` event replaces it (D-095).
            multipart: Answers prompts that ask several questions, one retrieval per part
                (D-087). ``None`` turns the multi-part route off.
            answer_cache: Signed cache of final guarded answers, consulted after the guard and
                rewrite and before retrieval, for the plain question route only (D-153).
                ``None`` turns it off.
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
        self.context_guard = context_guard
        self.output_guard = output_guard
        self.stream_mode = stream_mode
        self.answer_cache = answer_cache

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

    def _screen_candidates(
        self, candidates: list[ScoredChunk]
    ) -> tuple[list[ScoredChunk], CandidateScreen | None]:
        """Drop injection-like chunks before assembly (so a dropped chunk frees budget)."""
        if self.context_guard is None:
            return candidates, None
        screen = self.context_guard.filter_candidates(candidates)
        return screen.kept, screen

    def _screen_bundle(self, bundle: ContextBundle) -> ContextBundle:
        """Screen a bundle built by the summary or multi-part route."""
        if self.context_guard is None:
            return bundle
        return self.context_guard.screen_bundle(bundle)

    async def _guard_answer(
        self, result: AnswerResult, bundle: ContextBundle, generator: Generator, question: str
    ) -> AnswerResult:
        """Run the output guard on a model-written answer (refusals pass through)."""
        if self.output_guard is None:
            return result
        with span("guard_output"):
            guarded = await self.output_guard.check(
                result, bundle, generator.system_prompt, question=question
            )
        for stage in guarded.guardrail.stages:
            record_guard(stage.stage, stage.action.value, reason_codes=stage.reason_codes)
        note(guardrail_action=guarded.guardrail.action.value)
        return guarded

    def _empty_context_refusal(self, bundle: ContextBundle) -> AnswerResult:
        return self.generator.build_refusal(
            RefusalReason.no_context,
            NO_CONTEXT_MESSAGE,
            model=self.generator.client.model_name,
            context_chunk_ids=[],
        )

    async def _cache_lookup(self, question: str, access: AccessContext) -> CacheLookup:
        """Look the question up in the answer cache (a no-op miss when it is off)."""
        if self.answer_cache is None:
            return CacheLookup(key=None)
        return await self.answer_cache.lookup(access, question)

    async def _cache_store(self, lookup: CacheLookup, result: AnswerResult) -> None:
        """Store a finished, guarded result if the cache is on and the result may be cached."""
        if self.answer_cache is not None and lookup.key is not None:
            await self.answer_cache.store(lookup, result)

    @staticmethod
    def _cache_trace(result: AnswerResult) -> RagTrace:
        """The trace of a cache hit: no retrieval happened, only the chunk IDs are known."""
        return RagTrace(
            bundle=ContextBundle(), cache_hit=True, cached_chunk_ids=list(result.context_chunk_ids)
        )

    async def _retrieve_context(
        self, question: str, access: AccessContext
    ) -> tuple[RagTrace, ContextBundle, float | None]:
        """Retrieve, screen and assemble the context; records the stage spans and the table."""
        candidates, top_vec = await self.retriever.retrieve_with_signal(question, access)
        with span("context_guard"):
            kept, screen = self._screen_candidates(candidates)
        with span("assemble") as assemble_span:
            bundle = await self.assembler.assemble(kept)
            assemble_span.set(
                in_context=len(bundle.items),
                dropped=len(bundle.dropped),
                context_tokens=bundle.total_tokens,
            )
        if screen is not None and self.context_guard is not None:
            with span("context_guard"):
                bundle = self.context_guard.apply(bundle, screen)
            record_guard(
                "context",
                "block" if screen.dropped else ("flag" if screen.suspicious else "allow"),
                reason_codes=sorted({str(d.get("reason", "")) for d in screen.dropped}),
                entities=len(screen.dropped),
            )
        record_retrieval(
            candidates,
            {str(item.chunk_id) for item in bundle.items},
            [*bundle.dropped, *(screen.dropped if screen is not None else [])],
        )
        trace = RagTrace(
            candidates=candidates,
            bundle=bundle,
            top_score=bundle.top_score,
            top_vector_similarity=top_vec,
        )
        return trace, bundle, top_vec

    async def ask_detailed(
        self,
        question: str,
        access: AccessContext,
        focus_document_id: UUID | None = None,
    ) -> tuple[AnswerResult, RagTrace]:
        """Execute end-to-end RAG flow and return both AnswerResult and RagTrace.

        Order: retrieve, context guard, assemble, pre-check, generate (citations validated),
        output guard. Callers persist the returned, guarded result.
        """
        if self.catalog is not None and is_catalog_question(question):
            return await self.catalog.list_documents(access), RagTrace(bundle=ContextBundle())

        plan = await self._summary_plan(question, access, focus_document_id)
        if plan is not None:
            if plan.bundle is None:
                return self._message_result(plan.message or ""), RagTrace(bundle=ContextBundle())
            summary_bundle = self._screen_bundle(plan.bundle)
            if not summary_bundle.items:
                return self._empty_context_refusal(summary_bundle), RagTrace(bundle=summary_bundle)
            with span("generate"):
                result = await self.summary_generator.generate(question, summary_bundle)
            result = await self._guard_answer(
                result, summary_bundle, self.summary_generator, question
            )
            return _with_note(result, plan.note), RagTrace(bundle=summary_bundle)

        multi = await self._multipart_plan(question, access)
        if multi is not None and self.multipart is not None:
            multi.bundle = self._screen_bundle(multi.bundle)
            multi_result: AnswerResult | None = None
            if multi.model_question is not None and multi.bundle.items:
                with span("generate"):
                    multi_result = await self.multipart.generator.generate(
                        multi.model_question, multi.bundle
                    )
                multi_result = await self._guard_answer(
                    multi_result, multi.bundle, self.multipart.generator, multi.model_question
                )
            return self.multipart.compose(multi, multi_result), RagTrace(bundle=multi.bundle)

        lookup = await self._cache_lookup(question, access)
        if lookup.result is not None:
            return lookup.result, self._cache_trace(lookup.result)

        trace, bundle, top_vec = await self._retrieve_context(question, access)

        refusal = self._precheck(bundle, top_vec)
        if refusal is not None:
            await self._cache_store(lookup, refusal)
            return refusal, trace

        # Generate cited answer via LLM, then check it before anyone sees or stores it
        with span("generate"):
            result = await self.generator.generate(question, bundle)
        guarded = await self._guard_answer(result, bundle, self.generator, question)
        await self._cache_store(lookup, guarded)
        return guarded, trace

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
        """Stream RAG execution as ``(kind, payload)`` events.

        ``validated`` mode (D-095): ``status`` events (retrieving, generating, checking), one
        ``meta``, then ``token`` events cut from the answer that passed the guards, then
        ``final``. The model's own text is never sent, so blocked or stripped text cannot
        reach a client. ``provisional`` mode: ``meta``, the model's raw ``token`` deltas, then
        ``final``, which replaces them; no ``status`` events.
        """
        validated = self.stream_mode == "validated"
        async for kind, payload in self._stream_events(question, access, focus_document_id):
            if kind == "status":
                if validated:
                    yield (kind, payload)
            elif kind == "token":
                if not validated:
                    yield (kind, payload)
            elif kind == "final" and validated:
                final_result = cast(tuple[AnswerResult, RagTrace], payload)[0]
                if not final_result.refusal:
                    for piece in token_pieces(final_result.answer):
                        yield ("token", piece)
                yield (kind, payload)
            else:
                yield (kind, payload)

    async def _stream_events(
        self,
        question: str,
        access: AccessContext,
        focus_document_id: UUID | None = None,
    ) -> AsyncIterator[tuple[str, object]]:
        """All stream events including raw ``token`` and ``status`` ones; ``ask_stream`` filters."""
        if self.catalog is not None and is_catalog_question(question):
            empty = RagTrace(bundle=ContextBundle())
            yield ("meta", empty)
            yield ("final", (await self.catalog.list_documents(access), empty))
            return

        yield ("status", "retrieving")
        plan = await self._summary_plan(question, access, focus_document_id)
        if plan is not None:
            if plan.bundle is None:
                empty = RagTrace(bundle=ContextBundle())
                yield ("meta", empty)
                yield ("final", (self._message_result(plan.message or ""), empty))
                return
            summary_bundle = self._screen_bundle(plan.bundle)
            summary_trace = RagTrace(bundle=summary_bundle)
            yield ("meta", summary_trace)
            if not summary_bundle.items:
                yield ("final", (self._empty_context_refusal(summary_bundle), summary_trace))
                return
            yield ("status", "generating")
            summary_result: AnswerResult | None = None
            with span("generate"):
                async for kind, payload in self.summary_generator.generate_stream(
                    question, summary_bundle
                ):
                    if kind == "token":
                        yield ("token", payload)
                    elif kind == "result":
                        assert isinstance(payload, AnswerResult)
                        summary_result = payload
            if summary_result is None:
                return
            yield ("status", "checking")
            guarded = await self._guard_answer(
                summary_result, summary_bundle, self.summary_generator, question
            )
            yield ("final", (_with_note(guarded, plan.note), summary_trace))
            return

        multi = await self._multipart_plan(question, access)
        if multi is not None and self.multipart is not None:
            multi.bundle = self._screen_bundle(multi.bundle)
            multi_trace = RagTrace(bundle=multi.bundle)
            yield ("meta", multi_trace)
            if multi.model_question is None or not multi.bundle.items:
                yield ("final", (self.multipart.compose(multi, None), multi_trace))
                return
            yield ("status", "generating")
            streamed_multi: AnswerResult | None = None
            with span("generate"):
                async for kind, payload in self.multipart.generator.generate_stream(
                    multi.model_question, multi.bundle
                ):
                    if kind == "token":
                        yield ("token", payload)
                    elif kind == "result":
                        assert isinstance(payload, AnswerResult)
                        streamed_multi = payload
            if streamed_multi is None:
                return
            yield ("status", "checking")
            guarded = await self._guard_answer(
                streamed_multi, multi.bundle, self.multipart.generator, multi.model_question
            )
            yield ("final", (self.multipart.compose(multi, guarded), multi_trace))
            return

        lookup = await self._cache_lookup(question, access)
        if lookup.result is not None:
            hit_trace = self._cache_trace(lookup.result)
            yield ("meta", hit_trace)
            if not lookup.result.refusal:
                for piece in token_pieces(lookup.result.answer):
                    yield ("token", piece)
            yield ("final", (lookup.result, hit_trace))
            return

        trace, bundle, top_vec = await self._retrieve_context(question, access)
        yield ("meta", trace)

        refusal = self._precheck(bundle, top_vec)
        if refusal is not None:
            await self._cache_store(lookup, refusal)
            yield ("final", (refusal, trace))
            return

        yield ("status", "generating")
        result_payload: AnswerResult | None = None
        with span("generate"):
            async for kind, payload in self.generator.generate_stream(question, bundle):
                if kind == "token":
                    yield ("token", payload)
                elif kind == "result":
                    assert isinstance(payload, AnswerResult)
                    result_payload = payload
        if result_payload is None:
            return
        yield ("status", "checking")
        guarded = await self._guard_answer(result_payload, bundle, self.generator, question)
        await self._cache_store(lookup, guarded)
        yield ("final", (guarded, trace))
