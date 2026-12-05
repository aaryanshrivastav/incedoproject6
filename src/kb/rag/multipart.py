"""Multi-part route: answer several questions in one prompt without letting one crowd out the rest.

Each part is routed on its own: a document-list part comes from the database (D-085), a summary
part is deferred, and every other part gets its own small retrieval, gated by vector similarity.
One model call then answers the parts that have evidence, and the server writes the final
answer in the user's original order (D-087). Access control is unchanged: retrieval and the
catalog both use the shared SQL filters (I1).
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from kb.domain.answers import AnswerResult, RefusalReason, ResponseKind
from kb.domain.retrieval import AccessContext, ContextBundle, ContextItem, ScoredChunk
from kb.generation.generator import Generator
from kb.ingestion.tokens import ApproxTokenCounter
from kb.rag.catalog import CatalogLister
from kb.rag.intent import PartSplit, is_catalog_question, is_enumeration, parse_summary_request
from kb.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

UNSUPPORTED_MESSAGE = "I couldn't find this in your documents."
DEFERRED_MESSAGE = "Please ask for a summary on its own: it needs the whole document."
ENUMERATION_CAVEAT = (
    "_This lists only what the most relevant passages mention, so it may not be complete._"
)
_MARKER = re.compile(r"(?m)^[ \t]*\**Q(\d{1,2})\**[ \t]*[:.)\-][ \t]*")
_HEADING_MAX_CHARS = 200

PartKind = Literal["catalog", "retrieve", "unsupported", "deferred"]


@dataclass
class PartOutcome:
    """How one question of a multi-part prompt was routed."""

    number: int
    text: str
    kind: PartKind
    chunks: list[ScoredChunk] = field(default_factory=list)
    catalog_text: str | None = None
    enumeration: bool = False


@dataclass
class MultiPartPlan:
    """The routed parts, the merged context and the numbered question list for the model."""

    parts: list[PartOutcome]
    overflow: int
    bundle: ContextBundle
    model_question: str | None


def _heading(number: int, text: str) -> str:
    one_line = " ".join(text.replace("*", "").split())[:_HEADING_MAX_CHARS]
    return f"**{number}. {one_line}**"


class MultiPartRoute:
    """Routes, retrieves for and composes the answer to a multi-part prompt."""

    def __init__(
        self,
        retriever: Retriever,
        catalog: CatalogLister,
        generator: Generator,
        *,
        max_parts: int = 4,
        chunks_per_part: int = 2,
        min_vector_similarity: float | None = None,
    ) -> None:
        """Store the stages and limits: parts kept, chunks per part, the per-part gate."""
        self.retriever = retriever
        self.catalog = catalog
        self.generator = generator
        self.max_parts = max_parts
        self.chunks_per_part = chunks_per_part
        self.min_vector_similarity = min_vector_similarity
        self._counter = ApproxTokenCounter()

    async def plan(self, split: PartSplit, access: AccessContext) -> MultiPartPlan:
        """Route every part and retrieve for those that need it, all retrievals in parallel."""
        outcomes: list[PartOutcome] = []
        retrieval_jobs: list[
            tuple[PartOutcome, asyncio.Task[tuple[list[ScoredChunk], float | None]]]
        ] = []
        for number, text in enumerate(split.parts, start=1):
            if is_catalog_question(text):
                listing = await self.catalog.list_documents(access)
                outcomes.append(PartOutcome(number, text, "catalog", catalog_text=listing.answer))
            elif parse_summary_request(text) is not None:
                outcomes.append(PartOutcome(number, text, "deferred"))
            else:
                part = PartOutcome(number, text, "retrieve", enumeration=is_enumeration(text))
                outcomes.append(part)
                retrieval_jobs.append(
                    (part, asyncio.ensure_future(self.retriever.retrieve_with_signal(text, access)))
                )

        for part, job in retrieval_jobs:
            chunks, top_similarity = await job
            weak = self.min_vector_similarity is not None and (
                top_similarity is None or top_similarity < self.min_vector_similarity
            )
            if not chunks or weak:
                part.kind = "unsupported"
            else:
                part.chunks = chunks[: self.chunks_per_part]

        bundle = self._merge(outcomes)
        asked = [p for p in outcomes if p.kind == "retrieve"]
        model_question = "\n".join(f"{p.number}. {p.text}" for p in asked) if asked else None
        logger.info(
            "Multi-part plan: %d parts (%d retrieved, %d catalog), %d context chunks.",
            len(outcomes),
            len(asked),
            sum(p.kind == "catalog" for p in outcomes),
            len(bundle.items),
        )
        return MultiPartPlan(outcomes, split.overflow, bundle, model_question)

    def _merge(self, outcomes: list[PartOutcome]) -> ContextBundle:
        seen_ids: set[object] = set()
        seen_hashes: set[str] = set()
        items: list[ContextItem] = []
        for part in outcomes:
            for c in part.chunks:
                if c.chunk_id in seen_ids or c.content_hash in seen_hashes:
                    continue
                seen_ids.add(c.chunk_id)
                seen_hashes.add(c.content_hash)
                items.append(
                    ContextItem(
                        chunk_id=c.chunk_id,
                        document_id=c.document_id,
                        document_title=c.document_title,
                        source_uri=c.source_uri,
                        page=c.page,
                        section=c.section,
                        ordinal=c.ordinal,
                        text=c.text,
                        content_hash=c.content_hash,
                        final_score=c.final_score,
                    )
                )
        return ContextBundle(
            items=items,
            total_tokens=sum(self._counter.count_tokens(i.text) for i in items),
            dropped=[],
            top_score=max((i.final_score for i in items), default=None),
            reranked=True,
        )

    def compose(self, plan: MultiPartPlan, result: AnswerResult | None) -> AnswerResult:
        """Write the final answer in the user's order from the model text and server blocks.

        Args:
            plan: The routed parts.
            result: The validated model result, or None when no part needed the model.

        Returns:
            The AnswerResult to return. Citations come only from the validated model result.
        """
        segments = self._segments(result.answer) if result and not result.refusal else {}
        model_parts = [p for p in plan.parts if p.kind == "retrieve"]
        markers_ok = bool(model_parts) and all(p.number in segments for p in model_parts)
        has_catalog = any(p.kind == "catalog" for p in plan.parts)

        if result is not None and result.refusal and not has_catalog:
            return result  # nothing could be answered: keep the model's own refusal card
        if result is None and not has_catalog:
            return self._all_unsupported(plan)

        blocks: list[str] = []
        for part in plan.parts:
            blocks.append(_heading(part.number, part.text))
            blocks.append(self._body(part, segments, markers_ok, result))
        if not markers_ok and result is not None and not result.refusal:
            # The model ignored the markers: give its text once, before the server blocks.
            blocks = [result.answer.strip(), "", *self._server_blocks(plan)]
        if plan.overflow:
            blocks.append(
                f"_I answered the first {len(plan.parts)} questions. {plan.overflow} more "
                "were not handled; please ask them separately._"
            )
        text = "\n\n".join(b for b in blocks if b != "").strip()

        if result is None or result.refusal:
            base = result or AnswerResult(
                answer="",
                prompt_version=self.generator.prompt_version,
                model="database",
            )
            return base.model_copy(
                update={
                    "answer": text,
                    "kind": ResponseKind.catalog,
                    "refusal": False,
                    "refusal_reason": None,
                    "citations": [],
                }
            )
        return result.model_copy(update={"answer": text})

    @staticmethod
    def _segments(answer: str) -> dict[int, str]:
        marks = list(_MARKER.finditer(answer))
        out: dict[int, str] = {}
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(answer)
            out.setdefault(int(m.group(1)), answer[m.end() : end].strip())
        return out

    def _body(
        self,
        part: PartOutcome,
        segments: dict[int, str],
        markers_ok: bool,
        result: AnswerResult | None,
    ) -> str:
        if part.kind == "catalog":
            return part.catalog_text or ""
        if part.kind == "deferred":
            return DEFERRED_MESSAGE
        if part.kind == "unsupported":
            return UNSUPPORTED_MESSAGE
        if result is None or result.refusal:
            return UNSUPPORTED_MESSAGE  # the model found nothing for any asked part
        if not markers_ok:
            return ""  # unused: the fallback layout shows the model's text as it is
        text = segments[part.number]
        return f"{text}\n\n{ENUMERATION_CAVEAT}" if part.enumeration else text

    def _server_blocks(self, plan: MultiPartPlan) -> list[str]:
        blocks: list[str] = []
        for part in plan.parts:
            if part.kind == "retrieve":
                continue
            body = {
                "catalog": part.catalog_text or "",
                "deferred": DEFERRED_MESSAGE,
                "unsupported": UNSUPPORTED_MESSAGE,
            }[part.kind]
            blocks += [_heading(part.number, part.text), body]
        return blocks

    def _all_unsupported(self, plan: MultiPartPlan) -> AnswerResult:
        lines = [_heading(p.number, p.text) + "\n\n" + self._body_plain(p) for p in plan.parts]
        return self.generator.build_refusal(
            RefusalReason.low_relevance,
            "\n\n".join(lines),
            model=self.generator.client.model_name,
            context_chunk_ids=[],
        )

    @staticmethod
    def _body_plain(part: PartOutcome) -> str:
        return DEFERRED_MESSAGE if part.kind == "deferred" else UNSUPPORTED_MESSAGE
