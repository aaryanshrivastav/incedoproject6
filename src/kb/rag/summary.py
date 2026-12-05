"""Summarize-one-document route: resolve the document, then pick passages within a budget.

Access control stays in SQL (I1): documents and chunks are read only through
``eligible_document_conditions`` / ``eligible_chunk_conditions``, so a document the caller
cannot see is never named, matched or summarized. Selection is deterministic (D-086).
"""

import logging
import re
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.db.models import ChunkModel, DocumentModel
from kb.domain.retrieval import AccessContext, ContextBundle, ContextItem
from kb.ingestion.tokens import ApproxTokenCounter, TokenCounter
from kb.retrieval.filters import eligible_chunk_conditions, eligible_document_conditions

logger = logging.getLogger(__name__)

MAX_CLARIFICATION_TITLES = 15
_STOPWORDS = frozenset(
    {"the", "a", "an", "of", "for", "to", "and", "in", "on", "our", "your", "this", "that"}
)
_MIN_TITLE_COVERAGE = 0.75


def _tokens(text: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return frozenset(w for w in words if w not in _STOPWORDS)


@dataclass(frozen=True)
class SummaryTarget:
    """The one document to summarize."""

    document_id: UUID
    title: str


@dataclass(frozen=True)
class SummaryPlan:
    """What the route decided: a document to summarize, or a message to show instead."""

    target: SummaryTarget | None = None
    message: str | None = None
    bundle: ContextBundle | None = None
    note: str | None = None
    titles: list[str] = field(default_factory=list)


def _select_chunks(
    rows: list[ContextItem], sections: dict[int, str], budget: int, counter: TokenCounter
) -> tuple[list[ContextItem], int, int]:
    """Choose chunks in reading order within ``budget``; return (items, sections_used, total).

    Whole document when it fits. Otherwise the lead chunk of the first and last section come
    first, then the lead chunk of every other section in order, then remaining chunks in
    reading order, until the budget is full. The first chunk is always kept.
    """
    section_keys: list[str] = []
    by_section: dict[str, list[int]] = {}
    for idx in range(len(rows)):
        key = sections[idx]
        if key not in by_section:
            by_section[key] = []
            section_keys.append(key)
        by_section[key].append(idx)

    costs = [counter.count_tokens(item.text) for item in rows]
    if sum(costs) <= budget:
        return rows, len(section_keys), len(section_keys)

    order: list[int] = []
    leads = [by_section[k][0] for k in section_keys]
    priority = [leads[0]] + ([leads[-1]] if len(leads) > 1 else [])
    order += priority
    order += [i for i in leads if i not in priority]
    order += [i for i in range(len(rows)) if i not in set(order)]

    chosen: set[int] = set()
    used = 0
    for idx in order:
        if used + costs[idx] <= budget or not chosen:
            chosen.add(idx)
            used += costs[idx]
    items = [rows[i] for i in sorted(chosen)]
    used_sections = len({sections[i] for i in chosen})
    return items, used_sections, len(section_keys)


class DocumentSummarizer:
    """Resolves which document to summarize and builds its context bundle."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        budget_tokens: int = 1500,
        counter: TokenCounter | None = None,
    ) -> None:
        """Store the session factory, the passage token budget and the token counter."""
        self.session_factory = session_factory
        self.budget_tokens = budget_tokens
        self.counter = counter or ApproxTokenCounter()

    async def plan(
        self,
        access: AccessContext,
        title_hint: str | None,
        focus_document_id: UUID | None = None,
    ) -> SummaryPlan:
        """Decide what to summarize.

        Args:
            access: Verified AccessContext (org_id, hub_id, user_tags).
            title_hint: Words from the question naming the document, or None.
            focus_document_id: The single document the conversation last cited, if any.

        Returns:
            A plan with a ``bundle`` to summarize, or a ``message`` (and the candidate
            ``titles``) when the document is unknown, ambiguous or has no text.
        """
        async with self.session_factory() as session:
            docs = await self._eligible_documents(session, access)
            if not docs:
                return SummaryPlan(message="There are no documents available to you in this hub.")

            target, ambiguous = self._resolve(docs, title_hint, focus_document_id)
            if target is None:
                shown = [t for _, t in (ambiguous or docs)][:MAX_CLARIFICATION_TITLES]
                return SummaryPlan(message=self._clarification(title_hint, shown), titles=shown)

            return await self._build(session, access, target)

    async def _eligible_documents(
        self, session: AsyncSession, access: AccessContext
    ) -> list[tuple[UUID, str]]:
        stmt = (
            select(DocumentModel.id, DocumentModel.title, DocumentModel.source_uri)
            .where(*eligible_document_conditions(access, status="active"))
            .order_by(DocumentModel.title, DocumentModel.id)
        )
        rows = (await session.execute(stmt)).all()
        return [(UUID(str(r.id)), str(r.title)) for r in rows]

    @staticmethod
    def _resolve(
        docs: list[tuple[UUID, str]],
        title_hint: str | None,
        focus_document_id: UUID | None,
    ) -> tuple[SummaryTarget | None, list[tuple[UUID, str]]]:
        """Pick the target, or return the ambiguous candidates (empty = none matched)."""
        if title_hint is None:
            by_id = dict(docs)
            if focus_document_id is not None and focus_document_id in by_id:
                return SummaryTarget(focus_document_id, by_id[focus_document_id]), []
            if len(docs) == 1:
                return SummaryTarget(docs[0][0], docs[0][1]), []
            return None, []

        hint = _tokens(title_hint)
        if not hint:
            return None, []
        scored: list[tuple[float, tuple[UUID, str]]] = []
        for doc in docs:
            title_tokens = _tokens(doc[1])
            coverage = len(hint & title_tokens) / len(hint)
            if coverage >= _MIN_TITLE_COVERAGE:
                # Prefer titles with fewer extra words: an exact title beats a longer one.
                scored.append((coverage - 0.001 * len(title_tokens - hint), doc))
        if not scored:
            return None, []
        scored.sort(key=lambda s: (-s[0], s[1][1], str(s[1][0])))
        best = scored[0]
        ties = [d for s, d in scored if abs(s - best[0]) < 1e-9]
        if len(ties) > 1:
            return None, ties
        return SummaryTarget(best[1][0], best[1][1]), []

    @staticmethod
    def _clarification(title_hint: str | None, titles: list[str]) -> str:
        lead = (
            "I found more than one matching document. Which one should I summarize?"
            if title_hint
            else "Which document should I summarize?"
        )
        return "\n".join([lead, "", *[f"- {' '.join(t.split())}" for t in titles]])

    async def _build(
        self, session: AsyncSession, access: AccessContext, target: SummaryTarget
    ) -> SummaryPlan:
        stmt = (
            select(ChunkModel, DocumentModel.source_uri)
            .join(DocumentModel, ChunkModel.document_id == DocumentModel.id)
            .where(*eligible_chunk_conditions(access), ChunkModel.document_id == target.document_id)
            .order_by(ChunkModel.ordinal, ChunkModel.id)
        )
        rows = (await session.execute(stmt)).all()
        if not rows:
            return SummaryPlan(
                target=target,
                message=f"{target.title} has no indexed text to summarize.",
            )
        items = [
            ContextItem(
                chunk_id=c.id,
                document_id=c.document_id,
                document_title=target.title,
                source_uri=str(source_uri),
                page=c.page,
                section=c.section,
                ordinal=c.ordinal,
                text=c.text,
                content_hash=c.content_hash,
                final_score=0.0,
            )
            for c, source_uri in rows
        ]
        sections = {i: (item.section or f"#{item.ordinal}") for i, item in enumerate(items)}
        chosen, used, total = _select_chunks(items, sections, self.budget_tokens, self.counter)

        note: str | None = None
        if len(chosen) < len(items):
            if used < total:
                note = f"Based on {used} of {total} sections of this document."
            else:
                note = "Based on the opening passages of each section of this document."
        bundle = ContextBundle(
            items=chosen,
            total_tokens=sum(self.counter.count_tokens(i.text) for i in chosen),
            dropped=[
                {"chunk_id": str(i.chunk_id), "reason": "summary_budget"}
                for i in items
                if i not in chosen
            ],
            top_score=None,
            reranked=False,
        )
        logger.info("Summary plan built: %d of %d chunks selected.", len(chosen), len(items))
        return SummaryPlan(target=target, bundle=bundle, note=note)
