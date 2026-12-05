"""Summary-request parsing: only a whole-sentence request to summarize ONE document matches."""

from uuid import uuid4

import pytest

from kb.domain.answers import AnswerResult
from kb.domain.retrieval import ContextItem
from kb.ingestion.tokens import ApproxTokenCounter
from kb.rag.intent import SummaryRequest, parse_summary_request
from kb.rag.service import _with_note
from kb.rag.summary import _select_chunks


@pytest.mark.parametrize(
    ("question", "hint"),
    [
        ("Summarize the document", None),
        ("summarise this paper please", None),
        ("Can you summarize it?", None),
        ("Give me a summary of the document", None),
        ("tl;dr", None),
        ("Summarize the AI governance framework document", "ai governance framework"),
        ("Give me an overview of the Corporate Code of Conduct", "corporate code of conduct"),
        ("summary of Disaster Recovery Runbook", "disaster recovery runbook"),
        ('Summarize the document titled "Global Remote Work Policy"', "global remote work policy"),
    ],
)
def test_single_document_summary_requests_are_parsed(question: str, hint: str | None) -> None:
    assert parse_summary_request(question) == SummaryRequest(hint)


@pytest.mark.parametrize(
    "question",
    [
        "Summarize the code of conduct and the data retention policy",
        "Summarize all the documents",
        "Give me an overview of the whole knowledge base",
        "What does the code of conduct say about gifts?",
        "Which documents mention encryption?",
        "Summarize the document. Then list the documents.",
        "What tables are there in this paper? Summarize the paper.",
        "List the documents",
        "",
    ],
)
def test_other_questions_are_not_summary_requests(question: str) -> None:
    assert parse_summary_request(question) is None


def _items(spec: list[tuple[str, int]]) -> list[ContextItem]:
    """Items as (section, character count); text length drives the approximate token cost."""
    return [
        ContextItem(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title="Doc",
            source_uri="u",
            ordinal=i,
            text="x" * chars,
            content_hash=f"h{i}",
            section=section,
            final_score=0.0,
        )
        for i, (section, chars) in enumerate(spec)
    ]


def test_a_document_that_fits_the_budget_is_sent_whole() -> None:
    items = _items([("A", 400), ("B", 400)])
    sections = {i: it.section or "" for i, it in enumerate(items)}
    chosen, used, total = _select_chunks(items, sections, 1000, ApproxTokenCounter())
    assert chosen == items
    assert (used, total) == (2, 2)


def test_a_long_document_keeps_first_and_last_sections_and_reading_order() -> None:
    # Six sections of ~250 tokens each against a 600-token budget: only two fit by lead chunks.
    items = _items([(f"S{i}", 1000) for i in range(6)])
    sections = {i: it.section or "" for i, it in enumerate(items)}
    chosen, used, total = _select_chunks(items, sections, 600, ApproxTokenCounter())
    assert [c.section for c in chosen] == ["S0", "S5"]  # first and last section first
    assert [c.ordinal for c in chosen] == sorted(c.ordinal for c in chosen)
    assert (used, total) == (2, 6)


def test_selection_is_deterministic_and_never_returns_nothing() -> None:
    items = _items([("A", 8000), ("B", 8000)])  # every chunk is bigger than the budget
    sections = {i: it.section or "" for i, it in enumerate(items)}
    first = _select_chunks(items, sections, 500, ApproxTokenCounter())
    second = _select_chunks(items, sections, 500, ApproxTokenCounter())
    assert first == second
    assert len(first[0]) == 1  # the opening chunk is always kept


def test_coverage_note_is_added_to_a_summary_but_not_to_a_refusal() -> None:
    base = {"prompt_version": "summarize", "model": "m"}
    summary = AnswerResult(answer="Summary text.", **base)
    refusal = AnswerResult(answer="No.", refusal=True, **base)
    assert _with_note(summary, "Based on 2 of 6 sections of this document.").answer.endswith(
        "_Based on 2 of 6 sections of this document._"
    )
    assert _with_note(refusal, "Based on 2 of 6 sections of this document.") == refusal
    assert _with_note(summary, None) == summary


class _Msg:
    def __init__(self, role: str, citations: object) -> None:
        self.role = role
        self.citations = citations


def test_focus_document_is_the_single_document_the_last_cited_answer_used() -> None:
    from kb.api.routers.query import _focus_document_id

    a, b = uuid4(), uuid4()
    cite = lambda d: {"document_id": str(d), "chunk_id": str(uuid4())}  # noqa: E731
    assert _focus_document_id([_Msg("assistant", [cite(a), cite(a)])]) == a
    # The newest cited answer wins over an older one.
    assert _focus_document_id([_Msg("assistant", [cite(a)]), _Msg("assistant", [cite(b)])]) == b
    # Two documents cited, no citations, or malformed data: no focus, never a guess.
    assert _focus_document_id([_Msg("assistant", [cite(a), cite(b)])]) is None
    assert _focus_document_id([_Msg("user", None), _Msg("assistant", [])]) is None
    assert _focus_document_id([_Msg("assistant", [{"snippet": "x"}])]) is None
