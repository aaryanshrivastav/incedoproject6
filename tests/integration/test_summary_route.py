"""Summarize-one-document route: resolution, access control, budget sampling (D-086)."""

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.domain.answers import ResponseKind
from kb.domain.retrieval import AccessContext
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.rag.catalog import CatalogLister
from kb.rag.service import RagService
from kb.rag.summary import DocumentSummarizer
from kb.retrieval.context import ContextAssembler
from tests.integration.helpers import create_test_chunk, create_test_document, create_test_hub

pytestmark = pytest.mark.integration


class _ExplodingRetriever:
    async def retrieve(self, query: str, access: AccessContext) -> list[object]:
        raise AssertionError("retrieval must not run for a summary request")

    async def retrieve_with_signal(
        self, query: str, access: AccessContext
    ) -> tuple[list[object], float | None]:
        raise AssertionError("retrieval must not run for a summary request")


def _service(db_session: AsyncSession, llm: FakeLLM, budget: int = 1500) -> RagService:
    factory = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    generator = Generator(LLMClient(llm), prompt_name="summarize", prompt_version="1.0.0")
    return RagService(
        retriever=_ExplodingRetriever(),  # type: ignore[arg-type]
        assembler=ContextAssembler(),
        generator=generator,
        catalog=CatalogLister(factory),
        summarizer=DocumentSummarizer(factory, budget_tokens=budget),
        summary_generator=generator,
        refusal_min_vector_similarity=0.99,  # would refuse everything: the route must skip it
    )


async def _doc(
    db_session: AsyncSession,
    org: object,
    hub: object,
    title: str,
    sections: list[tuple[str, str]],
    acl: list[str] | None = None,
) -> object:
    doc = await create_test_document(
        db_session,
        org,  # type: ignore[arg-type]
        title=title,
        hub_id=hub.id,  # type: ignore[attr-defined]
        acl_tags=acl,
    )
    for i, (section, text) in enumerate(sections):
        await create_test_chunk(db_session, doc.id, text, ordinal=i, section=section)
    return doc


async def test_named_document_is_summarized_from_its_own_passages_with_citations(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    await _doc(db_session, org, hub, "Corporate Code of Conduct", [("Gifts", "Gifts max $50.")])
    await _doc(db_session, org, hub, "Disaster Recovery Runbook", [("RTO", "RTO is 4 hours.")])
    await db_session.commit()

    llm = FakeLLM(mode="cite_first")
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    result, trace = await _service(db_session, llm).ask_detailed(
        "Summarize the Code of Conduct", access
    )

    assert result.refusal is False
    assert result.kind == ResponseKind.answer
    assert len(result.citations) == 1
    assert result.citations[0].document_title == "Corporate Code of Conduct"
    assert [i.document_title for i in trace.bundle.items] == ["Corporate Code of Conduct"]
    assert "Disaster Recovery" not in llm.history[0]["prompt"]
    assert "Based on" not in result.answer  # the whole document fit: no coverage note


async def test_inaccessible_documents_are_never_matched_named_or_summarized(
    db_session: AsyncSession,
) -> None:
    org, other_org = uuid4(), uuid4()
    hub = await create_test_hub(db_session, org, "default")
    other_hub = await create_test_hub(db_session, org, "second")
    foreign_hub = await create_test_hub(db_session, other_org, "default")
    await _doc(db_session, org, hub, "Public Handbook", [("A", "Public text.")])
    await _doc(db_session, org, hub, "Exec Compensation", [("A", "SECRET_PAY_TEXT")], ["exec"])
    await _doc(db_session, org, other_hub, "Roadmap Other Hub", [("A", "SECRET_HUB_TEXT")])
    await _doc(db_session, other_org, foreign_hub, "Trade Secret", [("A", "SECRET_ORG_TEXT")])
    await db_session.commit()

    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset({"staff"}))
    for title in ("Exec Compensation", "Roadmap Other Hub", "Trade Secret"):
        llm = FakeLLM(mode="cite_first")
        result = await _service(db_session, llm).ask(f"Summarize {title}", access)
        assert len(llm.history) == 0  # no model call: nothing matched
        assert result.kind == ResponseKind.catalog
        assert "Public Handbook" in result.answer  # the clarification lists only visible titles
        for hidden in ("Exec Compensation", "Roadmap Other Hub", "Trade Secret", "SECRET_"):
            assert hidden not in result.answer


async def test_unnamed_request_uses_the_only_document_else_asks_which(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    first = await _doc(db_session, org, hub, "Only Doc", [("A", "Only doc text.")])
    await db_session.commit()
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())

    llm = FakeLLM(mode="cite_first")
    result = await _service(db_session, llm).ask("Summarize the document", access)
    assert result.kind == ResponseKind.answer and len(llm.history) == 1

    await _doc(db_session, org, hub, "Second Doc", [("A", "Second text.")])
    await db_session.commit()
    llm2 = FakeLLM(mode="cite_first")
    asked = await _service(db_session, llm2).ask("Summarize the document", access)
    assert len(llm2.history) == 0
    assert asked.kind == ResponseKind.catalog
    assert asked.answer.startswith("Which document should I summarize?")
    assert "- Only Doc" in asked.answer and "- Second Doc" in asked.answer

    # The conversation's last cited document settles it.
    llm3 = FakeLLM(mode="cite_first")
    focused = await _service(db_session, llm3).ask_detailed(
        "Summarize the document",
        access,
        focus_document_id=first.id,  # type: ignore[attr-defined]
    )
    assert [i.document_title for i in focused[1].bundle.items] == ["Only Doc"]


async def test_two_documents_matching_equally_get_a_clarification(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    await _doc(db_session, org, hub, "Benefits Guide", [("A", "One.")])
    await _doc(db_session, org, hub, "Benefits Guide", [("A", "Two.")])
    await db_session.commit()
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())

    llm = FakeLLM(mode="cite_first")
    result = await _service(db_session, llm).ask("Summarize the benefits guide", access)
    assert len(llm.history) == 0
    assert result.answer.startswith("I found more than one matching document.")


async def test_long_document_is_sampled_and_says_how_much_it_covers(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    sections = [(f"Section {i}", f"S{i} " + "word " * 250) for i in range(8)]
    await _doc(db_session, org, hub, "Long Paper", sections)
    await db_session.commit()
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())

    llm = FakeLLM(mode="cite_first")
    result, trace = await _service(db_session, llm, budget=700).ask_detailed(
        "Summarize the long paper", access
    )
    chosen = [i.section for i in trace.bundle.items]
    assert chosen[0] == "Section 0" and chosen[-1] == "Section 7"
    assert len(chosen) < 8
    assert trace.bundle.total_tokens <= 700
    assert f"Based on {len(chosen)} of 8 sections of this document." in result.answer
    assert len(result.citations) >= 1  # citations are still validated (I2)

    again = await _service(db_session, FakeLLM(mode="cite_first"), budget=700).ask_detailed(
        "Summarize the long paper", access
    )
    assert [i.chunk_id for i in again[1].bundle.items] == [i.chunk_id for i in trace.bundle.items]


async def test_summary_stream_ends_with_final_that_carries_the_coverage_note(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    await _doc(db_session, org, hub, "Long Paper", [(f"S{i}", "word " * 250) for i in range(6)])
    await db_session.commit()
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())

    events = [
        (k, p)
        async for k, p in _service(db_session, FakeLLM(mode="cite_first"), budget=500).ask_stream(
            "Summarize the long paper", access
        )
    ]
    assert events[0][0] == "meta" and events[-1][0] == "final"
    final_result = events[-1][1][0]  # type: ignore[index]
    assert "of 6 sections of this document." in final_result.answer
