"""Catalog answers list only documents the caller may see, with no retrieval or model call."""

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.domain.answers import ResponseKind
from kb.domain.retrieval import AccessContext
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.rag.catalog import EMPTY_CATALOG_MESSAGE, CatalogLister
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from tests.integration.helpers import create_test_document, create_test_hub

pytestmark = pytest.mark.integration


class _ExplodingRetriever:
    """Fails the test if retrieval runs: a catalog answer must not retrieve."""

    async def retrieve(self, query: str, access: AccessContext) -> list[object]:
        raise AssertionError("retrieval must not run for a catalog question")

    async def retrieve_with_signal(
        self, query: str, access: AccessContext
    ) -> tuple[list[object], float | None]:
        raise AssertionError("retrieval must not run for a catalog question")


def _service(db_session: AsyncSession, llm: FakeLLM) -> RagService:
    factory = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    return RagService(
        retriever=_ExplodingRetriever(),  # type: ignore[arg-type]
        assembler=ContextAssembler(),
        generator=Generator(LLMClient(llm)),
        catalog=CatalogLister(factory),
    )


async def test_catalog_question_lists_accessible_documents_without_retrieval_or_model(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    for title in ("Zeta Policy", "alpha handbook", "Beta Guide"):
        await create_test_document(db_session, org, title=title, hub_id=hub.id)
    await db_session.commit()

    llm = FakeLLM()
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    result = await _service(db_session, llm).ask("What documents do you have?", access)

    assert result.kind == ResponseKind.catalog
    assert result.refusal is False
    assert result.citations == []
    assert len(llm.history) == 0
    lines = [ln for ln in result.answer.splitlines() if ln.startswith("- ")]
    assert lines == ["- alpha handbook", "- Beta Guide", "- Zeta Policy"]
    assert "3 documents" in result.answer


async def test_catalog_never_lists_documents_the_caller_cannot_access(
    db_session: AsyncSession,
) -> None:
    org, other_org = uuid4(), uuid4()
    hub = await create_test_hub(db_session, org, "default")
    other_hub = await create_test_hub(db_session, org, "second")
    foreign_hub = await create_test_hub(db_session, other_org, "default")
    await create_test_document(db_session, org, title="Visible Doc", hub_id=hub.id)
    await create_test_document(
        db_session, org, title="Exec Only Doc", hub_id=hub.id, acl_tags=["exec"]
    )
    await create_test_document(db_session, org, title="Other Hub Doc", hub_id=other_hub.id)
    await create_test_document(db_session, other_org, title="Other Org Doc", hub_id=foreign_hub.id)
    await create_test_document(
        db_session, org, title="Superseded Doc", hub_id=hub.id, status="superseded"
    )
    await db_session.commit()

    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset({"staff"}))
    result = await _service(db_session, FakeLLM()).ask("list the documents", access)

    assert "Visible Doc" in result.answer
    for hidden in ("Exec Only Doc", "Other Hub Doc", "Other Org Doc", "Superseded Doc"):
        assert hidden not in result.answer
    assert "1 document " in result.answer  # the count must not include hidden documents

    exec_access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset({"exec"}))
    exec_result = await _service(db_session, FakeLLM()).ask("list the documents", exec_access)
    assert "Exec Only Doc" in exec_result.answer


async def test_catalog_caps_the_list_and_says_how_many_more(db_session: AsyncSession) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    for i in range(55):
        await create_test_document(db_session, org, title=f"Doc {i:02d}", hub_id=hub.id)
    await db_session.commit()

    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    result = await _service(db_session, FakeLLM()).ask("what documents do you have", access)

    assert len([ln for ln in result.answer.splitlines() if ln.startswith("- ")]) == 50
    assert "55 documents" in result.answer
    assert "...and 5 more." in result.answer


async def test_empty_hub_gets_a_catalog_answer_not_a_refusal(db_session: AsyncSession) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    await db_session.commit()

    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    result = await _service(db_session, FakeLLM()).ask("list the documents", access)

    assert result.answer == EMPTY_CATALOG_MESSAGE
    assert result.refusal is False
    assert result.kind == ResponseKind.catalog


async def test_catalog_stream_emits_meta_then_final_without_tokens(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "default")
    await create_test_document(db_session, org, title="Only Doc", hub_id=hub.id)
    await db_session.commit()

    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    events = [
        kind
        async for kind, _ in _service(db_session, FakeLLM()).ask_stream(
            "list the documents", access
        )
    ]
    assert events == ["meta", "final"]
