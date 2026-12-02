"""Integration tests for the end-to-end retriever and context assembly."""

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.domain.retrieval import (
    AccessContext,
    ContextConfig,
    RerankConfig,
    ScoredChunk,
)
from kb.llm.fakes import FakeEmbedder, FakeReranker
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from tests.integration.helpers import (
    create_test_chunk,
    create_test_document,
    create_test_hub,
    make_deterministic_embedding,
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_chunks_parent_pointer_never_pulls_in_another_chunk(
    db_session: AsyncSession,
) -> None:
    """parent_chunk_id stays in the schema (I8) but is inert: no retrieval path follows it.

    A child pointing at a restricted parent in another document must come back as itself,
    and the parent's text must not appear anywhere in the context.
    """
    org_id = uuid4()
    hub = await create_test_hub(db_session, org_id, "inert-parent-hub")
    doc_public = await create_test_document(
        db_session, org_id, title="Public Summary", acl_tags=[], hub_id=hub.id
    )
    doc_secret = await create_test_document(
        db_session, org_id, title="Secret Parent", acl_tags=["secret"], hub_id=hub.id
    )
    parent = await create_test_chunk(
        db_session, doc_secret.id, text="Highly confidential parent details.", ordinal=0
    )
    child = await create_test_chunk(
        db_session,
        doc_public.id,
        text="Public snippet referencing secret",
        ordinal=0,
        parent_chunk_id=parent.id,
    )
    await db_session.commit()

    child_scored = ScoredChunk(
        chunk_id=child.id,
        document_id=doc_public.id,
        document_title="Public Summary",
        source_uri=doc_public.source_uri,
        text=child.text,
        ordinal=child.ordinal,
        content_hash=child.content_hash,
        parent_chunk_id=parent.id,
        fused_score=0.8,
        rerank_score=0.8,
        final_score=0.8,
    )
    bundle = await ContextAssembler(config=ContextConfig(budget_tokens=2000)).assemble(
        [child_scored]
    )

    assert [item.chunk_id for item in bundle.items] == [child.id]
    assert "confidential" not in " ".join(item.text for item in bundle.items)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_end_to_end_retriever_respects_access_filter(
    db_session: AsyncSession,
) -> None:
    """Verify Retriever enforces access filter and ranks candidates correctly."""
    org_id = uuid4()
    hub_a = await create_test_hub(db_session, org_id, "prod-hub-a")
    hub_b = await create_test_hub(db_session, org_id, "prod-hub-b")

    vec = make_deterministic_embedding("database connection pooling")

    # Document in Hub A (authorized)
    doc_a = await create_test_document(
        db_session, org_id, title="Hub A Pooling Guide", scope="hub", hub_id=hub_a.id
    )
    await create_test_chunk(
        db_session,
        doc_a.id,
        text="Database connection pooling optimization guidelines",
        embedding=vec,
    )

    # Document in Hub B (unauthorized for Hub A query)
    doc_b = await create_test_document(
        db_session, org_id, title="Hub B Pooling Guide", scope="hub", hub_id=hub_b.id
    )
    await create_test_chunk(
        db_session,
        doc_b.id,
        text="Database connection pooling secret configuration for Hub B",
        embedding=vec,
    )
    await db_session.commit()

    fake_embedder = FakeEmbedder(dimension=768)
    fake_embedder.embed_map = {"connection pooling": vec}

    session_factory = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    hybrid_retriever = HybridRetriever(session_factory, fake_embedder)
    rerank_stage = RerankStage(FakeReranker(), RerankConfig(enabled=True, top_n=5))

    retriever = Retriever(hybrid_retriever, rerank_stage)

    # Query with Hub A access
    ctx = AccessContext(org_id=org_id, hub_id=hub_a.id, user_tags=frozenset())
    results = await retriever.retrieve("connection pooling", ctx)

    assert len(results) == 1
    assert results[0].document_title == "Hub A Pooling Guide"
    assert results[0].rerank_score is not None
    assert results[0].final_score > 0.0
