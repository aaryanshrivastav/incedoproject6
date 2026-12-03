"""Soft delete (audit M2): a deleted document must never be retrievable, and the endpoint
must obey the same access rules as everything else (I1)."""

from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import ChunkModel, DocumentModel
from kb.domain.retrieval import AccessContext
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.retrieval.hybrid import HybridRetriever
from tests.integration.helpers import create_test_chunk, create_test_document, create_test_hub

pytestmark = pytest.mark.integration

_SECRET = "test-secret-key-minimum-32-chars-long"


def _settings() -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET=_SECRET,
        EMBEDDING_DIM=768,
        APP_ENV="test",
    )


def _tok(settings: Settings, org: UUID, hubs: list[UUID], roles: list[str], tags: list[str]) -> Any:
    return {
        "Authorization": "Bearer "
        + issue_hs256_token(
            settings=settings, user_id="u", org_id=org, hubs=hubs, roles=roles, tags=tags
        )
    }


async def _client(db_session: AsyncSession, settings: Settings) -> tuple[Any, Any, Any]:
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    return client, redis_client, sf


async def _doc_with_chunk(
    db_session: AsyncSession,
    org: UUID,
    hub_id: UUID,
    text: str,
    *,
    scope: str = "hub",
    tags: list[str] | None = None,
) -> DocumentModel:
    doc = await create_test_document(
        db_session, org, title=text, hub_id=hub_id, scope=scope, acl_tags=tags
    )
    await create_test_chunk(db_session, doc.id, text)
    return doc


async def test_deleted_document_vanishes_from_listing_and_retrieval_but_rows_remain(
    db_session: AsyncSession,
) -> None:
    settings = _settings()
    org = uuid4()
    hub = await create_test_hub(db_session, org, "h")
    keep = await _doc_with_chunk(db_session, org, hub.id, "keep this walrus handbook")
    gone = await _doc_with_chunk(db_session, org, hub.id, "delete this walrus handbook")
    await db_session.commit()
    editor = _tok(settings, org, [hub.id], ["editor"], [])
    client, redis_client, sf = await _client(db_session, settings)
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset())
    retriever = HybridRetriever(sf, FakeEmbedder(dimension=768))

    try:
        async with client:
            before = {c.document_id for c in await retriever.retrieve("walrus handbook", access)}
            assert before == {keep.id, gone.id}

            r = await client.delete(f"/v1/hubs/{hub.id}/documents/{gone.id}", headers=editor)
            assert r.status_code == 204 and r.content == b""

            after = {c.document_id for c in await retriever.retrieve("walrus handbook", access)}
            assert after == {keep.id}

            listed = (await client.get(f"/v1/hubs/{hub.id}/documents", headers=editor)).json()
            assert [d["id"] for d in listed["items"]] == [str(keep.id)]

            # deleting twice (or anything already gone) is the uniform 404
            again = await client.delete(f"/v1/hubs/{hub.id}/documents/{gone.id}", headers=editor)
            assert again.status_code == 404
    finally:
        await redis_client.aclose()

    # soft delete: row stays (superseded), its chunks are inactive
    async with sf() as s:
        row = (
            await s.execute(select(DocumentModel).where(DocumentModel.id == gone.id))
        ).scalar_one()
        assert row.status == "superseded"
        chunks = (
            (await s.execute(select(ChunkModel).where(ChunkModel.document_id == gone.id)))
            .scalars()
            .all()
        )
        assert chunks and all(not c.is_active for c in chunks)


async def test_delete_respects_hub_org_acl_and_scope_rules(db_session: AsyncSession) -> None:
    settings = _settings()
    org = uuid4()
    hub = await create_test_hub(db_session, org, "h")
    other_hub = await create_test_hub(db_session, org, "other")
    plain = await _doc_with_chunk(db_session, org, hub.id, "plain")
    secret = await _doc_with_chunk(db_session, org, hub.id, "secret", tags=["hr"])
    glob = await _doc_with_chunk(db_session, org, hub.id, "global", scope="global")
    elsewhere = await _doc_with_chunk(db_session, org, other_hub.id, "elsewhere")
    await db_session.commit()
    client, redis_client, _sf = await _client(db_session, settings)
    editor = _tok(settings, org, [hub.id], ["editor"], [])
    hr_editor = _tok(settings, org, [hub.id], ["editor"], ["hr"])
    admin = _tok(settings, org, [], ["admin"], [])
    stranger = _tok(settings, uuid4(), [hub.id], ["admin"], [])

    async def _delete(h: Any, hub_id: UUID, doc_id: UUID) -> int:
        return (await client.delete(f"/v1/hubs/{hub_id}/documents/{doc_id}", headers=h)).status_code

    try:
        async with client:
            # another org, even as admin with the hub id, learns nothing
            assert await _delete(stranger, hub.id, plain.id) == 404
            # document that lives in a different hub than the URL's hub
            assert await _delete(editor, hub.id, elsewhere.id) == 404
            # ACL-tagged document the caller has no tag for
            assert await _delete(editor, hub.id, secret.id) == 404
            assert await _delete(hr_editor, hub.id, secret.id) == 204
            # global scope needs admin
            assert await _delete(editor, hub.id, glob.id) == 403
            assert await _delete(admin, hub.id, glob.id) == 204
            # random ids
            assert await _delete(editor, hub.id, uuid4()) == 404
            assert await _delete(editor, hub.id, plain.id) == 204
    finally:
        await redis_client.aclose()


async def test_reupload_after_delete_creates_a_new_version_that_is_retrievable(
    db_session: AsyncSession,
) -> None:
    settings = _settings()
    org = uuid4()
    hub = await create_test_hub(db_session, org, "h")
    await db_session.commit()
    client, redis_client, sf = await _client(db_session, settings)
    editor = _tok(settings, org, [hub.id], ["editor"], [])
    html = b"<html><body><h1>T</h1><p>unique quokka content</p></body></html>"

    try:
        async with client:
            first = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("q.html", html, "text/html")},
                headers=editor,
            )
            assert first.status_code == 201
            doc_id = first.json()["document_id"]
            assert (
                await client.delete(f"/v1/hubs/{hub.id}/documents/{doc_id}", headers=editor)
            ).status_code == 204

            second = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("q.html", html, "text/html")},
                headers=editor,
            )
            assert second.status_code == 201
            assert second.json()["document_id"] != doc_id
            assert second.json()["version"] == 2
            listed = (await client.get(f"/v1/hubs/{hub.id}/documents", headers=editor)).json()
            assert [d["id"] for d in listed["items"]] == [second.json()["document_id"]]
    finally:
        await redis_client.aclose()
    assert sf is not None
