"""Guest policy (audit M14): reader-only outside local/test, and expired guests are purged."""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.config import Settings
from kb.db.models import ChunkModel, DocumentModel, HubModel
from kb.db.repositories import GUEST_HUB_NAME, HubRepository, purge_guest_workspaces
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker

pytestmark = pytest.mark.integration

_SECRET = "a-very-strong-production-secret-32chars!"


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _SECRET,
        "EMBEDDING_DIM": 768,
        "GUEST_AUTH_ENABLED": True,
        "GOOGLE_CLIENT_ID": "",
    }
    base.update(kw)
    return Settings(**base)


async def _guest_me(db_session: AsyncSession, **kw: Any) -> dict[str, Any]:
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        _settings(**kw),
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            token = (await c.post("/v1/auth/guest")).json()["access_token"]
            hub_id = (await c.get("/v1/hubs", headers={"Authorization": f"Bearer {token}"})).json()[
                0
            ]["id"]
            me = (await c.get("/v1/me", headers={"Authorization": f"Bearer {token}"})).json()
            up = await c.post(
                f"/v1/hubs/{hub_id}/documents",
                files={"file": ("g.html", b"<html><body><p>hi</p></body></html>", "text/html")},
                headers={"Authorization": f"Bearer {token}"},
            )
            return {"roles": me["roles"], "upload_status": up.status_code}
    finally:
        await redis_client.aclose()


async def test_guest_is_reader_and_cannot_upload_in_production(db_session: AsyncSession) -> None:
    result = await _guest_me(db_session, APP_ENV="production")

    assert result["roles"] == ["reader"]
    assert result["upload_status"] == 403


async def test_guest_stays_editor_in_local_and_test(db_session: AsyncSession) -> None:
    for env in ("local", "test"):
        result = await _guest_me(db_session, APP_ENV=env)
        assert result["roles"] == ["editor"]
        assert result["upload_status"] == 201


async def _seed_workspace(session: AsyncSession, hub_name: str, age_hours: int) -> tuple[Any, Any]:
    org_id = uuid4()
    hub = await HubRepository(session).get_or_create(org_id, hub_name)
    doc = DocumentModel(
        org_id=org_id,
        source_uri=f"file:///{uuid4()}.txt",
        title="t",
        content_hash=uuid4().hex,
        version=1,
        status="active",
        scope="hub",
        acl_tags=[],
    )
    session.add(doc)
    await session.flush()
    await session.execute(
        update(HubModel)
        .where(HubModel.id == hub.id)
        .values(created_at=datetime.now(UTC) - timedelta(hours=age_hours))
    )
    return org_id, doc.id


async def test_purge_removes_only_expired_guest_workspaces(db_session: AsyncSession) -> None:
    old_guest, old_doc = await _seed_workspace(db_session, GUEST_HUB_NAME, age_hours=48)
    fresh_guest, fresh_doc = await _seed_workspace(db_session, GUEST_HUB_NAME, age_hours=1)
    old_personal, old_personal_doc = await _seed_workspace(db_session, "Personal", age_hours=48)
    await db_session.commit()
    cutoff = datetime.now(UTC) - timedelta(hours=24)

    assert await purge_guest_workspaces(db_session, cutoff, dry_run=True) == (1, 1)
    assert (await db_session.execute(select(func.count()).select_from(HubModel))).scalar_one() == 3

    assert await purge_guest_workspaces(db_session, cutoff) == (1, 1)
    await db_session.commit()

    remaining_orgs = set((await db_session.execute(select(HubModel.org_id))).scalars().all())
    assert remaining_orgs == {fresh_guest, old_personal}
    remaining_docs = set((await db_session.execute(select(DocumentModel.id))).scalars().all())
    assert remaining_docs == {fresh_doc, old_personal_doc}
    assert old_doc not in remaining_docs
    assert old_guest not in remaining_orgs
    assert (
        await db_session.execute(select(func.count()).select_from(ChunkModel))
    ).scalar_one() == 0
