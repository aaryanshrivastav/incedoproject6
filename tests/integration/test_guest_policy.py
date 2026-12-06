"""Guest policy (audit M14): reader-only outside local/test. Purging lives in test_guest_purge."""

from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.config import Settings
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker

pytestmark = pytest.mark.integration

_SECRET = "a-very-strong-production-secret-32chars!"


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _SECRET,
        "EMBEDDING_DIM": 768,
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "GUEST_AUTH_ENABLED": True,
        "GOOGLE_CLIENT_ID": "",
    }
    base.update(kw)
    # Never the developer's .env: it may turn guards off, which production refuses (F12).
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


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
