"""Guest policy (audit M14): reader-only outside local/test. Purging lives in test_guest_purge."""

from pathlib import Path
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


async def test_the_demo_switch_lets_a_guest_upload_in_production(db_session: AsyncSession) -> None:
    result = await _guest_me(db_session, APP_ENV="production", GUEST_CAN_UPLOAD=True)

    assert result["roles"] == ["editor"]
    assert result["upload_status"] == 201


# -- sample documents for a demo (D-176) ------------------------------------------------------


def _sample_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "leave_policy.html").write_text(
        "<html><body><h1>Leave policy</h1><p>Staff get 25 days of paid leave.</p></body></html>",
        encoding="utf-8",
    )
    (folder / "travel.html").write_text(
        "<html><body><h1>Travel</h1><p>Book economy class for flights under 6 hours.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    (folder / "empty.txt").write_text("", encoding="utf-8")  # fails to parse: must be skipped
    (folder / "notes.exe").write_bytes(b"MZ")  # not an allowed extension: never read
    return folder


async def _guest_documents(c: httpx.AsyncClient) -> list[dict[str, Any]]:
    token = (await c.post("/v1/auth/guest")).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    hub_id = (await c.get("/v1/hubs", headers=headers)).json()[0]["id"]
    body = (await c.get(f"/v1/hubs/{hub_id}/documents", headers=headers)).json()
    items: list[dict[str, Any]] = body["items"] if isinstance(body, dict) else body
    return items


async def test_each_guest_gets_its_own_copy_of_the_sample_documents(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        _settings(APP_ENV="production", GUEST_SAMPLE_DIR=str(_sample_dir(tmp_path))),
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
            first = await _guest_documents(c)
            second = await _guest_documents(c)
    finally:
        await redis_client.aclose()

    names = sorted(d["source_name"] for d in first)
    assert names == ["leave_policy.html", "travel.html"]  # the bad files were skipped
    assert sorted(d["source_name"] for d in second) == names
    # Two guests, two private copies: no document id is shared.
    assert not {d["id"] for d in first} & {d["id"] for d in second}
