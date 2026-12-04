"""Shared-org Google sign-in and admin allowlist (audit H9, minimal model)."""

from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.errors import ApiError, ErrorCode
from kb.api.google_auth import GoogleIdentity
from kb.config import Settings
from kb.db.repositories import HubRepository
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker

_SECRET = "test-secret-key-minimum-32-chars-long"


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _SECRET,
        "EMBEDDING_DIM": 768,
        "APP_ENV": "test",
        "GOOGLE_CLIENT_ID": "client.apps.googleusercontent.com",
        # A developer's .env must not change these (shared org, admin emails).
        "SHARED_ORG_ID": "",
        "ADMIN_EMAILS": "",
    }
    base.update(kw)
    return Settings(**base)


class _Verifier:
    def __init__(self, ids: dict[str, GoogleIdentity]) -> None:
        self._ids = ids

    async def verify(self, id_token: str) -> GoogleIdentity:
        if id_token not in self._ids:
            raise ApiError(code=ErrorCode.unauthorized, status_code=401, message="bad")
        return self._ids[id_token]


def test_shared_org_setting_validation_and_helpers() -> None:
    assert _settings().shared_org_uuid is None
    org = uuid4()
    s = _settings(SHARED_ORG_ID=str(org), ADMIN_EMAILS=" Boss@Example.com , ,x@y.z ")
    assert s.shared_org_uuid == org
    assert s.admin_email_set == frozenset({"boss@example.com", "x@y.z"})
    with pytest.raises(ValidationError):
        _settings(SHARED_ORG_ID="not-a-uuid")


@pytest.mark.integration
async def test_google_users_join_shared_org_with_reader_or_admin_role(
    db_session: AsyncSession,
) -> None:
    shared = uuid4()
    hubs = HubRepository(db_session)
    hr = await hubs.get_or_create(shared, "HR")
    eng = await hubs.get_or_create(shared, "Engineering")
    other_org_hub = await hubs.get_or_create(uuid4(), "Elsewhere")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    verifier = _Verifier(
        {
            "tok-alice-12345": GoogleIdentity(sub="alice", email="alice@example.com"),
            "tok-boss-123456": GoogleIdentity(sub="boss", email="Boss@Example.com"),
            "tok-noemail-123": GoogleIdentity(sub="anon", email=None),
        }
    )
    app = create_app(
        _settings(SHARED_ORG_ID=str(shared), ADMIN_EMAILS="boss@example.com"),
        session_factory=sf,
        redis_client=redis_client,
        google_verifier=verifier,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )

    async def _login(c: httpx.AsyncClient, tok: str) -> tuple[dict[str, str], dict[str, Any]]:
        r = await c.post("/v1/auth/google", json={"id_token": tok})
        assert r.status_code == 200
        h = {"Authorization": f"Bearer {r.json()['access_token']}"}
        return h, (await c.get("/v1/me", headers=h)).json()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            alice_h, alice = await _login(c, "tok-alice-12345")
            assert UUID(alice["org_id"]) == shared
            assert alice["roles"] == ["reader"]
            alice_hubs = {h["id"] for h in (await c.get("/v1/hubs", headers=alice_h)).json()}
            assert alice_hubs == {str(hr.id), str(eng.id)}
            assert str(other_org_hub.id) not in alice_hubs

            # a reader cannot upload into a shared hub just by signing in
            up = await c.post(
                f"/v1/hubs/{hr.id}/documents",
                files={"file": ("a.html", b"<html><body><p>x</p></body></html>", "text/html")},
                headers=alice_h,
            )
            assert up.status_code == 403

            # an allowlisted email (case-insensitive) is admin; a hub from another org is a 404
            boss_h, boss = await _login(c, "tok-boss-123456")
            assert boss["roles"] == ["admin"]
            other = await c.get(f"/v1/hubs/{other_org_hub.id}/documents", headers=boss_h)
            assert other.status_code == 404

            # no email on the identity never matches the allowlist
            _noemail_h, noemail = await _login(c, "tok-noemail-123")
            assert noemail["roles"] == ["reader"]
    finally:
        await redis_client.aclose()
