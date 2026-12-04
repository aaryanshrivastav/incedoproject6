"""Integration tests for Google OAuth (GIS), Guest sessions, and per-user isolation."""

from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.errors import ApiError, ErrorCode
from kb.api.google_auth import GoogleIdentity
from kb.config import Settings
from kb.domain.protocols import LLMResponse, TokenUsage
from kb.llm.fakes import FakeEmbedder

_TEST_SECRET = "test-secret-key-minimum-32-chars-long"


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _TEST_SECRET,
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "GOOGLE_CLIENT_ID": "test-google-client-id.apps.googleusercontent.com",
        "GUEST_AUTH_ENABLED": True,
        # A developer's .env must not change these (shared org, admin emails).
        "SHARED_ORG_ID": "",
        "ADMIN_EMAILS": "",
    }
    base.update(overrides)
    return Settings(**base)


class _FakeGoogleVerifier:
    def __init__(self, identities: dict[str, GoogleIdentity]) -> None:
        self._identities = identities

    async def verify(self, id_token: str) -> GoogleIdentity:
        ident = self._identities.get(id_token)
        if ident is None:
            raise ApiError(
                code=ErrorCode.unauthorized,
                status_code=401,
                message="Invalid Google credential.",
            )
        return ident


class _SimpleFakeLLM:
    def __init__(self) -> None:
        self.model_name = "fake-auth-llm"

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                '{"answer": "No", "citations": [], "refusal": true, "refusal_reason": "no_context"}'
            ),
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        yield ""


@pytest.mark.integration
@pytest.mark.asyncio
async def test_google_signin_provisions_isolated_personal_workspaces(
    db_session: AsyncSession,
) -> None:
    """Two Google users get distinct orgs/hubs and cannot see each other's uploads."""
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()

    settings = _make_settings()
    verifier = _FakeGoogleVerifier(
        {
            "tok-alice-12345": GoogleIdentity(
                sub="alice-sub", email="alice@example.com", name="Alice Liddell"
            ),
            "tok-bob-12345": GoogleIdentity(sub="bob-sub", email="bob@example.com"),
        }
    )
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        google_verifier=verifier,
        embedder=FakeEmbedder(dimension=768),
        llm=_SimpleFakeLLM(),
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Invalid token -> 401
            r_bad = await client.post("/v1/auth/google", json={"id_token": "invalid-token-123"})
            assert r_bad.status_code == 401

            # Alice signs in twice -> same Personal hub idempotently
            r_a1 = await client.post("/v1/auth/google", json={"id_token": "tok-alice-12345"})
            assert r_a1.status_code == 200
            tok_alice = r_a1.json()["access_token"]

            r_a2 = await client.post("/v1/auth/google", json={"id_token": "tok-alice-12345"})
            assert r_a2.status_code == 200

            me_a = (
                await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_alice}"})
            ).json()
            assert me_a["roles"] == ["editor"]
            # The UI greets by first name; the user id (a UUID-like string) is not for display.
            assert me_a["display_name"] == "Alice"
            hub_a = (
                await client.get("/v1/hubs", headers={"Authorization": f"Bearer {tok_alice}"})
            ).json()[0]["id"]

            # Bob signs in -> distinct org and hub
            r_b = await client.post("/v1/auth/google", json={"id_token": "tok-bob-12345"})
            assert r_b.status_code == 200
            tok_bob = r_b.json()["access_token"]
            me_b = (
                await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_bob}"})
            ).json()
            assert me_b["org_id"] != me_a["org_id"]
            hub_b = (
                await client.get("/v1/hubs", headers={"Authorization": f"Bearer {tok_bob}"})
            ).json()[0]["id"]
            assert hub_b != hub_a

            # Alice uploads secret doc; Bob cannot list or query it
            up = await client.post(
                f"/v1/hubs/{hub_a}/documents",
                files={
                    "file": (
                        "alice_notes.html",
                        b"<html><body><p>ALICE_PRIVATE_SECRET_99</p></body></html>",
                        "text/html",
                    )
                },
                headers={"Authorization": f"Bearer {tok_alice}"},
            )
            assert up.status_code == 201

            bob_docs = (
                await client.get(
                    f"/v1/hubs/{hub_b}/documents",
                    headers={"Authorization": f"Bearer {tok_bob}"},
                )
            ).json()["items"]
            assert bob_docs == []

            bob_cross = await client.get(
                f"/v1/hubs/{hub_a}/documents",
                headers={"Authorization": f"Bearer {tok_bob}"},
            )
            assert bob_cross.status_code == 404

            bob_query = await client.post(
                f"/v1/hubs/{hub_b}/query",
                json={"question": "ALICE_PRIVATE_SECRET_99"},
                headers={"Authorization": f"Bearer {tok_bob}"},
            )
            assert bob_query.status_code == 200
            assert bob_query.json()["refusal"] is True
            assert "ALICE_PRIVATE_SECRET_99" not in bob_query.text
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_guest_sessions_are_isolated_and_respect_disable_flag(
    db_session: AsyncSession,
) -> None:
    """Two guest sessions get separate orgs/hubs; disabling guest auth returns 403."""
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()

    settings = _make_settings(GOOGLE_CLIENT_ID="", GUEST_AUTH_ENABLED=True)
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=_SimpleFakeLLM(),
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Unconfigured Google -> 503
            r_g = await client.post("/v1/auth/google", json={"id_token": f"tok-{uuid4()}"})
            assert r_g.status_code == 503

            # Two guest sessions -> completely separate orgs and hubs
            g1 = (await client.post("/v1/auth/guest")).json()["access_token"]
            g2 = (await client.post("/v1/auth/guest")).json()["access_token"]

            me1 = (await client.get("/v1/me", headers={"Authorization": f"Bearer {g1}"})).json()
            me2 = (await client.get("/v1/me", headers={"Authorization": f"Bearer {g2}"})).json()
            assert me1["org_id"] != me2["org_id"]
            assert me1["roles"] == ["editor"]

            hub1 = (await client.get("/v1/hubs", headers={"Authorization": f"Bearer {g1}"})).json()[
                0
            ]["id"]
            hub2 = (await client.get("/v1/hubs", headers={"Authorization": f"Bearer {g2}"})).json()[
                0
            ]["id"]

            up = await client.post(
                f"/v1/hubs/{hub1}/documents",
                files={
                    "file": (
                        "guest1.html",
                        b"<html><body><p>GUEST1_ONLY_DATA</p></body></html>",
                        "text/html",
                    )
                },
                headers={"Authorization": f"Bearer {g1}"},
            )
            assert up.status_code == 201

            assert (
                await client.get(
                    f"/v1/hubs/{hub2}/documents",
                    headers={"Authorization": f"Bearer {g2}"},
                )
            ).json()["items"] == []

            # Disable guest auth -> 403
            app.state.settings = _make_settings(GUEST_AUTH_ENABLED=False)
            r_disabled = await client.post("/v1/auth/guest")
            assert r_disabled.status_code == 403
    finally:
        await redis_client.aclose()
