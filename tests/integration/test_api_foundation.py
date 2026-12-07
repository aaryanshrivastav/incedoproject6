"""Integration tests for Phase 4.1 API foundation (auth, hubz, rate limit, errors, middleware)."""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import jwt
import pytest
import redis.asyncio as aioredis
from fastapi import Depends
from fastapi.routing import APIRoute
from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import get_auth_context, issue_hs256_token
from kb.api.deps import HubAccess, hub_access
from kb.config import Settings
from kb.llm.fakes import FakeLLM
from tests.integration.helpers import create_test_hub

_TEST_SECRET = "test-secret-key-minimum-32-chars-long"


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _TEST_SECRET,
        "EMBEDDING_DIM": 768,
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "JWT_LEEWAY_SECONDS": 30,
        "CORS_ALLOW_ORIGINS": "http://localhost:5173",
        "MAX_REQUEST_BYTES": 1024,
        "TRUSTED_PROXY_COUNT": 0,
        "RATE_LIMIT_WINDOW_SECONDS": 60,
        "RATE_LIMIT_DEFAULT": 120,
        "RATE_LIMIT_QUERY": 20,
        "RATE_LIMIT_UPLOAD": 10,
        "RATE_LIMIT_IP": 240,
        "RATE_LIMIT_ON_ERROR": "deny",
    }
    base.update(overrides)
    # Never the developer's .env: it may turn guards off, which production refuses (F12).
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def _iter_v1_routes(app: Any) -> list[tuple[str, APIRoute, list[Any]]]:
    """Yield (full_path, APIRoute, router_dependencies) for all /v1 routes."""
    found: list[tuple[str, APIRoute, list[Any]]] = []
    for item in app.routes:
        if isinstance(item, APIRoute) and item.path.startswith("/v1"):
            found.append((item.path, item, []))
        elif hasattr(item, "original_router") and hasattr(item, "include_context"):
            ctx = item.include_context
            for route in item.original_router.routes:
                if isinstance(route, APIRoute):
                    full_path = f"{ctx.prefix}{route.path}"
                    if full_path.startswith("/v1"):
                        found.append((full_path, route, list(ctx.dependencies)))
    return found


def _route_has_auth_dep(route: APIRoute, router_deps: list[Any]) -> bool:
    for d in router_deps:
        if getattr(d, "dependency", None) is get_auth_context:
            return True
    for dep in route.dependant.dependencies:
        if dep.call is get_auth_context:
            return True
        # Check nested dependencies (e.g. hub_access or rate_limit wrapping get_auth_context)
        for sub in dep.dependencies:
            if sub.call is get_auth_context:
                return True
    return False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_structural_v1_routes_require_auth() -> None:
    """Every /v1 route must carry get_auth_context except the explicit allowlist."""
    allowlist = {"/v1/dev/token", "/v1/auth/google", "/v1/auth/guest"}
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    app = create_app(_make_settings(), redis_client=redis_client)
    try:
        v1_routes = _iter_v1_routes(app)
        assert len(v1_routes) >= 2  # /v1/me, /v1/hubs, etc.
        for full_path, route, router_deps in v1_routes:
            if full_path in allowlist:
                continue
            assert _route_has_auth_dep(route, router_deps), (
                f"Route {full_path} missing auth dependency"
            )
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_auth_401_failure_modes(db_session: AsyncSession) -> None:
    """Invalid, expired, wrong-alg, missing-claim, and malformed tokens all return uniform 401."""
    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(settings, session_factory=sf, redis_client=redis_client)

    now = datetime.now(UTC)
    valid_payload: dict[str, Any] = {
        "sub": "u1",
        "org_id": str(uuid4()),
        "tags": ["eng"],
        "hubs": [str(uuid4())],
        "roles": ["reader"],
        "iss": settings.JWT_ISSUER,
        "aud": settings.JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
    }

    def _bearer(
        payload_dict: dict[str, Any], secret: str = _TEST_SECRET, alg: str = "HS256"
    ) -> dict[str, str]:
        return {"Authorization": f"Bearer {jwt.encode(payload_dict, secret, algorithm=alg)}"}

    bad_headers: list[dict[str, str]] = [
        {},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer not.a.jwt"},
        _bearer({**valid_payload, "exp": int((now - timedelta(minutes=5)).timestamp())}),
        _bearer(valid_payload, secret="wrong-secret-32-chars-minimum-xxx"),
        _bearer(valid_payload, secret="", alg="none"),
        _bearer(valid_payload, alg="HS512"),
        _bearer({**valid_payload, "aud": "other"}),
        _bearer({**valid_payload, "iss": "other"}),
        _bearer({**valid_payload, "org_id": "not-a-uuid"}),
        _bearer({**valid_payload, "hubs": ["not-a-uuid"]}),
        _bearer({**valid_payload, "roles": []}),
    ]
    for req_claim in ("sub", "org_id", "tags", "hubs", "roles", "exp", "iat", "iss", "aud"):
        stripped = {k: v for k, v in valid_payload.items() if k != req_claim}
        bad_headers.append(
            {"Authorization": f"Bearer {jwt.encode(stripped, _TEST_SECRET, algorithm='HS256')}"}
        )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            seen_messages: set[str] = set()
            for hdrs in bad_headers:
                resp = await client.get("/v1/me", headers=hdrs)
                assert resp.status_code == 401
                assert resp.headers.get("WWW-Authenticate") == "Bearer"
                body = resp.json()
                assert body["error"]["code"] == "unauthorized"
                seen_messages.add(body["error"]["message"])
            # Uniform message regardless of failure reason
            assert len(seen_messages) == 1
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hub_authorization_404_masking_403_and_admin_list(
    db_session: AsyncSession,
) -> None:
    """Missing, cross-org, and unpermitted hubs yield identical 404s; role check yields 403."""
    org_a, org_b = uuid4(), uuid4()
    hub_a1 = await create_test_hub(db_session, org_a, "alpha-hub")
    hub_a2 = await create_test_hub(db_session, org_a, "beta-hub")
    hub_b1 = await create_test_hub(db_session, org_b, "other-org-hub")
    await db_session.commit()

    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(settings, session_factory=sf, redis_client=redis_client)

    # Test-only admin route using hub_access(min_role="admin")
    @app.get("/v1/hubs/{hub_id}/admin-probe")
    async def _admin_probe(
        ha: HubAccess = Depends(hub_access(min_role="admin")),  # noqa: B008
    ) -> dict[str, str]:
        return {"hub_id": str(ha.access.hub_id)}

    reader_tok = issue_hs256_token(
        settings=settings, user_id="reader-1", org_id=org_a, hubs=[hub_a1.id], roles=["reader"]
    )
    other_org_tok = issue_hs256_token(
        settings=settings, user_id="other-1", org_id=org_b, hubs=[hub_b1.id], roles=["admin"]
    )
    admin_tok = issue_hs256_token(
        settings=settings, user_id="admin-1", org_id=org_a, hubs=[], roles=["admin"]
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Unpermitted hub, cross-org hub, and random UUID -> identical 404 bodies
            r_unpermitted = await client.get(
                f"/v1/hubs/{hub_a2.id}/admin-probe",
                headers={"Authorization": f"Bearer {reader_tok}", "X-Request-ID": "req-11111111"},
            )
            r_cross_org = await client.get(
                f"/v1/hubs/{hub_a1.id}/admin-probe",
                headers={
                    "Authorization": f"Bearer {other_org_tok}",
                    "X-Request-ID": "req-11111111",
                },
            )
            r_missing = await client.get(
                f"/v1/hubs/{uuid4()}/admin-probe",
                headers={"Authorization": f"Bearer {reader_tok}", "X-Request-ID": "req-11111111"},
            )
            assert r_unpermitted.status_code == 404
            assert r_cross_org.status_code == 404
            assert r_missing.status_code == 404
            assert r_unpermitted.content == r_cross_org.content == r_missing.content

            # Reader on accessible hub -> 403 forbidden
            r_forbidden = await client.get(
                f"/v1/hubs/{hub_a1.id}/admin-probe",
                headers={"Authorization": f"Bearer {reader_tok}"},
            )
            assert r_forbidden.status_code == 403
            assert r_forbidden.json()["error"]["code"] == "forbidden"

            # Admin sees all org hubs sorted by name
            r_hubs = await client.get("/v1/hubs", headers={"Authorization": f"Bearer {admin_tok}"})
            assert r_hubs.status_code == 200
            assert [h["name"] for h in r_hubs.json()] == ["alpha-hub", "beta-hub"]
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rate_limiting_reset_isolation_xff_and_fail_policy(
    db_session: AsyncSession,
) -> None:
    """Rate limiter enforces 429 + Retry-After, per-user isolation, reset, XFF, and Redis errors."""
    org_id = uuid4()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()

    settings = _make_settings(
        RATE_LIMIT_WINDOW_SECONDS=2,
        RATE_LIMIT_DEFAULT=2,
        RATE_LIMIT_IP=100,
        TRUSTED_PROXY_COUNT=0,
    )
    app = create_app(settings, session_factory=sf, redis_client=redis_client)

    tok_u1 = issue_hs256_token(settings=settings, user_id="u1", org_id=org_id, roles=["reader"])
    tok_u2 = issue_hs256_token(settings=settings, user_id="u2", org_id=org_id, roles=["reader"])

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r1.status_code == 200
            assert r1.headers["X-RateLimit-Limit"] == "2"
            assert r1.headers["X-RateLimit-Remaining"] == "1"
            assert "X-RateLimit-Reset" in r1.headers

            r2 = await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r2.status_code == 200

            r3 = await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r3.status_code == 429
            assert int(r3.headers["Retry-After"]) >= 1
            assert r3.json()["error"]["code"] == "rate_limited"

            # User 2 is unaffected (per-user isolation)
            r_u2 = await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_u2}"})
            assert r_u2.status_code == 200

            # Window resets after 2 seconds
            await asyncio.sleep(2.2)
            r_reset = await client.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r_reset.status_code == 200

            # Spoofed X-Forwarded-For ignored when TRUSTED_PROXY_COUNT=0
            settings_ip = _make_settings(
                RATE_LIMIT_IP=1, RATE_LIMIT_WINDOW_SECONDS=10, TRUSTED_PROXY_COUNT=0
            )
            app_ip = create_app(settings_ip, session_factory=sf, redis_client=redis_client)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_ip), base_url="http://test"
            ) as ip_client:
                await ip_client.post(
                    "/v1/dev/token",
                    json={"user_id": "x"},
                    headers={"X-Forwarded-For": "1.1.1.1"},
                )
                r_spoof = await ip_client.post(
                    "/v1/dev/token",
                    json={"user_id": "x"},
                    headers={"X-Forwarded-For": "2.2.2.2"},
                )
                assert r_spoof.status_code == 429

        # Redis down -> 503 under deny, 200 under allow
        bad_redis = aioredis.from_url("redis://localhost:6399/0", decode_responses=True)
        app_deny = create_app(
            _make_settings(RATE_LIMIT_ON_ERROR="deny"), session_factory=sf, redis_client=bad_redis
        )
        app_allow = create_app(
            _make_settings(RATE_LIMIT_ON_ERROR="allow"), session_factory=sf, redis_client=bad_redis
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_deny), base_url="http://test"
        ) as c_deny:
            r_deny = await c_deny.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r_deny.status_code == 503
            assert r_deny.json()["error"]["code"] == "service_unavailable"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_allow), base_url="http://test"
        ) as c_allow:
            r_allow = await c_allow.get("/v1/me", headers={"Authorization": f"Bearer {tok_u1}"})
            assert r_allow.status_code == 200
        await bad_redis.aclose()
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_errors_request_ids_log_sanitation_cors_headers_and_body_limits(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify error envelope sanitation, request IDs, log safety, CORS, headers, and 413."""
    org_id = uuid4()
    settings = _make_settings(MAX_REQUEST_BYTES=100, CORS_ALLOW_ORIGINS="http://localhost:5173")
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(settings, session_factory=sf, redis_client=redis_client)

    class _ItemIn(BaseModel):
        count: int

    @app.post("/v1/test-val")
    async def _val_route(payload: _ItemIn) -> dict[str, int]:
        return {"count": payload.count}

    @app.get("/v1/test-crash")
    async def _crash_route() -> dict[str, str]:
        raise RuntimeError("boom SECRET-TOKEN")

    tok = issue_hs256_token(settings=settings, user_id="u1", org_id=org_id, roles=["reader"])

    try:
        caplog.set_level(logging.INFO)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Validation error never echoes submitted value
            r_val = await client.post(
                "/v1/test-val",
                json={"count": "SUPER-SECRET-INPUT-VALUE"},
                headers={"Authorization": f"Bearer {tok}", "X-Request-ID": "valid-req-1234"},
            )
            assert r_val.status_code == 422
            assert r_val.headers["X-Request-ID"] == "valid-req-1234"
            assert "SUPER-SECRET-INPUT-VALUE" not in r_val.text
            assert r_val.json()["error"]["code"] == "validation_error"

            # 2. Malformed X-Request-ID replaced
            r_bad_id = await client.get("/health", headers={"X-Request-ID": "bad id with spaces!!"})
            assert r_bad_id.headers["X-Request-ID"] != "bad id with spaces!!"

            # 3. Unhandled exception -> generic 500 without SECRET-TOKEN
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as c_crash:
                r_crash = await c_crash.get(
                    "/v1/test-crash", headers={"Authorization": f"Bearer {tok}"}
                )
                assert r_crash.status_code == 500
                assert "SECRET-TOKEN" not in r_crash.text
                assert r_crash.json()["error"]["code"] == "internal_error"

            # 4. Unknown route & wrong method use envelope
            r_404 = await client.get("/unknown-path")
            assert r_404.status_code == 404
            assert r_404.json()["error"]["code"] == "not_found"
            r_405 = await client.delete("/health")
            assert r_405.status_code == 405
            assert r_405.json()["error"]["code"] == "validation_error"

            # 5. Security headers & CORS allowed vs disallowed
            r_cors_ok = await client.get(
                "/v1/me",
                headers={"Authorization": f"Bearer {tok}", "Origin": "http://localhost:5173"},
            )
            assert r_cors_ok.headers["X-Content-Type-Options"] == "nosniff"
            assert r_cors_ok.headers["Referrer-Policy"] == "no-referrer"
            assert r_cors_ok.headers["X-Frame-Options"] == "DENY"
            assert r_cors_ok.headers["Cache-Control"] == "no-store"
            assert r_cors_ok.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

            r_cors_bad = await client.get(
                "/v1/me",
                headers={"Authorization": f"Bearer {tok}", "Origin": "https://evil.example.com"},
            )
            assert "Access-Control-Allow-Origin" not in r_cors_bad.headers

            # 6. Body size limit: Content-Length and chunked stream
            r_big = await client.post(
                "/v1/test-val",
                content=b"x" * 200,
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            )
            assert r_big.status_code == 413
            assert r_big.json()["error"]["code"] == "payload_too_large"

            async def _chunked_body() -> AsyncIterator[bytes]:
                yield b"x" * 60
                yield b"y" * 60

            r_chunked = await client.post(
                "/v1/test-val",
                content=_chunked_body(),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            )
            assert r_chunked.status_code == 413

            # 7. Failing auth request for log capture check
            await client.get("/v1/me", headers={"Authorization": "Bearer secret-bad-token-xyz"})

        # Verify no Authorization header or token string leaked into logs
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert tok not in all_logs
        assert "secret-bad-token-xyz" not in all_logs
        assert "valid-req-1234" in all_logs
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_production_config_validation_and_health_ready(
    db_session: AsyncSession,
) -> None:
    """Production validation refuses weak secret/wildcard CORS; /health/ready fails closed."""
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        _make_settings(APP_ENV="production", JWT_SECRET="change-me-locally")
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        _make_settings(APP_ENV="production", JWT_SECRET="too-short")
    with pytest.raises(ValidationError, match="CORS_ALLOW_ORIGINS"):
        _make_settings(
            APP_ENV="production",
            JWT_SECRET="a-very-strong-production-secret-32chars!",
            CORS_ALLOW_ORIGINS="*",
        )

    # /v1/dev/token returns 404 when APP_ENV=production
    prod_settings = _make_settings(
        APP_ENV="production",
        JWT_SECRET="a-very-strong-production-secret-32chars!",
    )
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    app_prod = create_app(
        prod_settings, session_factory=sf, redis_client=redis_client, llm=FakeLLM()
    )

    try:
        async with (
            app_prod.router.lifespan_context(app_prod),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_prod), base_url="http://test"
            ) as client,
        ):
            r_dev = await client.post("/v1/dev/token", json={"user_id": "u1"})
            assert r_dev.status_code == 404

            # The real guards load in the warm-up; /health/ready is 503 until it is done.
            r_ready = await client.get("/health/ready")
            for _ in range(240):
                r_ready = await client.get("/health/ready")
                if r_ready.status_code == 200:
                    break
                await asyncio.sleep(0.5)
            assert r_ready.status_code == 200
            assert r_ready.json() == {
                "status": "ok",
                "checks": {"postgres": "ok", "redis": "ok", "warming_up": "ok", "embedder": "ok"},
                "components": {"llm": "ok", "reranker": "ok"},
            }

        # /health/ready fails closed when Redis is unreachable, with no internals
        bad_redis = aioredis.from_url("redis://localhost:6399/0", decode_responses=True)
        app_bad_redis = create_app(
            prod_settings, session_factory=sf, redis_client=bad_redis, llm=FakeLLM()
        )
        async with (
            app_bad_redis.router.lifespan_context(app_bad_redis),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_bad_redis), base_url="http://test"
            ) as c_bad,
        ):
            r_fail = await c_bad.get("/health/ready")
            assert r_fail.status_code == 503
            assert r_fail.json() == {
                "status": "fail",
                "checks": {"postgres": "ok", "redis": "fail", "warming_up": "ok", "embedder": "ok"},
                "components": {"llm": "ok", "reranker": "ok"},
            }
        await bad_redis.aclose()
    finally:
        await redis_client.aclose()


def test_production_settings_helpers_ignore_a_developer_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit F12 (phase 5): production-mode test settings read the developer's ``.env``.

    A local ``.env`` may switch guards off (allowed in local/test only); a test that builds
    production settings must not inherit that, or it fails on that machine alone.
    """
    from tests.integration.test_guest_policy import _settings as guest_settings

    (tmp_path / ".env").write_text(
        "GROUNDING_CHECK=off\nGUARD_FAIL_MODE=open\nGUARD_ENABLED=false\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    for name in ("GROUNDING_CHECK", "GUARD_FAIL_MODE", "GUARD_ENABLED"):
        monkeypatch.delenv(name, raising=False)

    prod = _make_settings(
        APP_ENV="production", JWT_SECRET="a-very-strong-production-secret-32chars!"
    )
    assert prod.GROUNDING_CHECK == "nli" and prod.GUARD_FAIL_MODE == "closed"
    assert guest_settings(APP_ENV="production").GUARD_ENABLED is True
