"""Readiness probes the LLM and CORS is outermost (audit M13)."""

from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.config import Settings
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.llm.ollama import OllamaLLM

ORIGIN = "http://localhost:5173"


class _OkSession:
    async def __aenter__(self) -> "_OkSession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def execute(self, *_: object) -> None:
        return None


def _session_factory() -> async_sessionmaker[AsyncSession]:
    return _OkSession  # type: ignore[return-value]


class _Redis:
    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def _settings(**kw: Any) -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        JWT_SECRET="test-secret-key-minimum-32-chars",
        EMBEDDING_DIM=768,
        CORS_ALLOW_ORIGINS=ORIGIN,
        MAX_REQUEST_BYTES=100,
        **kw,
    )


def _app(llm: Any) -> Any:
    # Guards off: their models (Presidio, spaCy) take seconds to load and are not under test here.
    return create_app(
        _settings(GUARD_ENABLED=False),
        session_factory=_session_factory(),
        redis_client=_Redis(),
        embedder=FakeEmbedder(dimension=768),
        llm=llm,
        reranker=FakeReranker(),
    )


def _ollama(handler: Any) -> OllamaLLM:
    return OllamaLLM(transport=httpx.MockTransport(handler))


async def test_ollama_health_check_true_on_200_false_on_error_and_connect_failure() -> None:
    assert await _ollama(lambda r: httpx.Response(200, json={"version": "0.5"})).health_check()
    assert not await _ollama(lambda r: httpx.Response(500)).health_check()

    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    assert not await _ollama(_refuse).health_check()


async def test_llm_client_counts_adapters_without_a_probe_as_ready() -> None:
    assert await LLMClient(FakeLLM()).health_check() is True


async def test_readiness_reports_every_component_once_warmed_up() -> None:
    app = _app(FakeLLM())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            r = await c.get("/health/ready")

    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["checks"] == {
        "postgres": "ok",
        "redis": "ok",
        "warming_up": "ok",
        "embedder": "ok",
    }
    assert body["components"] == {"llm": "ok", "reranker": "ok"}


async def test_a_dead_llm_is_reported_degraded_but_does_not_fail_readiness() -> None:
    """D-150: the LLM is informational, because refusals and a fallback can still serve."""
    app = _app(_ollama(lambda r: httpx.Response(503)))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            r = await c.get("/health/ready")

    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["components"]["llm"] == "degraded"


@pytest.mark.parametrize("path", ["/health", "/v1/dev/token"])
async def test_oversized_body_rejection_still_carries_cors_headers(path: str) -> None:
    """The 413 comes from the body-limit middleware; CORS (outermost) must still wrap it."""
    app = _app(FakeLLM())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post(
            path,
            content=b"x" * 5000,
            headers={"Origin": ORIGIN, "Content-Type": "application/json"},
        )

    assert r.status_code == 413
    assert r.headers.get("access-control-allow-origin") == ORIGIN
    assert r.headers.get("x-request-id")
