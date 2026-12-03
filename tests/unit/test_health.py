"""Unit tests for the FastAPI health check endpoint."""

import pytest

from kb.api import app as app_module
from kb.api.app import create_app
from kb.api.routers.health import health
from kb.config import Settings
from kb.llm.fakes import FakeEmbedder


@pytest.mark.asyncio
async def test_health_endpoint_direct() -> None:
    """The health handler returns status ok."""
    result = await health()
    assert result == {"status": "ok"}


def test_health_route_in_fastapi_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """The /health route is registered on the FastAPI app with GET method.

    Uses a fake embedder and fails if the app tries to build the real one, so
    the unit test never loads the BGE model (which takes minutes on CPU).
    """

    def _forbid_real_embedder(_cfg: object) -> None:
        raise AssertionError("unit tests must not build the real embedder")

    monkeypatch.setattr(app_module, "build_embedder", _forbid_real_embedder)
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars",
        EMBEDDING_DIM=768,
    )
    app = create_app(settings, embedder=FakeEmbedder(dimension=768))
    paths = app.openapi()["paths"]
    assert "/health" in paths, "/health route must be registered in app"
    assert "get" in paths["/health"], "/health GET method must be registered in app"
