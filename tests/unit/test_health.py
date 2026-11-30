"""Unit tests for the FastAPI health check endpoint."""

import pytest

from kb.api.app import create_app
from kb.api.routers.health import health
from kb.config import Settings


@pytest.mark.asyncio
async def test_health_endpoint_direct() -> None:
    """The health handler returns status ok."""
    result = await health()
    assert result == {"status": "ok"}


def test_health_route_in_fastapi_app() -> None:
    """The /health route is registered on the FastAPI app with GET method."""
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars",
        EMBEDDING_DIM=768,
    )
    app = create_app(settings)
    paths = app.openapi()["paths"]
    assert "/health" in paths, "/health route must be registered in app"
    assert "get" in paths["/health"], "/health GET method must be registered in app"
