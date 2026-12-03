"""Health and readiness probe endpoints."""

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe returning basic status."""
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    """Readiness probe verifying Postgres, Redis and LLM connectivity without leaking details."""
    pg_ok = False
    redis_ok = False

    try:
        sf: async_sessionmaker[AsyncSession] = request.app.state.session_factory
        async with sf() as session:
            await session.execute(text("SELECT 1"))
        pg_ok = True
    except Exception:
        pg_ok = False

    try:
        rc: Any = request.app.state.redis_client
        pong = await rc.ping()
        redis_ok = bool(pong)
    except Exception:
        redis_ok = False

    try:
        llm_ok = await request.app.state.llm_client.health_check()
    except Exception:
        llm_ok = False

    all_ok = pg_ok and redis_ok and llm_ok
    payload = {
        "status": "ok" if all_ok else "fail",
        "checks": {
            "postgres": "ok" if pg_ok else "fail",
            "redis": "ok" if redis_ok else "fail",
            "llm": "ok" if llm_ok else "fail",
        },
    }
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)
