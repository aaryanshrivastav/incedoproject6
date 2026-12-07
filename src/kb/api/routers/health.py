"""Health and readiness probe endpoints.

``/health`` is liveness only: it answers while the process runs. ``/health/ready`` says whether
this instance should receive traffic (D-150):

* Required: Postgres, Redis, the warm-up (models loaded) and the embedder. Any one failing, or a
  warm-up still running, answers 503.
* Informational: the LLM, its fallback and the reranker. They show ``ok`` or ``degraded`` and never
  fail readiness on their own: answers can still be refused with a clear reason, a fallback may
  serve, and a failing reranker only costs ranking quality.

Nothing here leaks hosts, versions or error text.
"""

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


async def _postgres_ok(request: Request) -> bool:
    try:
        sf: async_sessionmaker[AsyncSession] = request.app.state.session_factory
        async with sf() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def _redis_ok(request: Request) -> bool:
    try:
        rc: Any = request.app.state.redis_client
        return bool(await rc.ping())
    except Exception:
        return False


async def _llm_status(request: Request) -> dict[str, str]:
    """The model services' state: ``ok`` or ``degraded`` (informational only)."""
    client = request.app.state.llm_client
    out: dict[str, str] = {}
    try:
        primary = bool(await client.health_check())
    except Exception:
        primary = False
    resilience = client.resilience
    if resilience is not None and any(
        state != "closed"
        for (model, purpose), state in resilience.breaker_states().items()
        if model == client.model_name and purpose in ("answer", "rewrite")
    ):
        primary = False
    out["llm"] = "ok" if primary else "degraded"
    if client.fallback_model_name is not None:
        try:
            fallback = await client.fallback_health_check()
        except Exception:
            fallback = False
        out["llm_fallback"] = "ok" if fallback else "degraded"
    return out


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    """Readiness probe: 200 when this instance can serve, 503 while warming up or shutting down."""
    state = request.app.state
    warmup = state.warmup
    shutting_down: bool = state.shutting_down

    pg_ok = await _postgres_ok(request)
    redis_ok = await _redis_ok(request)
    embedder_ok: bool = state.embedder_ok()
    if warmup.ready:
        warm = "ok"
    elif warmup.state == "failed":
        warm = "fail"
    else:
        warm = "warming_up"

    checks = {
        "postgres": "ok" if pg_ok else "fail",
        "redis": "ok" if redis_ok else "fail",
        "warming_up": warm,
        "embedder": "ok" if embedder_ok else "fail",
    }
    components = await _llm_status(request)
    components["reranker"] = "ok" if state.reranker_probe() else "degraded"

    all_ok = pg_ok and redis_ok and embedder_ok and warmup.ready and not shutting_down
    if shutting_down:
        status = "shutting_down"
    elif all_ok:
        status = "ok"
    elif warm == "warming_up":
        status = "warming_up"
    else:
        status = "fail"
    payload = {"status": status, "checks": checks, "components": components}
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)
