"""FastAPI application factory with zero import-time side effects."""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as aioredis
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from kb import __version__
from kb.api.auth import JwtVerifier, TokenVerifier
from kb.api.errors import register_exception_handlers
from kb.api.middleware import register_middleware
from kb.api.routers import dev, documents, health, v1
from kb.config import Settings, get_settings
from kb.domain.protocols import EmbedderProtocol
from kb.llm.factory import build_embedder


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    redis_client: Any | None = None,
    token_verifier: TokenVerifier | None = None,
    embedder: EmbedderProtocol | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application without import-time side effects."""
    if sys.platform == "win32" and not isinstance(
        asyncio.get_event_loop_policy(), asyncio.WindowsSelectorEventLoopPolicy
    ):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    cfg = settings if settings is not None else get_settings()

    owns_engine = session_factory is None
    owns_redis = redis_client is None
    engine: AsyncEngine | None = None
    actual_sf = session_factory
    actual_redis = redis_client

    if actual_sf is None:
        engine = create_async_engine(cfg.DATABASE_URL, echo=False, pool_pre_ping=True)
        actual_sf = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )

    if actual_redis is None:
        actual_redis = aioredis.from_url(cfg.REDIS_URL, decode_responses=True)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_redis and actual_redis is not None:
                await actual_redis.aclose()
            if owns_engine and engine is not None:
                await engine.dispose()

    app = FastAPI(
        title="Enterprise GenAI Knowledge Assistant",
        version=__version__,
        lifespan=_lifespan,
    )

    app.state.settings = cfg
    app.state.session_factory = actual_sf
    app.state.redis_client = actual_redis
    app.state.token_verifier = token_verifier if token_verifier is not None else JwtVerifier(cfg)
    app.state.embedder = embedder if embedder is not None else build_embedder(cfg)

    register_exception_handlers(app)
    register_middleware(app, cfg)

    app.include_router(health.router)
    app.include_router(v1.router)
    app.include_router(documents.router)

    # Mount dev token endpoint ONLY in local or test environments
    if cfg.APP_ENV.strip().lower() in ("local", "test"):
        app.include_router(dev.router)

    return app
