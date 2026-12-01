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
from kb.api.google_auth import GoogleTokenVerifier, JwksGoogleVerifier
from kb.api.middleware import register_middleware
from kb.api.routers import auth, conversations, dev, documents, health, query, v1
from kb.config import Settings, get_settings
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.factory import build_embedder, build_llm, build_reranker
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from kb.retrieval.rewrite import QueryRewriter


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    redis_client: Any | None = None,
    token_verifier: TokenVerifier | None = None,
    google_verifier: GoogleTokenVerifier | None = None,
    embedder: EmbedderProtocol | None = None,
    llm: LLMProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    rag_service: RagService | None = None,
    query_rewriter: QueryRewriter | None = None,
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

    actual_embedder = embedder if embedder is not None else build_embedder(cfg)

    is_local_or_test = cfg.APP_ENV.strip().lower() in ("local", "test")
    if llm is not None:
        actual_llm = llm
    elif cfg.LLM_PROVIDER.strip() or not is_local_or_test:
        actual_llm = build_llm(cfg)
    else:
        from kb.llm.fakes import FakeLLM

        actual_llm = FakeLLM()

    if reranker is not None:
        actual_reranker = reranker
    elif cfg.RERANKER_PROVIDER.strip() or not is_local_or_test:
        actual_reranker = build_reranker(cfg)
    else:
        from kb.llm.fakes import FakeReranker

        actual_reranker = FakeReranker()

    llm_client = LLMClient(actual_llm)

    if rag_service is not None:
        actual_rag_service = rag_service
    else:
        hybrid = HybridRetriever(
            actual_sf,
            actual_embedder,
            config=RetrievalConfig(
                vector_k=cfg.RETRIEVAL_VECTOR_K,
                fts_k=cfg.RETRIEVAL_FTS_K,
                fused_k=cfg.RETRIEVAL_FUSED_K,
                rrf_k=cfg.RETRIEVAL_RRF_K,
                hnsw_ef_search=cfg.RETRIEVAL_HNSW_EF_SEARCH,
            ),
        )
        rerank_stage = RerankStage(
            actual_reranker,
            config=RerankConfig(
                enabled=cfg.RERANK_ENABLED,
                top_n=cfg.RERANK_TOP_N,
            ),
        )
        retriever = Retriever(hybrid, rerank_stage)
        assembler = ContextAssembler(
            config=ContextConfig(
                budget_tokens=cfg.CONTEXT_BUDGET_TOKENS,
                expand_parents=cfg.CONTEXT_EXPAND_PARENTS,
            ),
            session_factory=actual_sf,
        )
        generator = Generator(
            llm_client,
            on_uncited=cfg.ON_UNCITED,
            snippet_max_chars=cfg.SNIPPET_MAX_CHARS,
        )
        actual_rag_service = RagService(
            retriever=retriever,
            assembler=assembler,
            generator=generator,
            refusal_min_score=cfg.REFUSAL_MIN_SCORE,
        )

    actual_rewriter = (
        query_rewriter
        if query_rewriter is not None
        else QueryRewriter(llm_client, history_turns=cfg.REWRITE_HISTORY_TURNS)
    )

    app = FastAPI(
        title="Enterprise GenAI Knowledge Assistant",
        version=__version__,
        lifespan=_lifespan,
    )

    app.state.settings = cfg
    app.state.session_factory = actual_sf
    app.state.redis_client = actual_redis
    app.state.token_verifier = token_verifier if token_verifier is not None else JwtVerifier(cfg)
    app.state.google_verifier = (
        google_verifier if google_verifier is not None else JwksGoogleVerifier(cfg)
    )
    app.state.embedder = actual_embedder
    app.state.rag_service = actual_rag_service
    app.state.query_rewriter = actual_rewriter

    register_exception_handlers(app)
    register_middleware(app, cfg)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(v1.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(conversations.router)

    # Mount dev token endpoint ONLY in local or test environments
    if is_local_or_test:
        app.include_router(dev.router)

    return app
