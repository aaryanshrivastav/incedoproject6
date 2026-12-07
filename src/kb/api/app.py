"""FastAPI application factory with zero import-time side effects."""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from kb import __version__
from kb.api.auth import JwtVerifier, TokenVerifier
from kb.api.errors import register_exception_handlers
from kb.api.google_auth import GoogleTokenVerifier, JwksGoogleVerifier
from kb.api.middleware import record_route, register_middleware
from kb.api.routers import auth, conversations, dev, documents, health, query, v1
from kb.api.routers import metrics as metrics_router
from kb.config import Settings, get_settings
from kb.db.session import create_engine, create_session_factory
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.generation.prompts import get_registry
from kb.guardrails.input_guard import InputGuard, build_input_guard
from kb.llm.client import LLMClient
from kb.llm.factory import ConfigError, build_embedder, build_judge, build_llm, build_reranker
from kb.llm.instrumented import instrument_embedder, instrument_reranker
from kb.logging_config import configure_logging
from kb.observability import metrics as obs_metrics
from kb.observability import tracing as obs_tracing
from kb.observability.cost import PricingTable
from kb.observability.online_eval import OnlineEvaluator
from kb.rag.factory import build_rag_service
from kb.rag.service import RagService
from kb.retrieval.rewrite import QueryRewriter


def _configured_models(cfg: Settings) -> set[str]:
    return {m for m in (cfg.LLM_MODEL, cfg.JUDGE_MODEL, cfg.EMBEDDING_MODEL) if m}


def _prompt_versions() -> set[str]:
    """Versions found in the prompts folder (``name.vX.Y.Z.md`` gives ``X.Y.Z``)."""
    from kb.generation.prompts import get_registry

    return get_registry().known_versions()


def _active_prompts() -> dict[str, str]:
    """Each prompt's active version and the hash of its file, for the config hash (F5).

    A prompt whose active file cannot be read is recorded as ``invalid``, so the hash still
    changes when the active prompt changes and the request is not refused here.
    """
    from kb.generation.prompts import PromptLoadError, get_registry

    registry = get_registry()
    active: dict[str, str] = {}
    for name in registry.names():
        try:
            version = registry.active(name)
            active[name] = f"{version}:{registry.get(name).meta.sha256}"
        except PromptLoadError:
            active[name] = "invalid"
    return active


def _config_hash(cfg: Settings, pricing: PricingTable) -> str:
    """Short hash of what shapes answers (models, prompts, retrieval, guards, pricing)."""
    import hashlib
    import json

    payload = {
        "llm": cfg.LLM_MODEL,
        "embedding": cfg.EMBEDDING_MODEL,
        "refusal_min_score": cfg.REFUSAL_MIN_SCORE,
        "on_uncited": cfg.ON_UNCITED,
        "guard": [cfg.GUARD_ENABLED, cfg.GUARD_FAIL_MODE],
        "pricing": pricing.version,
        "prompts": _active_prompts(),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _online_judge(cfg: Settings, injected: LLMProtocol | None) -> LLMProtocol | None:
    """The judge for online sampling: injected, or built from JUDGE_*; None when unusable."""
    if injected is not None or cfg.ONLINE_EVAL_SAMPLE_RATE <= 0.0:
        return injected
    try:
        return build_judge(cfg)
    except ConfigError:
        return None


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
    input_guard: InputGuard | None = None,
    online_eval_judge: LLMProtocol | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application without import-time side effects."""
    if sys.platform == "win32" and not isinstance(
        asyncio.get_event_loop_policy(), asyncio.WindowsSelectorEventLoopPolicy
    ):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    cfg = settings if settings is not None else get_settings()
    configure_logging(cfg.LOG_LEVEL)
    # A prompt file edited after release, a missing registry entry or a bad header stops startup.
    get_registry().check()

    owns_engine = session_factory is None
    owns_redis = redis_client is None
    engine: AsyncEngine | None = None
    actual_sf = session_factory
    actual_redis = redis_client

    if actual_sf is None:
        engine = create_engine(cfg.DATABASE_URL)
        actual_sf = create_session_factory(engine)

    if actual_redis is None:
        actual_redis = aioredis.from_url(cfg.REDIS_URL, decode_responses=True)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(actual_guard.warm_up)
        online_eval.start()
        try:
            yield
        finally:
            await online_eval.stop(cfg.ONLINE_EVAL_TIMEOUT_SECONDS)
            telemetry.force_flush()
            telemetry.shutdown()
            if obs_tracing.runtime() is telemetry:
                obs_tracing.install(None)
            if obs_metrics.current() is metrics:
                obs_metrics.install(None)
            if owns_redis and actual_redis is not None:
                await actual_redis.aclose()
            if owns_engine and engine is not None:
                await engine.dispose()

    pricing = PricingTable.load(cfg.PRICING_FILE)
    telemetry = obs_tracing.Telemetry.from_settings(cfg, pricing)
    obs_tracing.install(telemetry)
    telemetry.config_hash = _config_hash(cfg, pricing)

    actual_embedder = instrument_embedder(embedder if embedder is not None else build_embedder(cfg))

    is_local_or_test = cfg.APP_ENV.strip().lower() in ("local", "test")
    if llm is not None:
        actual_llm = llm
    elif cfg.LLM_PROVIDER.strip() or not is_local_or_test:
        actual_llm = build_llm(cfg)
    else:
        from kb.llm.fakes import FakeLLM

        actual_llm = FakeLLM()

    if reranker is not None:
        actual_reranker = instrument_reranker(reranker)
    elif cfg.RERANKER_PROVIDER.strip() or not is_local_or_test:
        actual_reranker = instrument_reranker(build_reranker(cfg))
    else:
        from kb.llm.fakes import FakeReranker

        actual_reranker = instrument_reranker(FakeReranker())

    llm_client = LLMClient(actual_llm)

    if rag_service is not None:
        actual_rag_service = rag_service
    else:
        actual_rag_service = build_rag_service(
            cfg,
            session_factory=actual_sf,
            embedder=actual_embedder,
            reranker=actual_reranker,
            llm_client=llm_client,
        )

    actual_rewriter = (
        query_rewriter
        if query_rewriter is not None
        else QueryRewriter(llm_client, history_turns=cfg.REWRITE_HISTORY_TURNS)
    )

    actual_guard = input_guard if input_guard is not None else build_input_guard(cfg)

    online_eval = OnlineEvaluator(
        actual_sf,
        _online_judge(cfg, online_eval_judge),
        rate=cfg.ONLINE_EVAL_SAMPLE_RATE,
        queue_max=cfg.ONLINE_EVAL_QUEUE_MAX,
        timeout_seconds=cfg.ONLINE_EVAL_TIMEOUT_SECONDS,
        busy=lambda: query.answers_in_flight(actual_redis),  # judge only while idle (6, F3)
    )

    app = FastAPI(
        title="KnowledgeHubris",
        version=__version__,
        lifespan=_lifespan,
        dependencies=[Depends(record_route)],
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
    app.state.llm_client = llm_client
    app.state.query_rewriter = actual_rewriter
    app.state.input_guard = actual_guard
    app.state.online_eval = online_eval

    register_exception_handlers(app)
    register_middleware(app, cfg)

    app.include_router(health.router)
    app.include_router(metrics_router.router)
    app.include_router(auth.router)
    app.include_router(v1.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(conversations.router)

    metrics = obs_metrics.Metrics(
        routes=set(),  # templates are admitted as routes match (record_route)
        models=pricing.known_models() | _configured_models(cfg),
        prompt_versions=_prompt_versions(),
        prompt_names=set(get_registry().names()),
    )
    obs_metrics.install(metrics)

    # Mount dev token endpoint ONLY in local or test environments
    if is_local_or_test:
        app.include_router(dev.router)

    return app
