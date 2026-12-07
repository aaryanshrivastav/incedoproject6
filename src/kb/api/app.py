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
from kb.api.lifecycle import WarmStep, WarmUp, register_app
from kb.api.middleware import record_route, register_middleware
from kb.api.routers import auth, conversations, dev, documents, health, query, v1
from kb.api.routers import metrics as metrics_router
from kb.api.webapp import build_web_app
from kb.cache.embeddings import EmbeddingCache, embedding_model_id
from kb.config import Settings, get_settings
from kb.db.session import create_engine, create_session_factory
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.generation.prompts import get_registry
from kb.guardrails.input_guard import InputGuard, build_input_guard
from kb.llm.client import LLMClient
from kb.llm.factory import (
    ConfigError,
    build_embedder,
    build_fallback_llm,
    build_judge,
    build_llm,
    build_reranker,
)
from kb.llm.faults import FaultyEmbedder, FaultyLLM, FaultyReranker, parse_plans
from kb.llm.instrumented import instrument_embedder, instrument_reranker
from kb.llm.resilience import Resilience, ResilienceConfig
from kb.logging_config import configure_logging
from kb.observability import metrics as obs_metrics
from kb.observability import tracing as obs_tracing
from kb.observability.cost import PricingTable
from kb.observability.online_eval import OnlineEvaluator
from kb.rag.factory import build_rag_service
from kb.rag.service import RagService
from kb.retrieval.rewrite import QueryRewriter

# A warm-up that finishes within this many seconds is done before the server accepts traffic, so
# a fast start (fakes, small models) is ready at once; a slow one carries on in the background and
# /health/ready answers 503 ``warming_up`` meanwhile (D-150).
WARMUP_STARTUP_WAIT_SECONDS = 2.0


def _configured_models(cfg: Settings) -> set[str]:
    return {
        m
        for m in (cfg.LLM_MODEL, cfg.JUDGE_MODEL, cfg.EMBEDDING_MODEL, cfg.LLM_FALLBACK_MODEL)
        if m
    }


def _prompt_ids() -> set[str]:
    """Every prompt file in the registry as ``name@version`` (bounds the prompt label)."""
    from kb.generation.prompts import get_registry

    return {f"{name}@{version}" for name, version in get_registry().files()}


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
    fallback_llm: LLMProtocol | None = None,
    resilience: Resilience | None = None,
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
        warmup_task = asyncio.create_task(warmup.run())
        # Loads continue in the background if slow; readiness reports it (never a silent wait).
        await asyncio.wait({warmup_task}, timeout=WARMUP_STARTUP_WAIT_SECONDS)
        online_eval.start()
        try:
            yield
        finally:
            _app.state.shutting_down = True  # not ready, and no new work from here on
            if not warmup_task.done():
                warmup_task.cancel()
            await asyncio.gather(warmup_task, return_exceptions=True)
            await online_eval.stop(min(cfg.ONLINE_EVAL_TIMEOUT_SECONDS, cfg.SHUTDOWN_GRACE_SECONDS))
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

    # Retries, breakers, the model gate and the request deadline are shared by every model client
    # of this app (7.2). Fault plans exist only when APP_ENV=test (settings refuse them elsewhere).
    resilience = (
        resilience if resilience is not None else Resilience(ResilienceConfig.from_settings(cfg))
    )
    plans = parse_plans(cfg.FAULT_INJECTION) if cfg.FAULT_INJECTION.strip() else {}

    raw_embedder = embedder if embedder is not None else build_embedder(cfg)
    if "embedder" in plans:
        raw_embedder = FaultyEmbedder(raw_embedder, plans["embedder"])
    # Query-embedding cache (7.3, D-152): vectors only, keyed by the embedding model id; a Redis
    # failure is a bypass. Built here and nowhere else, so CLI, eval, red-team and compare runs
    # never use it.
    embedding_cache = (
        EmbeddingCache(
            actual_redis,
            model_id=embedding_model_id(
                cfg.EMBEDDING_PROVIDER,
                str(getattr(raw_embedder, "model_name", "unknown")),
                raw_embedder.dimension,
                cfg.EMBEDDING_QUERY_PREFIX,
            ),
            dimension=raw_embedder.dimension,
            ttl_seconds=cfg.EMBED_CACHE_TTL_SECONDS,
            max_keys=cfg.EMBED_CACHE_MAX_KEYS,
        )
        if cfg.EMBED_CACHE_ENABLED
        else None
    )
    actual_embedder = instrument_embedder(raw_embedder, resilience, embedding_cache)

    is_local_or_test = cfg.APP_ENV.strip().lower() in ("local", "test")
    if llm is not None:
        actual_llm = llm
    elif cfg.LLM_PROVIDER.strip() or not is_local_or_test:
        actual_llm = build_llm(cfg)
    else:
        from kb.llm.fakes import FakeLLM

        actual_llm = FakeLLM()

    raw_reranker: RerankerProtocol
    if reranker is not None:
        raw_reranker = reranker
    elif cfg.RERANKER_PROVIDER.strip() or not is_local_or_test:
        raw_reranker = build_reranker(cfg)
    else:
        from kb.llm.fakes import FakeReranker

        raw_reranker = FakeReranker()
    if "reranker" in plans:
        raw_reranker = FaultyReranker(raw_reranker, plans["reranker"])
    actual_reranker = instrument_reranker(raw_reranker, resilience)

    actual_fallback = fallback_llm if fallback_llm is not None else build_fallback_llm(cfg)
    if "llm" in plans:
        actual_llm = FaultyLLM(actual_llm, plans["llm"])
    if actual_fallback is not None and "fallback" in plans:
        actual_fallback = FaultyLLM(actual_fallback, plans["fallback"])
    llm_client = LLMClient(actual_llm, resilience=resilience, fallback=actual_fallback)

    if rag_service is not None:
        actual_rag_service = rag_service
    else:
        actual_rag_service = build_rag_service(
            cfg,
            session_factory=actual_sf,
            embedder=actual_embedder,
            reranker=actual_reranker,
            llm_client=llm_client,
            redis_client=actual_redis if cfg.ANSWER_CACHE_ENABLED else None,
        )

    actual_rewriter = (
        query_rewriter
        if query_rewriter is not None
        else QueryRewriter(llm_client, history_turns=cfg.REWRITE_HISTORY_TURNS)
    )

    actual_guard = (
        input_guard if input_guard is not None else build_input_guard(cfg, resilience=resilience)
    )

    async def _live_busy() -> bool:
        """True while live model work runs or waits here, or any answer holds a slot (D-138)."""
        if resilience.live_pending():
            return True
        return await query.answers_in_flight(actual_redis)

    online_eval = OnlineEvaluator(
        actual_sf,
        _online_judge(cfg, online_eval_judge),
        rate=cfg.ONLINE_EVAL_SAMPLE_RATE,
        queue_max=cfg.ONLINE_EVAL_QUEUE_MAX,
        timeout_seconds=cfg.ONLINE_EVAL_TIMEOUT_SECONDS,
        busy=_live_busy,  # the judge runs only while no live work does (6, F3; 7.2)
        resilience=resilience,
    )

    async def _warm_embedder() -> None:
        await raw_embedder.embed_query("warm up")

    async def _warm_reranker() -> None:
        await raw_reranker.rerank("warm up", ["warm up"])

    async def _warm_guards() -> None:
        await asyncio.to_thread(actual_guard.warm_up)

    warm_steps: list[WarmStep] = [("input_guard", _warm_guards)]
    output_guard = getattr(actual_rag_service, "output_guard", None)
    if output_guard is not None:

        async def _warm_output_guard() -> None:
            await asyncio.to_thread(output_guard.warm_up)

        warm_steps.append(("output_guard", _warm_output_guard))
    warm_steps += [("embedder", _warm_embedder), ("reranker", _warm_reranker)]
    warmup = WarmUp(warm_steps, cfg.WARMUP_TIMEOUT_SECONDS)
    embedder_model = str(getattr(raw_embedder, "model_name", "unknown"))
    reranker_model = str(getattr(raw_reranker, "model_name", "unknown"))

    def _embedder_ok() -> bool:
        """The embedder is usable: it did not fail warm-up and its breaker is not open."""
        return (
            warmup.failed_component != "embedder"
            and resilience.breaker(embedder_model, "embed").state != "open"
        )

    def _reranker_ok() -> bool:
        return resilience.breaker(reranker_model, "rerank").state == "closed"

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
    app.state.resilience = resilience
    register_app(app)
    app.state.warmup = warmup
    app.state.shutting_down = False
    app.state.embedder_ok = _embedder_ok
    app.state.reranker_probe = _reranker_ok

    register_exception_handlers(app)
    register_middleware(app, cfg)
    app.state.web_fallback = build_web_app(cfg)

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
        prompts=_prompt_ids(),
    )
    obs_metrics.install(metrics)

    # Mount dev token endpoint ONLY in local or test environments
    if is_local_or_test:
        app.include_router(dev.router)

    return app
