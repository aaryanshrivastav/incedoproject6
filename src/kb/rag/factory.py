"""One place that wires settings into a RagService (audit E8).

The API, `kb ask`, `kb eval run` and the ablation script all need the same pipeline:
hybrid retrieval -> rerank -> context assembly -> cited generation. They used to assemble it by
hand and drifted (for example `kb ask` ignored every RETRIEVAL_* setting). Everything now goes
through ``build_rag_service`` and ``pipeline_configs``.
"""

import hashlib
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.cache.answers import AnswerCache, AnswerKeyContext, hash_json
from kb.cache.embeddings import embedding_model_id
from kb.config import Settings
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.guardrails.context_guard import ContextGuard
from kb.guardrails.grounding import GroundingChecker, GroundingLabeller
from kb.guardrails.grounding_nli import NLIGroundingChecker
from kb.guardrails.injection import default_ruleset
from kb.guardrails.output_guard import OutputGuard
from kb.guardrails.output_topic import OutputTopicCheck
from kb.guardrails.pii import PresidioRedactor, parse_csv
from kb.llm.client import LLMClient
from kb.llm.factory import build_guard_llm, build_nli_scorer
from kb.llm.resilience import Resilience
from kb.rag.catalog import CatalogLister
from kb.rag.multipart import MultiPartRoute
from kb.rag.service import RagService
from kb.rag.summary import DocumentSummarizer
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever


def pipeline_configs(
    settings: Settings,
    overrides: dict[str, Any] | None = None,
) -> tuple[RetrievalConfig, RerankConfig, ContextConfig, float | None]:
    """Build retrieval, rerank and context configs plus the refusal threshold from Settings.

    Args:
        settings: Application settings (the only config source, I4).
        overrides: Optional in-memory overrides keyed like ``retrieval.vector_k``,
            ``retrieval.fts_k``, ``retrieval.fused_k``, ``rerank.enabled``, ``rerank.top_n``,
            ``context.budget_tokens`` and ``refusal.min_score`` (used by eval and `kb ask`).

    Returns:
        ``(RetrievalConfig, RerankConfig, ContextConfig, refusal_min_score)``, where the
        threshold is ``None`` when refusal gating is off.
    """
    o = overrides or {}
    retrieval = RetrievalConfig(
        vector_k=int(o.get("retrieval.vector_k", settings.RETRIEVAL_VECTOR_K)),
        fts_k=int(o.get("retrieval.fts_k", settings.RETRIEVAL_FTS_K)),
        fused_k=int(o.get("retrieval.fused_k", settings.RETRIEVAL_FUSED_K)),
        rrf_k=settings.RETRIEVAL_RRF_K,
        hnsw_ef_search=settings.RETRIEVAL_HNSW_EF_SEARCH,
    )
    rerank = RerankConfig(
        enabled=bool(o.get("rerank.enabled", settings.RERANK_ENABLED)),
        top_n=int(o.get("rerank.top_n", settings.RERANK_TOP_N)),
    )
    context = ContextConfig(
        budget_tokens=int(o.get("context.budget_tokens", settings.CONTEXT_BUDGET_TOKENS)),
    )
    raw_min_score = o.get("refusal.min_score", settings.REFUSAL_MIN_SCORE)
    min_score = None if raw_min_score is None else float(raw_min_score)
    return retrieval, rerank, context, min_score


def _model_id(component: object, fallback: str) -> str:
    return str(getattr(component, "model_name", fallback))


def _grounding_model(settings: Settings) -> str:
    if settings.GROUNDING_CHECK == "nli":
        return f"nli:{settings.GROUNDING_NLI_MODEL}"
    if settings.GROUNDING_CHECK == "llm":
        return f"llm:{settings.GUARD_LLM_MODEL or settings.JUDGE_MODEL or settings.LLM_MODEL}"
    return "none"


def guard_threshold_hash(settings: Settings) -> str:
    """A hash of every guard setting that can change what a user is shown (D-153)."""
    names = (
        "GUARD_ENABLED",
        "GUARD_FAIL_MODE",
        "INJECTION_BLOCK_THRESHOLD",
        "INJECTION_REVIEW_THRESHOLD",
        "TOPIC_BLOCK_THRESHOLD",
        "CONTEXT_INJECTION_DROP_THRESHOLD",
        "CONTEXT_INJECTION_FLAG_THRESHOLD",
        "GROUNDING_CHECK",
        "GROUNDING_NLI_THRESHOLD",
        "GROUNDING_MIN_SUPPORTED",
        "PROMPT_OVERLAP_MAX",
        "OUTPUT_PII_ENTITIES",
        "OUTPUT_PII_ALWAYS_REDACT",
        "PII_SCORE_THRESHOLD",
        "PII_ALLOWLIST",
    )
    return hash_json({n: getattr(settings, n) for n in names})


def answer_cache_hmac_key(settings: Settings) -> bytes:
    """The signing key: ``CACHE_HMAC_KEY``, else one derived from ``JWT_SECRET`` (local/test)."""
    if settings.CACHE_HMAC_KEY:
        return settings.CACHE_HMAC_KEY.encode("utf-8")
    return hashlib.sha256(b"kb-answer-cache:" + settings.JWT_SECRET.encode("utf-8")).digest()


def build_answer_cache(
    settings: Settings,
    redis_client: Any,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    generator: Generator,
    llm_client: LLMClient,
    embedder: EmbedderProtocol,
    reranker: RerankerProtocol,
    retrieval_cfg: RetrievalConfig,
    rerank_cfg: RerankConfig,
    context_cfg: ContextConfig,
    min_score: float | None,
    min_similarity: float | None,
) -> AnswerCache:
    """The answer cache with every fixed key component taken from the running configuration."""
    meta = generator.metadata
    ctx = AnswerKeyContext(
        prompt_name=meta.name,
        prompt_version=meta.version,
        prompt_sha256=meta.sha256,
        llm_model=llm_client.model_name,
        embedder_model=embedding_model_id(
            settings.EMBEDDING_PROVIDER,
            _model_id(embedder, settings.EMBEDDING_MODEL),
            embedder.dimension,
            settings.EMBEDDING_QUERY_PREFIX,
        ),
        reranker_model=(
            f"{settings.RERANKER_PROVIDER}:{_model_id(reranker, settings.RERANKER_MODEL)}"
        ),
        grounding_model=_grounding_model(settings),
        guard_rules_version=default_ruleset().version,
        guard_threshold_hash=guard_threshold_hash(settings),
        retrieval_config_hash=hash_json(
            {
                "retrieval": retrieval_cfg.model_dump(),
                "rerank": rerank_cfg.model_dump(),
                "context": context_cfg.model_dump(),
                "refusal_min_score": min_score,
                "refusal_min_vector_similarity": min_similarity,
                "snippet_max_chars": settings.SNIPPET_MAX_CHARS,
                "on_uncited": settings.ON_UNCITED,
            }
        ),
        # The retry prompts and the output and context limits change what a model returns, so
        # changing one must not keep serving answers made under the old one (audit phase 7, F7).
        generation_hash=hash_json(
            {
                "retry_prompts": generator.retry_prompt_versions,
                "ollama_max_tokens": settings.OLLAMA_MAX_TOKENS,
                "ollama_num_ctx": settings.OLLAMA_NUM_CTX,
                "openrouter_max_tokens": settings.OPENROUTER_MAX_TOKENS,
            }
        ),
    )
    return AnswerCache(
        redis_client,
        session_factory,
        ctx,
        hmac_key=answer_cache_hmac_key(settings),
        ttl_seconds=settings.ANSWER_CACHE_TTL_SECONDS,
        max_keys=settings.ANSWER_CACHE_MAX_KEYS,
    )


def build_guards(
    settings: Settings,
    guard_llm: LLMProtocol | None = None,
    resilience: Resilience | None = None,
) -> tuple[ContextGuard, OutputGuard]:
    """Build the context guard and the output guard from settings (D-093, D-094).

    The grounding check is the NLI cross-encoder (``GROUNDING_CHECK=nli``, D-113) or the guard
    model (``llm``: GUARD_LLM_*, then JUDGE_*, then the main LLM, or ``guard_llm`` when given;
    the red-team harness injects a test double).
    """
    context_guard = ContextGuard(
        drop_threshold=settings.CONTEXT_INJECTION_DROP_THRESHOLD,
        flag_threshold=settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
    )
    grounding: GroundingLabeller | None = None
    if settings.GROUNDING_CHECK == "nli":
        grounding = NLIGroundingChecker(
            build_nli_scorer(settings),
            threshold=settings.GROUNDING_NLI_THRESHOLD,
            timeout_seconds=settings.GROUNDING_TIMEOUT_SECONDS,
        )
    elif settings.GROUNDING_CHECK == "llm":
        grounding = GroundingChecker(
            LLMClient(guard_llm or build_guard_llm(settings), resilience=resilience),
            timeout_seconds=settings.GROUNDING_TIMEOUT_SECONDS,
        )
    output_guard = OutputGuard(
        redactor=PresidioRedactor(
            entities=parse_csv(settings.OUTPUT_PII_ENTITIES),
            score_threshold=settings.PII_SCORE_THRESHOLD,
            allowlist=parse_csv(settings.PII_ALLOWLIST),
            spacy_model=settings.PII_SPACY_MODEL,
        ),
        always_redact=frozenset(parse_csv(settings.OUTPUT_PII_ALWAYS_REDACT)),
        pii_allowlist=parse_csv(settings.PII_ALLOWLIST),
        grounding=grounding,
        min_supported=settings.GROUNDING_MIN_SUPPORTED,
        overlap_max=settings.PROMPT_OVERLAP_MAX,
        fail_closed=settings.GUARD_FAIL_MODE == "closed",
        snippet_max_chars=settings.SNIPPET_MAX_CHARS,
        topic=OutputTopicCheck(threshold=settings.TOPIC_BLOCK_THRESHOLD),
    )
    return context_guard, output_guard


def build_rag_service(
    settings: Settings,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: EmbedderProtocol,
    reranker: RerankerProtocol,
    llm_client: LLMClient,
    overrides: dict[str, Any] | None = None,
    with_guards: bool = True,
    guard_llm: LLMProtocol | None = None,
    redis_client: Any | None = None,
) -> RagService:
    """Assemble the full question-answering pipeline from settings and ready components.

    Args:
        settings: Application settings.
        session_factory: Database session factory used by retrieval.
        embedder: Query/passage embedder.
        reranker: Reranker adapter.
        llm_client: The single LLM entry point (I7).
        overrides: Optional config overrides, see ``pipeline_configs``.
        with_guards: Attach the context and output guards (D-093, D-094). They are on by
            default and follow GUARD_ENABLED; only measurement scripts turn them off.
        guard_llm: Model for the grounding check; defaults to the one named in settings.
        redis_client: Redis for the answer cache. Only the API app passes it, and only when
            ``ANSWER_CACHE_ENABLED``; CLI, evaluation, red-team and compare runs leave it out,
            which keeps the cache off for them (D-153).
    """
    retrieval_cfg, rerank_cfg, context_cfg, min_score = pipeline_configs(settings, overrides)
    raw_min_sim = (overrides or {}).get(
        "refusal.min_vector_similarity", settings.REFUSAL_MIN_VECTOR_SIMILARITY
    )
    min_similarity = None if raw_min_sim is None else float(raw_min_sim)
    hybrid = HybridRetriever(session_factory, embedder, config=retrieval_cfg)
    retriever = Retriever(hybrid, RerankStage(reranker, config=rerank_cfg))
    generator = Generator(
        llm_client,
        prompt_version=settings.ANSWER_PROMPT_VERSION or None,  # None: the registry (D-134)
        on_uncited=settings.ON_UNCITED,
        snippet_max_chars=settings.SNIPPET_MAX_CHARS,
    )
    catalog = CatalogLister(session_factory)
    context_guard, output_guard = (
        build_guards(settings, guard_llm, llm_client.resilience)
        if with_guards and settings.GUARD_ENABLED
        else (None, None)
    )
    answer_cache = (
        build_answer_cache(
            settings,
            redis_client,
            session_factory,
            generator=generator,
            llm_client=llm_client,
            embedder=embedder,
            reranker=reranker,
            retrieval_cfg=retrieval_cfg,
            rerank_cfg=rerank_cfg,
            context_cfg=context_cfg,
            min_score=min_score,
            min_similarity=min_similarity,
        )
        if settings.ANSWER_CACHE_ENABLED and redis_client is not None
        else None
    )
    return RagService(
        answer_cache=answer_cache,
        retriever=retriever,
        assembler=ContextAssembler(config=context_cfg),
        generator=generator,
        refusal_min_score=min_score,
        refusal_min_vector_similarity=min_similarity,
        stream_mode=settings.STREAM_MODE,
        catalog=catalog,
        summarizer=DocumentSummarizer(
            session_factory, budget_tokens=int(settings.SUMMARY_BUDGET_TOKENS)
        ),
        multipart=MultiPartRoute(
            retriever,
            catalog,
            Generator(
                llm_client,
                prompt_name="answer_multi",
                on_uncited=settings.ON_UNCITED,
                snippet_max_chars=settings.SNIPPET_MAX_CHARS,
            ),
            max_parts=settings.MULTIPART_MAX_PARTS,
            chunks_per_part=settings.MULTIPART_CHUNKS_PER_PART,
            min_vector_similarity=min_similarity,
        ),
        context_guard=context_guard,
        output_guard=output_guard,
        summary_generator=Generator(
            llm_client,
            prompt_name="summarize",
            on_uncited=settings.ON_UNCITED,
            snippet_max_chars=settings.SNIPPET_MAX_CHARS,
        ),
    )
