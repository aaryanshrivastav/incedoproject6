"""One place that wires settings into a RagService (audit E8).

The API, `kb ask`, `kb eval run` and the ablation script all need the same pipeline:
hybrid retrieval -> rerank -> context assembly -> cited generation. They used to assemble it by
hand and drifted (for example `kb ask` ignored every RETRIEVAL_* setting). Everything now goes
through ``build_rag_service`` and ``pipeline_configs``.
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.config import Settings
from kb.domain.protocols import EmbedderProtocol, RerankerProtocol
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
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


def build_rag_service(
    settings: Settings,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: EmbedderProtocol,
    reranker: RerankerProtocol,
    llm_client: LLMClient,
    overrides: dict[str, Any] | None = None,
) -> RagService:
    """Assemble the full question-answering pipeline from settings and ready components.

    Args:
        settings: Application settings.
        session_factory: Database session factory used by retrieval.
        embedder: Query/passage embedder.
        reranker: Reranker adapter.
        llm_client: The single LLM entry point (I7).
        overrides: Optional config overrides, see ``pipeline_configs``.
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
        prompt_version=settings.ANSWER_PROMPT_VERSION,
        on_uncited=settings.ON_UNCITED,
        snippet_max_chars=settings.SNIPPET_MAX_CHARS,
    )
    catalog = CatalogLister(session_factory)
    return RagService(
        retriever=retriever,
        assembler=ContextAssembler(config=context_cfg),
        generator=generator,
        refusal_min_score=min_score,
        refusal_min_vector_similarity=min_similarity,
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
                prompt_version="1.0.0",
                on_uncited=settings.ON_UNCITED,
                snippet_max_chars=settings.SNIPPET_MAX_CHARS,
            ),
            max_parts=settings.MULTIPART_MAX_PARTS,
            chunks_per_part=settings.MULTIPART_CHUNKS_PER_PART,
            min_vector_similarity=min_similarity,
        ),
        summary_generator=Generator(
            llm_client,
            prompt_name="summarize",
            prompt_version="1.0.0",
            on_uncited=settings.ON_UNCITED,
            snippet_max_chars=settings.SNIPPET_MAX_CHARS,
        ),
    )
