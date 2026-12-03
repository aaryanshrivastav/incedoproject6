"""One shared pipeline factory for API, `kb ask`, `kb eval run` (audit E8, M12)."""

from kb.config import Settings
from kb.db.session import create_engine, create_session_factory
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.rag.factory import build_rag_service, pipeline_configs


def _settings(**kw: object) -> Settings:
    return Settings(  # type: ignore[arg-type]
        RETRIEVAL_VECTOR_K=11,
        RETRIEVAL_FTS_K=12,
        RETRIEVAL_FUSED_K=13,
        RETRIEVAL_RRF_K=7,
        RERANK_TOP_N=5,
        CONTEXT_BUDGET_TOKENS=999,
        REFUSAL_MIN_SCORE=0.25,
        **kw,
    )


def test_pipeline_configs_come_from_settings() -> None:
    ret, rerank, ctx, min_score = pipeline_configs(_settings())

    assert (ret.vector_k, ret.fts_k, ret.fused_k, ret.rrf_k) == (11, 12, 13, 7)
    assert rerank.top_n == 5
    assert ctx.budget_tokens == 999
    assert min_score == 0.25


def test_overrides_win_over_settings() -> None:
    ret, rerank, ctx, min_score = pipeline_configs(
        _settings(),
        {
            "retrieval.vector_k": 3,
            "rerank.enabled": False,
            "context.budget_tokens": 50,
            "refusal.min_score": 0.9,
        },
    )

    assert ret.vector_k == 3 and ret.fts_k == 12
    assert rerank.enabled is False
    assert ctx.budget_tokens == 50
    assert min_score == 0.9


def test_build_rag_service_applies_retrieval_settings_to_the_retriever() -> None:
    """Regression for M12: `kb ask` used to ignore every RETRIEVAL_* setting."""
    engine = create_engine("postgresql+psycopg://kb:kb@localhost:5433/kb")
    service = build_rag_service(
        _settings(),
        session_factory=create_session_factory(engine),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm_client=LLMClient(FakeLLM()),
        overrides={"rerank.enabled": False},
    )

    hybrid_cfg = service.retriever.hybrid_retriever.config
    assert (hybrid_cfg.vector_k, hybrid_cfg.fts_k, hybrid_cfg.fused_k) == (11, 12, 13)
    assert hybrid_cfg.rrf_k == 7
    assert service.retriever.rerank_stage.config.enabled is False
    assert service.refusal_min_score == 0.25


def test_unset_threshold_reaches_the_service_as_none() -> None:
    """Gating off stays None all the way to RagService; it is not turned into 0.0."""
    settings = Settings(RETRIEVAL_VECTOR_K=11, REFUSAL_MIN_SCORE=None)  # type: ignore[arg-type]

    assert pipeline_configs(settings)[3] is None
    assert pipeline_configs(settings, {"refusal.min_score": -1.0})[3] == -1.0


def test_session_factory_options_are_set_in_one_place() -> None:
    engine = create_engine("postgresql+psycopg://kb:kb@localhost:5433/kb")
    factory = create_session_factory(engine)

    assert factory.kw["expire_on_commit"] is False
    assert factory.kw["autoflush"] is False
