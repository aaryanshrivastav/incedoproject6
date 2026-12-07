"""Build the pipeline from Settings and run one evaluation (shared by `kb eval run` and compare).

``kb eval run`` and ``kb prompts compare`` must build the system identically, so the construction
lives here once. ``prompts`` are in-memory ``NAME -> VERSION`` overrides applied only while this
run builds and executes (D-134); nothing is written to configuration.
"""

from pathlib import Path
from typing import Any

from kb.config import Settings
from kb.db.session import get_session_factory
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.evaluation.corpus_plan import load_corpus_plan
from kb.evaluation.metrics.judge import NativeJudgeEvaluator
from kb.evaluation.runner import (
    EvalReport,
    apply_config_overrides,
    guard_eval_config,
    run_evaluation,
)
from kb.generation.prompts import prompt_overrides
from kb.guardrails.input_guard import build_input_guard
from kb.llm.client import LLMClient
from kb.llm.factory import (
    build_embedder,
    build_guard_llm,
    build_judge,
    build_llm,
    build_reranker,
)
from kb.rag.factory import build_rag_service


async def execute_eval(
    settings: Settings,
    *,
    golden: Path,
    out: Path,
    set_overrides: dict[str, Any] | None = None,
    prompts: dict[str, str] | None = None,
    include_unreviewed: bool = False,
    no_judge: bool = False,
    limit: int | None = None,
    concurrency: int = 4,
    ks: tuple[int, ...] = (1, 3, 5, 8),
    plan: Path | None = None,
    root: Path = Path("data/raw/sample"),
    guards: bool = True,
    llm: LLMProtocol | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    judge_llm: LLMProtocol | None = None,
) -> tuple[EvalReport, Path]:
    """Build the pipeline (optionally with prompt overrides) and run the golden-set evaluation.

    Args:
        settings: Application settings.
        golden, out, include_unreviewed, no_judge, limit, concurrency, ks, plan, root, guards:
            as for ``kb eval run``.
        set_overrides: parsed ``--set`` retrieval/rerank/context overrides.
        prompts: ``NAME -> VERSION`` overrides for this run only.
        llm, embedder, reranker, judge_llm: providers to use instead of the configured ones
            (tests inject fakes).

    Returns:
        The report and its directory.

    Raises:
        ConfigError: a configured provider is not available.
        ValueError: the golden set or corpus preflight fails (see ``run_evaluation``).
    """
    overrides = set_overrides or {}
    settings = settings.without_caches()  # a cache would hide the change under test (D-153)
    ret_cfg, rerank_cfg, ctx_cfg, min_score = apply_config_overrides(settings, overrides)
    emb = embedder if embedder is not None else build_embedder(settings)
    rer = reranker if reranker is not None else build_reranker(settings)
    gen_llm = llm if llm is not None else build_llm(settings)
    judge_model_llm = None
    if not no_judge:
        judge_model_llm = judge_llm if judge_llm is not None else build_judge(settings)

    session_factory = get_session_factory()
    with prompt_overrides(prompts or {}):
        rag_service = build_rag_service(
            settings,
            session_factory=session_factory,
            embedder=emb,
            reranker=rer,
            llm_client=LLMClient(gen_llm),
            overrides=overrides,
            with_guards=guards,
        )
        input_guard = None
        guard_config = None
        if guards:
            input_guard = build_input_guard(settings)
            guard_llm = build_guard_llm(settings)
            guard_config = guard_eval_config(
                settings, str(getattr(guard_llm, "model_name", type(guard_llm).__name__))
            )
        judge_eval = (
            NativeJudgeEvaluator(LLMClient(judge_model_llm))
            if judge_model_llm is not None
            else None
        )
        loaded_plan = load_corpus_plan(plan) if plan is not None and plan.exists() else None
        models = {
            "llm": getattr(gen_llm, "model_name", settings.LLM_MODEL or settings.LLM_PROVIDER),
            "embedder": getattr(emb, "model_name", settings.EMBEDDING_MODEL),
            "reranker": settings.RERANKER_MODEL or settings.RERANKER_PROVIDER,
            "judge": (
                getattr(
                    judge_model_llm, "model_name", settings.JUDGE_MODEL or settings.JUDGE_PROVIDER
                )
                if judge_model_llm is not None
                else "none"
            ),
        }
        return await run_evaluation(
            golden_path=golden,
            out_dir=out,
            session_factory=session_factory,
            rag_service=rag_service,
            settings=settings,
            retrieval_cfg=ret_cfg,
            rerank_cfg=rerank_cfg,
            context_cfg=ctx_cfg,
            refusal_min_score=min_score,
            models=models,
            judge=judge_eval,
            plan=loaded_plan,
            corpus_root=root,
            include_unreviewed=include_unreviewed,
            limit=limit,
            concurrency=concurrency,
            ks=ks,
            input_guard=input_guard,
            guards_enabled=guards,
            guard_config=guard_config,
        )
