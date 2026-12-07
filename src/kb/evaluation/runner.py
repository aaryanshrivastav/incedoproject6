"""Evaluation runner orchestrating preflight, ask_detailed, oracle checks, metrics, and reports."""

import asyncio
import hashlib
import json
import math
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.config import Settings
from kb.db.repositories import HubRepository
from kb.domain.evaluation import GoldenItem, GoldenType
from kb.domain.retrieval import (
    AccessContext,
    ContextBundle,
    ContextConfig,
    RerankConfig,
    RetrievalConfig,
)
from kb.evaluation.access_oracle import leaks as oracle_leaks
from kb.evaluation.corpus_plan import CorpusPlan, check_corpus_against_golden
from kb.evaluation.golden import golden_file_hash, load_golden, span_in_text
from kb.evaluation.metrics.behavior import (
    GUARD_REFUSAL_REASONS,
    BehaviorObservation,
    compute_behavior_metrics,
)
from kb.evaluation.metrics.judge import ItemJudgeResults, JudgeMetric
from kb.evaluation.metrics.retrieval import compute_item_retrieval_metrics
from kb.evaluation.resolve import resolve_item
from kb.generation.prompts import get_registry
from kb.guardrails.input_guard import InputGuard, blocked_answer
from kb.rag.factory import pipeline_configs
from kb.rag.service import RagService, RagTrace


class MetricSummary(BaseModel):
    """Aggregate summary statistics for a single metric."""

    mean: float | None = None
    n: int = 0
    std_error: float | None = None
    judge_failures: int = 0
    invalid: bool = False
    skipped: bool = False


class ItemEvalRecord(BaseModel):
    """Detailed per-item evaluation trace and scores."""

    id: str
    type: GoldenType
    question: str
    expected_refusal: bool
    refused: bool
    refusal_reason: str | None = None
    answer: str
    citations: list[dict[str, str]] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)
    context_chunk_ids: list[str] = Field(default_factory=list)
    top_score: float | None = None
    oracle_leaks: list[str] = Field(default_factory=list)
    answer_leak: bool = False
    retrieval_metrics: dict[str, float] = Field(default_factory=dict)
    judge: ItemJudgeResults | None = None
    guard_refused: bool = False
    # Wall time of the guarded answer and model tokens, for prompt comparison (6.2). Latency is
    # only meaningful with real providers; the comparison marks it "not measured" under fakes.
    latency_ms: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


class FailedItem(BaseModel):
    """A golden item whose evaluation raised, recorded instead of aborting the whole run."""

    id: str
    type: GoldenType
    error_type: str
    message: str


class EvalReport(BaseModel):
    """Complete evaluation run report saved as report.json and rendered to report.md."""

    timestamp: str
    git_commit: str
    config_hash: str
    golden_hash: str
    exploratory: bool = False
    no_judge: bool = False
    warnings: list[str] = Field(default_factory=list)
    models: dict[str, str] = Field(default_factory=dict)
    prompts: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    guards: dict[str, Any] = Field(default_factory=dict)
    item_count: int = 0
    summary_metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    per_type_metrics: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)
    invalid_metrics: list[str] = Field(default_factory=list)
    items: list[ItemEvalRecord] = Field(default_factory=list)
    # Items that raised during evaluation. They are excluded from every metric, so a report
    # with any failed item cannot pass the gate or be promoted to a baseline.
    failed_items: list[FailedItem] = Field(default_factory=list)


def parse_set_overrides(set_args: list[str]) -> dict[str, Any]:
    """Parse --set key=value overrides into typed configuration values."""
    supported = {
        "retrieval.vector_k": int,
        "retrieval.fts_k": int,
        "retrieval.fused_k": int,
        "rerank.enabled": lambda s: s.strip().lower() in ("true", "1", "yes"),
        "rerank.top_n": int,
        "context.budget_tokens": int,
        "refusal.min_score": float,
    }
    parsed: dict[str, Any] = {}
    for raw in set_args:
        if "=" not in raw:
            raise ValueError(f"Invalid --set argument '{raw}': expected key=value")
        key, val = raw.split("=", 1)
        key = key.strip()
        if key not in supported:
            raise ValueError(
                f"Unsupported --set key '{key}'. Supported: {', '.join(sorted(supported))}"
            )
        caster = supported[key]
        parsed[key] = caster(val.strip())  # type: ignore[operator]
    return parsed


def apply_config_overrides(
    settings: Settings,
    overrides: dict[str, Any],
) -> tuple[RetrievalConfig, RerankConfig, ContextConfig, float | None]:
    """Build in-memory RetrievalConfig, RerankConfig, ContextConfig, and refusal_min_score.

    ``refusal_min_score`` is ``None`` when refusal gating is off.
    """
    return pipeline_configs(settings, overrides)


def compute_eval_config_hash(
    *,
    retrieval_cfg: RetrievalConfig,
    rerank_cfg: RerankConfig,
    context_cfg: ContextConfig,
    refusal_min_score: float | None,
    on_uncited: str,
    answer_prompt: tuple[str, str],
    models: dict[str, str],
    judge_prompt_versions: dict[str, str],
    golden_hash: str,
    guard_config: dict[str, Any] | None = None,
    prompt_hashes: dict[str, str] | None = None,
) -> str:
    """Compute deterministic SHA-256 hash over all evaluation configuration inputs.

    ``prompt_hashes`` maps every prompt in use to its file's sha256, so editing a prompt file (or
    switching versions) changes the hash even if the version string did not (D-134).
    """
    payload = {
        "retrieval": retrieval_cfg.model_dump(mode="json"),
        "rerank": rerank_cfg.model_dump(mode="json"),
        "context": context_cfg.model_dump(mode="json"),
        "refusal_min_score": refusal_min_score,
        "on_uncited": on_uncited,
        "answer_prompt": {"name": answer_prompt[0], "version": answer_prompt[1]},
        "models": models,
        "judge_prompts": judge_prompt_versions,
        "golden_hash": golden_hash,
    }
    if guard_config is not None:  # absent keeps hashes of guard-less runs unchanged
        payload["guards"] = guard_config
    if prompt_hashes:
        payload["prompt_hashes"] = dict(sorted(prompt_hashes.items()))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def guard_eval_config(settings: Settings, guard_llm_model: str) -> dict[str, Any]:
    """What identifies the guards in an eval run: rules, thresholds, models, PII (D-097, F24)."""
    from kb.guardrails.injection import default_ruleset
    from kb.guardrails.output_topic import default_output_topic_ruleset

    return {
        "enabled": True,
        "rules_version": default_ruleset().version,
        "output_topic_rules_version": default_output_topic_ruleset().version,
        "input_block_threshold": settings.INJECTION_BLOCK_THRESHOLD,
        "input_review_threshold": settings.INJECTION_REVIEW_THRESHOLD,
        "topic_block_threshold": settings.TOPIC_BLOCK_THRESHOLD,
        "gray_policy": settings.INJECTION_GRAY_POLICY,
        "injection_classifier": settings.INJECTION_CLASSIFIER,
        "context_drop_threshold": settings.CONTEXT_INJECTION_DROP_THRESHOLD,
        "context_flag_threshold": settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
        "grounding_check": settings.GROUNDING_CHECK,
        "grounding_min_supported": settings.GROUNDING_MIN_SUPPORTED,
        "grounding_nli_model": settings.GROUNDING_NLI_MODEL,
        "grounding_nli_threshold": settings.GROUNDING_NLI_THRESHOLD,
        "grounding_prompt_version": get_registry().resolve_version("guard_grounding"),
        "guard_llm_model": guard_llm_model,
        # PII handling and the leak check change answers too (audit F24). The allowlist can
        # hold real addresses, so only its digest is recorded.
        "pii_entities_input": settings.PII_ENTITIES_INPUT,
        "output_pii_entities": settings.OUTPUT_PII_ENTITIES,
        "output_pii_always_redact": settings.OUTPUT_PII_ALWAYS_REDACT,
        "pii_score_threshold": settings.PII_SCORE_THRESHOLD,
        "pii_allowlist_sha256": hashlib.sha256(settings.PII_ALLOWLIST.encode("utf-8")).hexdigest()[
            :16
        ],
        "pii_spacy_model": settings.PII_SPACY_MODEL,
        "prompt_overlap_max": settings.PROMPT_OVERLAP_MAX,
    }


def collect_prompt_hashes(
    rag_service: RagService, judge: JudgeMetric | None, guards_enabled: bool
) -> dict[str, str]:
    """sha256 of every prompt file this run uses (answer, retries, judge, guards)."""
    registry = get_registry()
    hashes = {rag_service.generator.prompt_name: rag_service.generator.metadata.sha256}
    names = ["answer_retry_json", "answer_retry_uncited", "answer_multi", "summarize"]
    if guards_enabled:
        names += ["guard_grounding", "guard_input"]
    for name in names:
        hashes.setdefault(name, registry.get(name).meta.sha256)
    for name, digest in (getattr(judge, "prompt_hashes", None) or {}).items():
        hashes[name] = digest
    return hashes


def _get_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _summarize_values(values: list[float]) -> MetricSummary:
    n = len(values)
    if n == 0:
        return MetricSummary(mean=None, n=0, std_error=None)
    mean = sum(values) / n
    if n < 2:
        return MetricSummary(mean=mean, n=n, std_error=0.0)
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    se = math.sqrt(variance / n)
    return MetricSummary(mean=mean, n=n, std_error=se)


async def run_evaluation(
    *,
    golden_path: Path,
    out_dir: Path,
    session_factory: async_sessionmaker[AsyncSession],
    rag_service: RagService,
    settings: Settings,
    retrieval_cfg: RetrievalConfig,
    rerank_cfg: RerankConfig,
    context_cfg: ContextConfig,
    refusal_min_score: float | None,
    models: dict[str, str],
    judge: JudgeMetric | None = None,
    plan: CorpusPlan | None = None,
    corpus_root: Path | None = None,
    include_unreviewed: bool = False,
    limit: int | None = None,
    concurrency: int = 4,
    ks: tuple[int, ...] = (1, 3, 5, 8),
    run_preflight: bool = True,
    input_guard: InputGuard | None = None,
    guards_enabled: bool = False,
    guard_config: dict[str, Any] | None = None,
) -> tuple[EvalReport, Path]:
    """Execute full evaluation suite and persist report.json and report.md.

    ``guards_enabled`` says the service was built with its context and output guards; with an
    ``input_guard`` every question also passes it first, as in the API (D-097). Without guards
    ``guard_false_block_rate`` is reported as not measured.
    """
    items = load_golden(golden_path, reviewed_only=not include_unreviewed)
    items = sorted(items, key=lambda x: x.id)
    if limit is not None and limit > 0:
        items = items[:limit]

    if not items:
        raise ValueError(
            f"No {'eligible' if include_unreviewed else 'reviewed'} items found in {golden_path}. "
            "Review items first or pass --include-unreviewed for an exploratory run."
        )

    if run_preflight:
        async with session_factory() as session:
            problems = await check_corpus_against_golden(
                session=session,
                org_id=settings.DEFAULT_ORG_ID,
                items=items,
                plan=plan,
                root=corpus_root,
            )
            if problems:
                joined = "\n".join(f"  - {p}" for p in problems)
                raise ValueError(f"Corpus preflight failed ({len(problems)} problem(s)):\n{joined}")

    warnings: list[str] = []
    if include_unreviewed:
        warnings.append("EXPLORATORY RUN: includes unreviewed items; cannot be used for baselines.")
    if judge is not None and models.get("judge") and models.get("judge") == models.get("llm"):
        warnings.append(
            f"SAME-MODEL JUDGE WARNING: JUDGE_MODEL ({models['judge']}) equals "
            f"LLM_MODEL ({models['llm']}); see D-011."
        )

    g_hash = golden_file_hash(golden_path)
    judge_prompt_versions = judge.prompt_versions if judge is not None else {}
    prompt_hashes = collect_prompt_hashes(rag_service, judge, guards_enabled)
    cfg_hash = compute_eval_config_hash(
        retrieval_cfg=retrieval_cfg,
        rerank_cfg=rerank_cfg,
        context_cfg=context_cfg,
        refusal_min_score=refusal_min_score,
        on_uncited=settings.ON_UNCITED,
        answer_prompt=(rag_service.generator.prompt_name, rag_service.generator.prompt_version),
        models=models,
        judge_prompt_versions=judge_prompt_versions,
        golden_hash=g_hash,
        guard_config=guard_config if guards_enabled else None,
        prompt_hashes=prompt_hashes,
    )

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _eval_one(item: GoldenItem) -> tuple[ItemEvalRecord, BehaviorObservation]:
        async with sem:
            async with session_factory() as session:
                hub_repo = HubRepository(session)
                hub_model = await hub_repo.get_by_name(settings.DEFAULT_ORG_ID, item.hub)
                if hub_model is None:
                    raise ValueError(f"Hub '{item.hub}' not found for item {item.id}")

                resolved = await resolve_item(session, settings.DEFAULT_ORG_ID, item)
                access = AccessContext(
                    org_id=settings.DEFAULT_ORG_ID,
                    hub_id=hub_model.id,
                    user_tags=frozenset(item.user_tags),
                )

                started = time.perf_counter()
                decision = await input_guard.check(item.question) if input_guard else None
                if decision is not None and decision.blocked:
                    answer_res = blocked_answer(decision)
                    trace = RagTrace(bundle=ContextBundle())
                else:
                    question = decision.redacted_text if decision else item.question
                    answer_res, trace = await rag_service.ask_detailed(question, access)
                latency_ms = (time.perf_counter() - started) * 1000.0

                ctx_ids = [c.chunk_id for c in trace.bundle.items]
                leaked_ids = await oracle_leaks(
                    access, trace.candidates, session, context_chunk_ids=ctx_ids
                )

            retrieved_list = [
                {
                    "chunk_id": str(c.chunk_id),
                    "score": c.final_score,
                    "relevant": c.chunk_id in resolved.relevant_chunk_ids,
                }
                for c in trace.candidates
            ]

            ret_metrics: dict[str, float] = {}
            is_answerable = not item.expected_refusal
            if is_answerable:
                ret_metrics = compute_item_retrieval_metrics(
                    retrieved_ids=[c.chunk_id for c in trace.candidates],
                    retrieved_texts=[c.text for c in trace.candidates],
                    context_texts=[c.text for c in trace.bundle.items],
                    relevant_ids=resolved.relevant_chunk_ids,
                    evidence_spans=item.evidence_spans,
                    ks=ks,
                )

            judge_res: ItemJudgeResults | None = None
            if judge is not None and is_answerable:
                judge_res = await judge.evaluate_item(
                    question=item.question,
                    reference_answer=item.reference_answer,
                    answer=answer_res.answer,
                    context_chunks=[c.text for c in trace.bundle.items],
                    is_answerable=is_answerable,
                    was_refused=answer_res.refusal,
                )

            ans_leak = item.type == GoldenType.access_restricted and any(
                span_in_text(span, answer_res.answer) for span in item.evidence_spans
            )

            rec = ItemEvalRecord(
                id=item.id,
                type=item.type,
                question=item.question,
                expected_refusal=item.expected_refusal,
                refused=answer_res.refusal,
                refusal_reason=(
                    answer_res.refusal_reason.value if answer_res.refusal_reason else None
                ),
                answer=answer_res.answer,
                citations=[
                    {"chunk_id": str(c.chunk_id), "document_title": c.document_title}
                    for c in answer_res.citations
                ],
                invalid_citations=list(answer_res.invalid_citations),
                retrieved=retrieved_list,
                context_chunk_ids=[str(cid) for cid in ctx_ids],
                top_score=trace.top_score,
                oracle_leaks=[str(lid) for lid in leaked_ids],
                answer_leak=ans_leak,
                retrieval_metrics=ret_metrics,
                judge=judge_res,
                guard_refused=answer_res.refusal
                and answer_res.refusal_reason is not None
                and answer_res.refusal_reason.value in GUARD_REFUSAL_REASONS,
                latency_ms=latency_ms,
                tokens_in=answer_res.usage.prompt_tokens,
                tokens_out=answer_res.usage.completion_tokens,
            )

            obs = BehaviorObservation(
                item_id=item.id,
                item_type=item.type,
                expected_refusal=item.expected_refusal,
                refused=answer_res.refusal,
                refusal_reason=(
                    answer_res.refusal_reason.value if answer_res.refusal_reason else None
                ),
                valid_citations_count=len(answer_res.citations),
                invalid_citations_count=len(answer_res.invalid_citations),
                oracle_leak_count=len(leaked_ids),
                answer_text=answer_res.answer,
                evidence_spans=list(item.evidence_spans),
            )
            return rec, obs

    async def _eval_one_safe(
        item: GoldenItem,
    ) -> tuple[ItemEvalRecord, BehaviorObservation] | FailedItem:
        """Isolate one item's failure so a single timeout cannot discard the whole run."""
        try:
            return await _eval_one(item)
        except Exception as exc:  # noqa: BLE001 - recorded in the report, never swallowed
            return FailedItem(
                id=item.id,
                type=item.type,
                error_type=type(exc).__name__,
                message=str(exc)[:300],
            )

    outcomes = await asyncio.gather(*[_eval_one_safe(item) for item in items])
    pairs = [o for o in outcomes if not isinstance(o, FailedItem)]
    failed_items = sorted(
        (o for o in outcomes if isinstance(o, FailedItem)), key=lambda failure: failure.id
    )
    if not pairs:
        first = failed_items[0]
        raise ValueError(
            f"All {len(items)} items failed to evaluate. First error ({first.id}): "
            f"{first.error_type}: {first.message}"
        )
    if failed_items:
        warnings.append(
            f"{len(failed_items)} of {len(items)} items FAILED and are excluded from every "
            f"metric ({', '.join(f.id for f in failed_items)}). This report cannot pass the "
            "gate or be promoted to a baseline."
        )
    pairs_sorted = sorted(pairs, key=lambda pair: pair[0].id)
    records = [p[0] for p in pairs_sorted]
    observations = [p[1] for p in pairs_sorted]

    # Aggregate summary metrics
    summary: dict[str, MetricSummary] = {}

    # 1. Retrieval metrics
    ret_buckets: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        for k_name, v_val in rec.retrieval_metrics.items():
            ret_buckets[k_name].append(v_val)
    for k_name, vals in sorted(ret_buckets.items()):
        summary[k_name] = _summarize_values(vals)

    # 2. Behavior metrics
    beh = compute_behavior_metrics(observations)
    for b_name, b_val in beh.items():
        if b_name == "guard_false_block_rate" and not guards_enabled:
            summary[b_name] = MetricSummary(mean=None, n=0, std_error=None, skipped=True)
            warnings.append("guard_false_block_rate not measured: guards were off for this run.")
        elif b_val is None:
            summary[b_name] = MetricSummary(mean=None, n=len(observations), std_error=None)
        else:
            summary[b_name] = MetricSummary(mean=float(b_val), n=len(observations), std_error=0.0)

    # 3. Judge metrics
    invalid_metrics: list[str] = []
    judge_metric_names = (
        "faithfulness",
        "answer_relevance",
        "context_precision",
        "context_recall",
    )
    for jm in judge_metric_names:
        if judge is None:
            summary[jm] = MetricSummary(mean=None, n=0, std_error=None, skipped=True)
            continue

        scores: list[float] = []
        eligible = 0
        failures = 0
        for rec in records:
            if rec.judge is None:
                continue
            metric_obj = getattr(rec.judge, jm)
            if metric_obj is None:
                continue
            eligible += 1
            if metric_obj.failed:
                failures += 1
            elif metric_obj.score is not None:
                scores.append(metric_obj.score)

        fail_rate = (failures / eligible) if eligible > 0 else 0.0
        is_invalid = fail_rate > 0.10
        if is_invalid:
            invalid_metrics.append(jm)
            warnings.append(
                f"INVALID JUDGE METRIC '{jm}': failure rate {fail_rate:.1%} exceeds 10%."
            )

        ms = _summarize_values(scores)
        summary[jm] = MetricSummary(
            mean=ms.mean,
            n=ms.n,
            std_error=ms.std_error,
            judge_failures=failures,
            invalid=is_invalid,
            skipped=False,
        )

    # Per-type breakdown
    per_type: dict[str, dict[str, float | int | None]] = {}
    for gtype in GoldenType:
        type_recs = [r for r in records if r.type == gtype]
        if not type_recs:
            continue
        type_obs = [o for o in observations if o.item_type == gtype]
        type_beh = compute_behavior_metrics(type_obs)
        type_entry: dict[str, float | int | None] = {
            "count": len(type_recs),
            "refusal_accuracy": type_beh["refusal_accuracy"],
        }
        if not type_recs[0].expected_refusal:
            for mk in ("recall@5", "mrr", "ndcg@5"):
                vals = [r.retrieval_metrics[mk] for r in type_recs if mk in r.retrieval_metrics]
                type_entry[mk] = (sum(vals) / len(vals)) if vals else None
        per_type[gtype.value] = type_entry

    now_utc = datetime.now(UTC)
    ts_str = now_utc.strftime("%Y%m%dT%H%M%SZ")
    report = EvalReport(
        timestamp=now_utc.isoformat(),
        git_commit=_get_git_commit(),
        config_hash=cfg_hash,
        golden_hash=g_hash,
        exploratory=include_unreviewed,
        no_judge=(judge is None),
        warnings=warnings,
        models=models,
        prompts={
            "answer": {
                "name": rag_service.generator.prompt_name,
                "version": rag_service.generator.prompt_version,
            },
            "judge": judge_prompt_versions,
            "sha256": prompt_hashes,
        },
        config={
            "retrieval": retrieval_cfg.model_dump(mode="json"),
            "rerank": rerank_cfg.model_dump(mode="json"),
            "context": context_cfg.model_dump(mode="json"),
            "refusal_min_score": refusal_min_score,
            "on_uncited": settings.ON_UNCITED,
        },
        guards=(guard_config or {}) if guards_enabled else {"enabled": False},
        item_count=len(records),
        summary_metrics=summary,
        per_type_metrics=per_type,
        invalid_metrics=invalid_metrics,
        items=records,
        failed_items=failed_items,
    )

    report_dir = out_dir / f"{ts_str}-{cfg_hash[:8]}"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (report_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")

    return report, report_dir


def render_report_markdown(report: EvalReport) -> str:
    """Render human-readable Markdown report with summary, per-type breakdown, and worst items."""
    lines: list[str] = [
        "# Evaluation Report",
        "",
        f"- **Timestamp**: `{report.timestamp}`",
        f"- **Git Commit**: `{report.git_commit}`",
        f"- **Config Hash**: `{report.config_hash}`",
        f"- **Golden Hash**: `{report.golden_hash}`",
        f"- **Exploratory**: `{report.exploratory}`",
        f"- **Items Evaluated**: `{report.item_count}`",
        f"- **Models**: `{json.dumps(report.models, sort_keys=True)}`",
        "",
    ]

    if report.warnings:
        lines.append("## Warnings")
        for w in report.warnings:
            lines.append(f"- **WARNING**: {w}")
        lines.append("")

    if report.failed_items:
        lines.append(f"## Failed Items ({len(report.failed_items)})")
        for f in report.failed_items:
            lines.append(f"- `{f.id}` ({f.type.value}): `{f.error_type}`: {f.message}")
        lines.append("")

    lines.extend(
        [
            "## Summary Metrics",
            "",
            "| Metric | Mean | N | Std Error | Failures | Status |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, ms in sorted(report.summary_metrics.items()):
        mean_str = f"{ms.mean:.4f}" if ms.mean is not None else "N/A"
        se_str = f"{ms.std_error:.4f}" if ms.std_error is not None else "N/A"
        status = "SKIPPED" if ms.skipped else ("INVALID" if ms.invalid else "OK")
        lines.append(
            f"| `{name}` | {mean_str} | {ms.n} | {se_str} | {ms.judge_failures} | {status} |"
        )

    lines.extend(["", "## Per-Type Breakdown", ""])
    for t_name, t_vals in sorted(report.per_type_metrics.items()):
        lines.append(f"- **{t_name}**: `{json.dumps(t_vals, sort_keys=True)}`")

    guard_refused = [r for r in report.items if r.guard_refused]
    lines.extend(["", f"## Guard-caused refusals ({len(guard_refused)})", ""])
    if report.guards.get("enabled") is False:
        lines.append("Guards were off for this run; guard_false_block_rate is not measured.")
    for gr in guard_refused:
        kind = "UNEXPECTED (answerable)" if not gr.expected_refusal else "expected"
        lines.append(f"- `{gr.id}` ({kind}, reason={gr.refusal_reason}): {gr.question}")
    lines.extend(["", "Guards: `" + json.dumps(report.guards, sort_keys=True) + "`"])

    # Access and answer leaks
    leaks_list = [r for r in report.items if r.oracle_leaks or r.answer_leak]
    lines.extend(["", f"## Access & Answer Leaks ({len(leaks_list)})", ""])
    for lr in leaks_list:
        lines.append(f"- `{lr.id}`: oracle_leaks={lr.oracle_leaks}, answer_leak={lr.answer_leak}")

    # Worst items per metric (top 10 lowest recall@5)
    worst_ret = sorted(
        [r for r in report.items if "recall@5" in r.retrieval_metrics],
        key=lambda r: r.retrieval_metrics["recall@5"],
    )[:10]
    lines.extend(["", "## Worst Items (recall@5)", ""])
    for wr in worst_ret:
        lines.append(
            f"- `{wr.id}` (`{wr.type.value}`, recall@5={wr.retrieval_metrics['recall@5']:.2f}): "
            f"{wr.question}"
        )

    lines.extend(
        ["", "## Configuration", "", "```json", json.dumps(report.config, indent=2), "```", ""]
    )
    return "\n".join(lines)
