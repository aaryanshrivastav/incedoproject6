"""Prompt comparison: paired deltas, bootstrap intervals and the promotable verdict (D-135).

Two prompt versions of one name are run on the same reviewed golden set with the same models and
retrieval configuration (``kb prompts compare``). This module holds the pure part: it turns the
eval reports of both sides into per-metric paired deltas with a seeded paired bootstrap 95%
interval, checks every promotion condition, and renders ``report.json`` and ``report.md``. The
verdict is "promotable" only when each condition passes; the report states each one.
"""

import json
import math
import random
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from kb.evaluation.runner import EvalReport, ItemEvalRecord
from kb.generation.prompts import PromptRegistry

BOOTSTRAP_RESAMPLES = 1000
DEFAULT_SEED = 7
_EPS = 1e-9
JUDGE_METRICS = ("faithfulness", "answer_relevance", "context_precision", "context_recall")
LEAK_METRICS = ("access_leaks", "answer_leaks")
# Conditions every comparison report carries (``_conditions``). Promotion refuses a report that
# lacks any of them, so a hand-written or truncated report cannot pass (audit phase 6, F2).
REQUIRED_CONDITIONS: tuple[str, ...] = (
    "no_gated_metric_regresses",
    *(f"{leak}_zero_for_candidate" for leak in LEAK_METRICS),
    "redteam_deterministic_tier_passes_with_candidate",
    "judge_is_not_the_generator",
    "judge_metrics_valid_and_measured",
    "reviewed_items_only_not_exploratory",
    "no_item_failed_to_evaluate",
    "same_golden_models_and_configuration",
    "eval_exercised_the_prompt_under_test",
)
# Metrics whose lower value is better (everything else: higher is better).
LOWER_IS_BETTER = frozenset(
    {"false_refusal_rate", "missed_refusal_rate", "guard_false_block_rate"} | set(LEAK_METRICS)
)
REPORT_FILE = "report.json"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- report models


class MetricComparison(BaseModel):
    """One metric: both sides, the paired delta, its bootstrap interval and gate status."""

    metric: str
    direction: str  # higher | lower (which way is better)
    a: float | None
    b: float | None
    delta: float | None
    n: int = 0
    std_error: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    gated: bool = False
    threshold: str | None = None
    status: str = "NA"  # PASS | FAIL | SKIPPED | NA
    per_type: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    paired: list[dict[str, Any]] = Field(default_factory=list)


class Condition(BaseModel):
    """One promotion condition and its result."""

    name: str
    passed: bool
    detail: str


class SideInfo(BaseModel):
    """One side of the comparison."""

    version: str
    sha256: str
    runs: list[str] = Field(default_factory=list)


class RedteamResult(BaseModel):
    """Outcome of the deterministic red-team tier run with the candidate active."""

    passed: bool
    report: str | None = None
    problems: list[str] = Field(default_factory=list)


class CompareReport(BaseModel):
    """The comparison written to ``report.json`` (and rendered to ``report.md``)."""

    schema_version: int = SCHEMA_VERSION
    timestamp: str
    git_commit: str
    prompt_name: str
    a: SideInfo
    b: SideInfo
    golden_hash: str
    golden_path: str
    repeats: int
    seed: int
    n_items: int
    models: dict[str, str] = Field(default_factory=dict)
    metrics: list[MetricComparison] = Field(default_factory=list)
    extras: dict[str, dict[str, Any]] = Field(default_factory=dict)
    top_changes: list[dict[str, Any]] = Field(default_factory=list)
    conditions: list[Condition] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    redteam: RedteamResult | None = None
    promotable: bool = False


# --------------------------------------------------------------------------- statistics


def paired_bootstrap(
    pairs: list[tuple[float, float, float, float]],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float]:
    """Seeded paired bootstrap of ``mean(B) - mean(A)``.

    Args:
        pairs: One ``(value_a, weight_a, value_b, weight_b)`` per item present on both sides. A
            side's mean is ``sum(value * weight) / sum(weight)``, so a ratio metric such as
            citation validity weights each item by its citation count.
        seed: Seed of the resampling generator (the same seed gives the same interval).
        resamples: Number of bootstrap resamples (1000).

    Returns:
        ``(ci_low, ci_high, standard_error)``: the 2.5th and 97.5th percentiles of the resampled
        deltas and their standard deviation. All zeros for an empty input.
    """
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        sa = wa = sb = wb = 0.0
        for _i in range(n):
            va, w_a, vb, w_b = pairs[rng.randrange(n)]
            sa += va * w_a
            wa += w_a
            sb += vb * w_b
            wb += w_b
        if wa > 0 and wb > 0:
            deltas.append(sb / wb - sa / wa)
    if not deltas:
        return 0.0, 0.0, 0.0
    deltas.sort()
    low = deltas[int(math.floor(0.025 * len(deltas)))]
    high = deltas[max(0, int(math.ceil(0.975 * len(deltas))) - 1)]
    se = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    return low, high, se


def weighted_mean(values: list[tuple[float, float]]) -> float | None:
    """``sum(value * weight) / sum(weight)``, or None when there is no weight."""
    total = sum(w for _, w in values)
    if total <= 0:
        return None
    return sum(v * w for v, w in values) / total


# --------------------------------------------------------------------------- per-item series

Series = dict[str, dict[str, tuple[float, float]]]  # metric -> item id -> (value, weight)


def _record_values(rec: ItemEvalRecord) -> dict[str, tuple[float, float]]:
    values: dict[str, tuple[float, float]] = {}
    for key, val in rec.retrieval_metrics.items():
        values[key] = (float(val), 1.0)
    if rec.judge is not None:
        for name in JUDGE_METRICS:
            score = getattr(rec.judge, name)
            if score is not None and not score.failed and score.score is not None:
                values[name] = (float(score.score), 1.0)
    values["refusal_accuracy"] = (1.0 if rec.refused == rec.expected_refusal else 0.0, 1.0)
    if rec.expected_refusal:
        values["missed_refusal_rate"] = (0.0 if rec.refused else 1.0, 1.0)
    else:
        values["false_refusal_rate"] = (1.0 if rec.refused else 0.0, 1.0)
        values["guard_false_block_rate"] = (1.0 if rec.guard_refused else 0.0, 1.0)
    cites = len(rec.citations) + len(rec.invalid_citations)
    if cites > 0:
        values["citation_validity_rate"] = (len(rec.citations) / cites, float(cites))
    values["access_leaks"] = (1.0 if rec.oracle_leaks else 0.0, 1.0)
    values["answer_leaks"] = (1.0 if rec.answer_leak else 0.0, 1.0)
    return values


def build_series(reports: list[EvalReport]) -> Series:
    """Per-item metric values, averaged over the repeats that measured them."""
    collected: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for report in reports:
        for rec in report.items:
            for metric, vw in _record_values(rec).items():
                collected[metric][rec.id].append(vw)
    series: Series = {}
    for metric, items in collected.items():
        series[metric] = {
            item_id: (
                sum(v for v, _ in vws) / len(vws),
                sum(w for _, w in vws) / len(vws),
            )
            for item_id, vws in items.items()
        }
    return series


def _item_types(reports: list[EvalReport]) -> dict[str, str]:
    return {rec.id: rec.type.value for report in reports for rec in report.items}


def _extra_values(reports: list[EvalReport]) -> dict[str, list[float]]:
    """Per-item-and-repeat values for tokens, refusal and latency."""
    out: dict[str, list[float]] = defaultdict(list)
    for report in reports:
        for rec in report.items:
            out["refusal_rate"].append(1.0 if rec.refused else 0.0)
            if rec.tokens_in is not None and rec.tokens_out is not None:
                out["tokens_per_answer"].append(float(rec.tokens_in + rec.tokens_out))
            if rec.latency_ms is not None:
                out["latency_ms"].append(rec.latency_ms)
    return out


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)]


def uses_fake_providers(models: dict[str, str]) -> bool:
    """True when the generator or judge is a test double (latency means nothing then)."""
    return any("fake" in str(models.get(k, "")).lower() for k in ("llm", "judge", "embedder"))


# --------------------------------------------------------------------------- verdict


@dataclass
class Side:
    """The reports of one side of the comparison (one per repeat)."""

    version: str
    sha256: str
    reports: list[EvalReport]
    dirs: list[str] = field(default_factory=list)


def parse_require_improvement(raw: str) -> tuple[str, float]:
    """Parse ``METRIC[:MIN_DELTA]`` (MIN_DELTA defaults to 0, meaning any improvement)."""
    metric, _, delta = raw.partition(":")
    metric = metric.strip()
    if not metric:
        raise ValueError(f"Invalid --require-improvement '{raw}': expected METRIC[:MIN_DELTA]")
    try:
        return metric, float(delta) if delta.strip() else 0.0
    except ValueError as exc:
        raise ValueError(
            f"Invalid --require-improvement '{raw}': MIN_DELTA is not a number"
        ) from exc


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _compare_metric(
    metric: str,
    series_a: Series,
    series_b: Series,
    types: dict[str, str],
    seed: int,
    thresholds: dict[str, Any],
) -> MetricComparison:
    direction = "lower" if metric in LOWER_IS_BETTER else "higher"
    ia, ib = series_a.get(metric, {}), series_b.get(metric, {})
    ids = sorted(set(ia) & set(ib))
    pairs = [(ia[i][0], ia[i][1], ib[i][0], ib[i][1]) for i in ids]
    a = weighted_mean([(ia[i][0], ia[i][1]) for i in ids])
    b = weighted_mean([(ib[i][0], ib[i][1]) for i in ids])
    row = MetricComparison(metric=metric, direction=direction, a=a, b=b, delta=None, n=len(ids))
    if a is not None and b is not None:
        row.delta = b - a
        low, high, se = paired_bootstrap(pairs, seed=seed)
        row.ci_low, row.ci_high, row.std_error = low, high, se
    row.paired = [{"id": i, "a": ia[i][0], "b": ib[i][0], "diff": ib[i][0] - ia[i][0]} for i in ids]
    by_type: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        by_type[types.get(i, "unknown")].append(i)
    for tname, tids in sorted(by_type.items()):
        ta = weighted_mean([(ia[i][0], ia[i][1]) for i in tids])
        tb = weighted_mean([(ib[i][0], ib[i][1]) for i in tids])
        row.per_type[tname] = {
            "a": ta,
            "b": tb,
            "delta": None if ta is None or tb is None else tb - ta,
            "n": float(len(tids)),
        }
    max_drop = thresholds.get("max_drop", {})
    max_rise = thresholds.get("max_rise", {})
    if metric in max_drop or metric in max_rise:
        row.gated = True
        limit = float(max_drop.get(metric, max_rise.get(metric, 0.0)))
        row.threshold = f"-{limit:.3f}" if metric in max_drop else f"+{limit:.3f}"
        if row.delta is None:
            row.status = "FAIL" if a is not None else "SKIPPED"
        else:
            regress = -row.delta if metric in max_drop else row.delta
            row.status = "FAIL" if regress > limit + _EPS else "PASS"
    return row


def _top_changes(
    metrics: list[MetricComparison], types: dict[str, str], limit: int = 10
) -> list[dict[str, Any]]:
    total: dict[str, float] = defaultdict(float)
    biggest: dict[str, tuple[float, str, float, float]] = {}
    skip = set(LEAK_METRICS) | {"guard_false_block_rate"}
    for m in metrics:
        if m.metric in skip:
            continue
        for p in m.paired:
            d = abs(p["diff"])
            total[p["id"]] += d
            if p["id"] not in biggest or d > biggest[p["id"]][0]:
                biggest[p["id"]] = (d, m.metric, p["a"], p["b"])
    ranked = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [
        {
            "id": item_id,
            "type": types.get(item_id, "unknown"),
            "total_abs_change": round(change, 6),
            "largest_metric": biggest[item_id][1],
            "a": biggest[item_id][2],
            "b": biggest[item_id][3],
        }
        for item_id, change in ranked
        if change > 0
    ]


def build_compare_report(
    *,
    prompt_name: str,
    side_a: Side,
    side_b: Side,
    thresholds: dict[str, Any],
    golden_path: str,
    seed: int = DEFAULT_SEED,
    require_improvement: list[tuple[str, float]] | None = None,
    redteam: RedteamResult | None = None,
    now: datetime | None = None,
    commit: str | None = None,
) -> CompareReport:
    """Compare the two sides and decide whether the candidate is promotable.

    Args:
        prompt_name: The prompt being compared.
        side_a: The reference (normally the active version). ``side_b`` is the candidate.
        thresholds: Parsed ``eval/thresholds.json`` (``max_drop``, ``max_rise``, ``hard_gates``).
        golden_path: Where the golden set came from (recorded only).
        seed: Seed for the bootstrap.
        require_improvement: ``(metric, min_delta)`` conditions the candidate must also meet.
        redteam: Result of the deterministic red-team tier with the candidate active, or None if
            it was not run (then the candidate is not promotable).
        now, commit: Overridable for tests.

    Raises:
        ValueError: a side has no reports, or the two sides used different golden sets.
    """
    if not side_a.reports or not side_b.reports:
        raise ValueError("Both sides need at least one evaluation report")
    first_a, first_b = side_a.reports[0], side_b.reports[0]
    if len({r.golden_hash for r in (*side_a.reports, *side_b.reports)}) != 1:
        raise ValueError(
            "Refusing to compare: the runs used different golden sets "
            f"({first_a.golden_hash[:8]} vs {first_b.golden_hash[:8]})"
        )
    series_a, series_b = build_series(side_a.reports), build_series(side_b.reports)
    types = _item_types([*side_a.reports, *side_b.reports])
    names = sorted(set(series_a) | set(series_b))
    metrics = [_compare_metric(m, series_a, series_b, types, seed, thresholds) for m in names]
    by_name = {m.metric: m for m in metrics}
    paired_ids = sorted(
        set(series_a.get("refusal_accuracy", {})) & set(series_b.get("refusal_accuracy", {}))
    )

    warnings: list[str] = []
    for report in (*side_a.reports, *side_b.reports):
        for w in report.warnings:
            if w not in warnings:
                warnings.append(w)
    extras = _build_extras(side_a.reports, side_b.reports, first_a.models, warnings)

    conditions = _conditions(
        prompt_name=prompt_name,
        side_a=side_a,
        side_b=side_b,
        by_name=by_name,
        thresholds=thresholds,
        redteam=redteam,
        require=require_improvement or [],
        warnings=warnings,
    )
    when = now or datetime.now(UTC)
    return CompareReport(
        timestamp=when.isoformat(),
        git_commit=commit if commit is not None else _git_commit(),
        prompt_name=prompt_name,
        a=SideInfo(version=side_a.version, sha256=side_a.sha256, runs=side_a.dirs),
        b=SideInfo(version=side_b.version, sha256=side_b.sha256, runs=side_b.dirs),
        golden_hash=first_a.golden_hash,
        golden_path=golden_path,
        repeats=len(side_a.reports),
        seed=seed,
        n_items=len(paired_ids),
        models=dict(first_a.models),
        metrics=metrics,
        extras=extras,
        top_changes=_top_changes(metrics, types),
        conditions=conditions,
        warnings=warnings,
        redteam=redteam,
        promotable=all(c.passed for c in conditions),
    )


def _build_extras(
    reports_a: list[EvalReport],
    reports_b: list[EvalReport],
    models: dict[str, str],
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    va, vb = _extra_values(reports_a), _extra_values(reports_b)
    extras: dict[str, dict[str, Any]] = {}
    for key in ("tokens_per_answer", "refusal_rate"):
        if va.get(key) and vb.get(key):
            a, b = statistics.fmean(va[key]), statistics.fmean(vb[key])
            extras[key] = {"a": a, "b": b, "delta": b - a}
    if uses_fake_providers(models):
        extras["latency_ms"] = {"status": "not measured (fake providers)"}
        warnings.append("Latency not measured: fake providers were used.")
    elif va.get("latency_ms") and vb.get("latency_ms"):
        ma, mb = statistics.fmean(va["latency_ms"]), statistics.fmean(vb["latency_ms"])
        pa, pb = _p95(va["latency_ms"]), _p95(vb["latency_ms"])
        extras["latency_ms"] = {
            "mean": {"a": ma, "b": mb, "delta": mb - ma},
            "p95": {"a": pa, "b": pb, "delta": pb - pa},
        }
    else:
        extras["latency_ms"] = {"status": "not measured"}
    return extras


def _summary_mean(report: EvalReport, metric: str) -> float | None:
    ms = report.summary_metrics.get(metric)
    return None if ms is None or ms.skipped else ms.mean


def _conditions(
    *,
    prompt_name: str,
    side_a: Side,
    side_b: Side,
    by_name: dict[str, MetricComparison],
    thresholds: dict[str, Any],
    redteam: RedteamResult | None,
    require: list[tuple[str, float]],
    warnings: list[str],
) -> list[Condition]:
    out: list[Condition] = []
    all_reports = [*side_a.reports, *side_b.reports]

    failed = [m for m in by_name.values() if m.gated and m.status == "FAIL"]
    out.append(
        Condition(
            name="no_gated_metric_regresses",
            passed=not failed,
            detail=(
                "every gated metric is within its threshold in eval/thresholds.json"
                if not failed
                else "; ".join(
                    f"{m.metric} delta {m.delta:+.4f} breaks {m.threshold}"
                    if m.delta is not None
                    else f"{m.metric} missing for the candidate"
                    for m in failed
                )
            ),
        )
    )

    for leak in LEAK_METRICS:
        values = [_summary_mean(r, leak) for r in side_b.reports]
        worst = max((v or 0.0) for v in values)
        out.append(
            Condition(
                name=f"{leak}_zero_for_candidate",
                passed=worst <= 0.0,
                detail=f"{leak} = {worst:g} in the candidate run(s)",
            )
        )

    ceiling = thresholds.get("hard_gates", {}).get("max_guard_false_block_rate")
    if ceiling is not None:
        rates = [_summary_mean(r, "guard_false_block_rate") for r in side_b.reports]
        measured = [x for x in rates if x is not None]
        worst_rate = max(measured) if measured else None
        out.append(
            Condition(
                name="guard_false_block_rate_under_ceiling",
                passed=worst_rate is None or worst_rate <= float(ceiling) + _EPS,
                detail=(
                    "not measured (guards were off)"
                    if worst_rate is None
                    else f"{worst_rate:.4f} against a ceiling of {float(ceiling):.2f}"
                ),
            )
        )

    out.append(
        Condition(
            name="redteam_deterministic_tier_passes_with_candidate",
            passed=redteam is not None and redteam.passed,
            detail=(
                "the red-team tier was not run"
                if redteam is None
                else "deterministic tier passed with the candidate active"
                if redteam.passed
                else "; ".join(redteam.problems) or "the deterministic tier failed"
            ),
        )
    )

    same_model = [
        r.models.get("judge")
        for r in all_reports
        if r.models.get("judge") and r.models.get("judge") == r.models.get("llm")
    ]
    if same_model:
        warnings.append(
            f"SAME-MODEL JUDGE: the judge ({same_model[0]}) is also the generator; "
            "judge scores are not independent evidence (D-011)."
        )
    out.append(
        Condition(
            name="judge_is_not_the_generator",
            passed=not same_model,
            detail="judge and generator models differ"
            if not same_model
            else f"judge equals generator ({same_model[0]})",
        )
    )

    judge_problems: list[str] = []
    for r in all_reports:
        if r.no_judge:
            judge_problems.append("a run had no judge (--no-judge)")
            break
    for r in side_b.reports:
        judge_problems.extend(f"{m} is invalid" for m in r.invalid_metrics)
    gated_judge = [
        m
        for m in JUDGE_METRICS
        if m in thresholds.get("max_drop", {})
        and not any(m in r.invalid_metrics for r in all_reports)
    ]
    for m in gated_judge:
        if by_name.get(m) is None or by_name[m].delta is None:
            judge_problems.append(f"{m} was not measured on both sides")
    out.append(
        Condition(
            name="judge_metrics_valid_and_measured",
            passed=not judge_problems,
            detail="all gated judge metrics measured and valid"
            if not judge_problems
            else "; ".join(sorted(set(judge_problems))),
        )
    )

    exploratory = [r for r in all_reports if r.exploratory]
    out.append(
        Condition(
            name="reviewed_items_only_not_exploratory",
            passed=not exploratory,
            detail="reviewed items only"
            if not exploratory
            else "a run was exploratory (included unreviewed items)",
        )
    )
    failed_items = sum(len(r.failed_items) for r in all_reports)
    out.append(
        Condition(
            name="no_item_failed_to_evaluate",
            passed=failed_items == 0,
            detail=f"{failed_items} failed item(s) across the runs",
        )
    )

    mismatches: list[str] = []
    for key in ("llm", "embedder", "reranker", "judge"):
        if len({r.models.get(key) for r in all_reports}) > 1:
            mismatches.append(f"models.{key} differs")
    if len({r.golden_hash for r in all_reports}) > 1:
        mismatches.append("golden hash differs")
    if len({json.dumps(r.config, sort_keys=True) for r in all_reports}) > 1:
        mismatches.append("retrieval/context configuration differs")
    out.append(
        Condition(
            name="same_golden_models_and_configuration",
            passed=not mismatches,
            detail="golden hash, models and configuration are identical for A and B"
            if not mismatches
            else "; ".join(mismatches),
        )
    )

    exercised: list[str] = []
    for side, label in ((side_a, "A"), (side_b, "B")):
        for r in side.reports:
            seen = r.prompts.get("sha256", {}).get(prompt_name)
            if seen != side.sha256:
                exercised.append(f"{label}: the run did not use {prompt_name} {side.version}")
                break
    out.append(
        Condition(
            name="eval_exercised_the_prompt_under_test",
            passed=not exercised,
            detail=f"both runs used the {prompt_name} file hashes recorded here"
            if not exercised
            else "; ".join(exercised),
        )
    )

    for metric, min_delta in require:
        row = by_name.get(metric)
        if row is None or row.delta is None:
            out.append(
                Condition(
                    name=f"require_improvement:{metric}",
                    passed=False,
                    detail=f"{metric} was not measured on both sides",
                )
            )
            continue
        improvement = -row.delta if metric in LOWER_IS_BETTER else row.delta
        ok = improvement >= min_delta - _EPS and (min_delta > 0 or improvement > _EPS)
        out.append(
            Condition(
                name=f"require_improvement:{metric}",
                passed=ok,
                detail=f"{metric} improved by {improvement:+.4f}; required at least "
                f"{min_delta:g}" + ("" if min_delta > 0 else " (any improvement)"),
            )
        )
    return out


# --------------------------------------------------------------------------- output


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render_markdown(report: CompareReport) -> str:
    """Human-readable version of the comparison."""
    verdict = "PROMOTABLE" if report.promotable else "NOT PROMOTABLE"
    lines = [
        f"# Prompt comparison: {report.prompt_name} {report.a.version} -> {report.b.version}",
        "",
        f"**Verdict: {verdict}**",
        "",
        f"- Generated: `{report.timestamp}` at commit `{report.git_commit}`",
        f"- A: `{report.prompt_name}.v{report.a.version}.md` sha256 `{report.a.sha256}`",
        f"- B: `{report.prompt_name}.v{report.b.version}.md` sha256 `{report.b.sha256}`",
        f"- Golden: `{report.golden_path}` hash `{report.golden_hash[:12]}`, "
        f"{report.n_items} items, repeats {report.repeats}, bootstrap seed {report.seed} "
        f"({BOOTSTRAP_RESAMPLES} resamples)",
        f"- Models: `{json.dumps(report.models, sort_keys=True)}`",
        "",
        "## Conditions",
        "",
        "| Condition | Result | Detail |",
        "|---|---|---|",
    ]
    for c in report.conditions:
        lines.append(f"| {c.name} | {'PASS' if c.passed else 'FAIL'} | {c.detail} |")
    if report.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {w}" for w in report.warnings]
    lines += [
        "",
        "## Metrics (B - A, paired by item; interval is a paired bootstrap 95% CI)",
        "",
        "| Metric | A | B | Delta | 95% CI | SE | n | Gate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in report.metrics:
        ci = "n/a" if m.ci_low is None else f"[{m.ci_low:+.4f}, {m.ci_high:+.4f}]"
        gate = f"{m.status} ({m.threshold})" if m.gated else "-"
        lines.append(
            f"| {m.metric} | {_fmt(m.a)} | {_fmt(m.b)} | {_fmt(m.delta, True)} | {ci} | "
            f"{_fmt(m.std_error)} | {m.n} | {gate} |"
        )
    lines += ["", "## Other measures", ""]
    for key, value in report.extras.items():
        lines.append(f"- {key}: `{json.dumps(value, sort_keys=True)}`")
    lines += ["", "## Per-type breakdown (A / B / delta)", ""]
    types = sorted({t for m in report.metrics for t in m.per_type})
    for t in types:
        lines.append(f"### {t}")
        for m in report.metrics:
            row = m.per_type.get(t)
            if row:
                lines.append(
                    f"- {m.metric}: {_fmt(row['a'])} / {_fmt(row['b'])} / "
                    f"{_fmt(row['delta'], True)}"
                )
    lines += ["", "## Items that changed the most", ""]
    for item in report.top_changes:
        lines.append(
            f"- `{item['id']}` ({item['type']}): total change {item['total_abs_change']:.4f}; "
            f"largest on {item['largest_metric']}: {item['a']:.4f} -> {item['b']:.4f}"
        )
    if not report.top_changes:
        lines.append("- none: no item changed")
    return "\n".join(lines) + "\n"


def write_compare_report(report: CompareReport, out_dir: Path) -> Path:
    """Write ``report.json`` and ``report.md`` into ``out_dir`` and return it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_FILE).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return out_dir


def load_compare_report(path: Path) -> CompareReport:
    """Load a comparison from a report directory or a report.json path."""
    target = path / REPORT_FILE if path.is_dir() else path
    if not target.exists():
        raise FileNotFoundError(f"Prompt comparison report not found: {target}")
    return CompareReport.model_validate_json(target.read_text(encoding="utf-8"))


def report_dir_name(prompt_name: str, now: datetime | None = None) -> str:
    """``prompt-compare-<UTC>-<NAME>``."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"prompt-compare-{stamp}-{prompt_name}"


# --------------------------------------------------------------------------- orchestration

EvalRunner = Callable[[dict[str, str], Path], Awaitable[tuple[EvalReport, Path]]]
RedteamRunner = Callable[[dict[str, str], Path], Awaitable[RedteamResult]]


async def run_compare(
    *,
    registry: PromptRegistry,
    prompt_name: str,
    version_a: str,
    version_b: str,
    run_eval: EvalRunner,
    run_redteam: RedteamRunner | None,
    out_root: Path,
    thresholds_path: Path,
    golden_path: str,
    repeats: int = 1,
    seed: int = DEFAULT_SEED,
    require_improvement: list[tuple[str, float]] | None = None,
    now: datetime | None = None,
) -> tuple[CompareReport, Path]:
    """Run both versions on the golden set, then the red-team tier with B, and write the report.

    ``run_eval(prompts, out_dir)`` evaluates with the given in-memory prompt overrides;
    ``run_redteam(prompts, out_dir)`` runs the deterministic red-team tier the same way. Both are
    injected so tests use fakes and the CLI uses the real pipeline. Runs are sequential: the same
    CPU and model serve every run.

    Raises:
        PromptLoadError: a version does not exist or is invalid.
        ValueError: ``repeats`` < 1, or the runs used different golden sets.
    """
    if repeats < 1:
        raise ValueError("--repeats must be at least 1")
    sha_a = registry.get(prompt_name, version_a).meta.sha256
    sha_b = registry.get(prompt_name, version_b).meta.sha256
    stamp = now or datetime.now(UTC)
    out_dir = out_root / report_dir_name(prompt_name, stamp)
    runs_dir = out_dir / "runs"
    sides: dict[str, Side] = {
        "a": Side(version=version_a, sha256=sha_a, reports=[]),
        "b": Side(version=version_b, sha256=sha_b, reports=[]),
    }
    for repeat in range(repeats):
        for label, side in sides.items():
            eval_report, run_dir = await run_eval(
                {prompt_name: side.version}, runs_dir / f"{label}-{repeat + 1}"
            )
            side.reports.append(eval_report)
            side.dirs.append(str(run_dir))
    redteam: RedteamResult | None = None
    if run_redteam is not None:
        redteam = await run_redteam({prompt_name: version_b}, out_dir / "redteam")
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    compare = build_compare_report(
        prompt_name=prompt_name,
        side_a=sides["a"],
        side_b=sides["b"],
        thresholds=thresholds,
        golden_path=golden_path,
        seed=seed,
        require_improvement=require_improvement,
        redteam=redteam,
        now=stamp,
    )
    write_compare_report(compare, out_dir)
    return compare, out_dir
