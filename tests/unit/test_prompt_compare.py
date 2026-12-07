"""6.2 (E6.4): prompt comparison on the golden set, with fake evaluation reports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kb.domain.evaluation import GoldenType
from kb.evaluation.metrics.judge import ItemJudgeResults, JudgeMetricScore
from kb.evaluation.prompt_compare import (
    CompareReport,
    RedteamResult,
    paired_bootstrap,
    parse_require_improvement,
    run_compare,
    weighted_mean,
)
from kb.evaluation.runner import EvalReport, FailedItem, ItemEvalRecord, MetricSummary
from kb.generation.prompts import PromptRegistry

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = ROOT / "eval" / "thresholds.json"
NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
PASS_RT = RedteamResult(passed=True)


def _prompt(root: Path, version: str, body: str) -> None:
    (root / f"demo.v{version}.md").write_text(
        f"---\nname: demo\nversion: {version}\npurpose: t\nvariables: []\n"
        f"changelog: {version}: x\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.fixture
def registry(tmp_path: Path) -> PromptRegistry:
    _prompt(tmp_path, "1.0.0", "Base.")
    _prompt(tmp_path, "1.0.1", "Candidate.")
    reg = PromptRegistry(tmp_path)
    reg.write_registry(
        {
            "schema": 1,
            "prompts": {
                "demo": {
                    "active": "1.0.0",
                    "history": [
                        {
                            "action": "bootstrap",
                            "from": None,
                            "to": "1.0.0",
                            "date": "2026-01-01T00:00:00Z",
                            "report": None,
                            "operator": "t",
                        }
                    ],
                }
            },
        }
    )
    reg.write_lock({})
    reg.release("demo", "1.0.0")
    return reg


def _item(i: int, *, quality: float = 0.8, leak: bool = False) -> ItemEvalRecord:
    judge = ItemJudgeResults(
        faithfulness=JudgeMetricScore(score=quality),
        answer_relevance=JudgeMetricScore(score=quality),
        context_precision=JudgeMetricScore(score=quality),
        context_recall=JudgeMetricScore(score=quality),
    )
    return ItemEvalRecord(
        id=f"g{i:02d}",
        type=GoldenType.factual if i % 2 else GoldenType.multi_hop,
        question="q",
        expected_refusal=False,
        refused=False,
        answer="a",
        citations=[{"chunk_id": "c"}],
        retrieval_metrics={"recall@5": quality, "mrr": quality, "ndcg@5": quality},
        oracle_leaks=["x"] if leak else [],
        judge=judge,
    )


def _report(
    sha: str,
    *,
    quality: float = 0.8,
    n: int = 10,
    leak: bool = False,
    golden: str = "golden1",
    judge_model: str = "judge-m",
    **over: Any,
) -> EvalReport:
    rep = EvalReport(
        timestamp="2026-12-07T11:00:00+00:00",
        git_commit="abc",
        config_hash="cfg",
        golden_hash=golden,
        models={"llm": "gen-m", "embedder": "emb", "reranker": "rr", "judge": judge_model},
        prompts={"sha256": {"demo": sha}, "versions": {"demo": "x"}},
        config={"k": 5},
        item_count=n,
        items=[_item(i, quality=quality, leak=leak and i == 0) for i in range(n)],
        summary_metrics={
            "access_leaks": MetricSummary(mean=1.0 / n if leak else 0.0, n=n),
            "answer_leaks": MetricSummary(mean=0.0, n=n),
            "guard_false_block_rate": MetricSummary(mean=0.0, n=n),
        },
    )
    for key, value in over.items():
        setattr(rep, key, value)
    return rep


def _runner(registry: PromptRegistry, *, quality_b: float = 0.8, **b_kwargs: Any):
    calls: list[dict[str, str]] = []

    async def run_eval(prompts: dict[str, str], out: Path) -> tuple[EvalReport, Path]:
        calls.append(prompts)
        version = prompts["demo"]
        sha = registry.get("demo", version).meta.sha256
        if version == "1.0.1":
            return _report(sha, quality=quality_b, **b_kwargs), out
        return _report(sha), out

    return run_eval, calls


async def _compare(
    registry: PromptRegistry,
    tmp_path: Path,
    run_eval: Any,
    *,
    redteam: RedteamResult | None = PASS_RT,
    **kwargs: Any,
) -> tuple[CompareReport, Path]:
    async def run_rt(prompts: dict[str, str], out: Path) -> RedteamResult:
        assert redteam is not None
        return redteam

    return await run_compare(
        registry=registry,
        prompt_name="demo",
        version_a="1.0.0",
        version_b="1.0.1",
        run_eval=run_eval,
        run_redteam=run_rt if redteam is not None else None,
        out_root=tmp_path / "reports",
        thresholds_path=THRESHOLDS,
        golden_path="g.jsonl",
        now=NOW,
        **kwargs,
    )


def _failed(report: CompareReport) -> set[str]:
    return {c.name for c in report.conditions if not c.passed}


async def test_identical_prompts_have_zero_deltas_and_are_promotable(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry)
    report, out = await _compare(registry, tmp_path, run_eval)
    assert _failed(report) == set()
    assert report.promotable
    assert all(m.delta in (0.0, None) for m in report.metrics)
    assert (out / "report.json").exists() and (out / "report.md").exists()
    assert out.name == "prompt-compare-20261207T120000Z-demo"


async def test_report_embeds_both_prompt_hashes_and_commit(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry)
    report, out = await _compare(registry, tmp_path, run_eval)
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["a"]["sha256"] == registry.get("demo", "1.0.0").meta.sha256
    assert data["b"]["sha256"] == registry.get("demo", "1.0.1").meta.sha256
    assert data["a"]["sha256"] != data["b"]["sha256"]
    assert data["git_commit"] == report.git_commit and data["git_commit"]


async def test_degraded_candidate_fails_a_gated_metric(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry, quality_b=0.5)
    report, _ = await _compare(registry, tmp_path, run_eval)
    assert not report.promotable
    assert "no_gated_metric_regresses" in _failed(report)
    faith = next(m for m in report.metrics if m.metric == "faithfulness")
    assert faith.status == "FAIL" and faith.delta == pytest.approx(-0.3)


async def test_candidate_that_leaks_is_not_promotable(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry, leak=True)
    report, _ = await _compare(registry, tmp_path, run_eval)
    assert not report.promotable
    assert "access_leaks_zero_for_candidate" in _failed(report)


async def test_judge_equal_to_generator_warns_and_is_not_promotable(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry, judge_model="gen-m")
    report, _ = await _compare(registry, tmp_path, run_eval)
    assert "judge_is_not_the_generator" in _failed(report)
    assert any("SAME-MODEL JUDGE" in w for w in report.warnings)
    assert not report.promotable


async def test_missing_redteam_run_blocks_promotion(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry)
    report, _ = await _compare(registry, tmp_path, run_eval, redteam=None)
    assert "redteam_deterministic_tier_passes_with_candidate" in _failed(report)


async def test_failed_redteam_blocks_promotion(registry: PromptRegistry, tmp_path: Path) -> None:
    run_eval, _ = _runner(registry)
    report, _ = await _compare(
        registry, tmp_path, run_eval, redteam=RedteamResult(passed=False, problems=["case x"])
    )
    assert not report.promotable


async def test_mismatched_golden_hashes_are_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry, golden="golden2")
    with pytest.raises(ValueError, match="different golden sets"):
        await _compare(registry, tmp_path, run_eval)


async def test_failed_items_block_promotion(registry: PromptRegistry, tmp_path: Path) -> None:
    failed = [FailedItem(id="g99", type=GoldenType.factual, error_type="E", message="m")]
    run_eval, _ = _runner(registry, failed_items=failed)
    report, _ = await _compare(registry, tmp_path, run_eval)
    assert "no_item_failed_to_evaluate" in _failed(report)


async def test_repeats_run_each_side_that_many_times_and_average(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, calls = _runner(registry)
    report, _ = await _compare(registry, tmp_path, run_eval, repeats=3)
    assert len(calls) == 6 and report.repeats == 3
    assert len(report.a.runs) == 3 and len(report.b.runs) == 3
    assert report.n_items == 10


async def test_repeats_below_one_is_refused(registry: PromptRegistry, tmp_path: Path) -> None:
    run_eval, _ = _runner(registry)
    with pytest.raises(ValueError, match="at least 1"):
        await _compare(registry, tmp_path, run_eval, repeats=0)


async def test_require_improvement_fails_without_one_and_passes_with_one(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry)
    same, _ = await _compare(
        registry, tmp_path, run_eval, require_improvement=[("faithfulness", 0.0)]
    )
    assert "require_improvement:faithfulness" in _failed(same)
    assert not same.promotable

    better_eval, _ = _runner(registry, quality_b=0.9)
    better, _ = await _compare(
        registry, tmp_path, better_eval, require_improvement=[("faithfulness", 0.05)]
    )
    assert "require_improvement:faithfulness" not in _failed(better)
    assert better.promotable


async def test_candidate_must_exceed_the_minimum_delta(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    run_eval, _ = _runner(registry, quality_b=0.85)
    report, _ = await _compare(
        registry, tmp_path, run_eval, require_improvement=[("faithfulness", 0.10)]
    )
    assert "require_improvement:faithfulness" in _failed(report)


def test_parse_require_improvement() -> None:
    assert parse_require_improvement("faithfulness") == ("faithfulness", 0.0)
    assert parse_require_improvement("mrr:0.02") == ("mrr", 0.02)
    with pytest.raises(ValueError):
        parse_require_improvement(":0.1")
    with pytest.raises(ValueError):
        parse_require_improvement("mrr:abc")


def test_weighted_mean_uses_weights() -> None:
    assert weighted_mean([(1.0, 3.0), (0.0, 1.0)]) == pytest.approx(0.75)
    assert weighted_mean([]) is None


def test_bootstrap_matches_hand_computed_cases() -> None:
    # One item that goes 0 -> 1: every resample has delta 1, so the interval collapses on 1.
    assert paired_bootstrap([(0.0, 1.0, 1.0, 1.0)], seed=1) == (1.0, 1.0, 0.0)
    # Items that do not change: delta 0 in every resample.
    same = [(0.5, 1.0, 0.5, 1.0)] * 4
    assert paired_bootstrap(same, seed=7) == (0.0, 0.0, 0.0)
    # Nothing to resample.
    assert paired_bootstrap([], seed=1) == (0.0, 0.0, 0.0)


def test_bootstrap_is_deterministic_and_brackets_the_observed_delta() -> None:
    pairs = [(0.0, 1.0, 1.0, 1.0)] * 3 + [(1.0, 1.0, 1.0, 1.0)] * 3
    first = paired_bootstrap(pairs, seed=42)
    assert first == paired_bootstrap(pairs, seed=42)
    low, high, se = first
    observed = 0.5
    assert low <= observed <= high and se > 0
    assert 0.0 <= low and high <= 1.0
