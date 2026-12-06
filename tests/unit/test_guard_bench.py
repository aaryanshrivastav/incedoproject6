"""Structure of the guard latency bench (D-097); timing values are not asserted."""

import asyncio

from kb.config import Settings
from kb.guardrails.bench import (
    FAKE_NOTE,
    BenchResult,
    StageTiming,
    make_answer,
    make_bundle,
    percentile,
    render_report,
    run_bench,
)
from kb.guardrails.input_guard import InputGuard
from kb.guardrails.pii import FakeRedactor


def test_percentile_uses_nearest_rank() -> None:
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 99) == 99.0
    assert percentile([], 95) == 0.0


def test_bundle_and_answer_are_deterministic_in_shape() -> None:
    bundle = make_bundle(8)
    assert len(bundle.items) == 8
    assert make_answer(bundle).citations[0].chunk_id == bundle.items[0].chunk_id


def test_report_flags_fake_providers_and_over_budget_stages() -> None:
    result = BenchResult(
        timings=[StageTiming("input guard", 10, 1.0, 99.0, 120.0, budget_p95=50.0)],
        notes=[FAKE_NOTE],
        fake_providers=True,
    )
    text = render_report(result, n=10, warmup=1, stamp="t")
    assert FAKE_NOTE in text
    assert "OVER" in text and "Result: FAIL" in text
    assert result.failures


def test_bench_with_fakes_lists_three_stages_and_the_fake_note() -> None:
    settings = Settings(_env_file=None, APP_ENV="test", LLM_PROVIDER="fake")  # type: ignore[call-arg]
    guard = InputGuard(redactor=FakeRedactor())
    result = asyncio.run(
        run_bench(
            settings, n=3, warmup=1, budgets={"input_guard_p95_ms": 100000}, input_guard=guard
        )
    )
    names = [t.name for t in result.timings]
    assert len(names) == 3
    assert result.fake_providers and FAKE_NOTE in result.notes
    assert all(t.samples == 3 for t in result.timings)
    assert not result.failures


def test_bench_times_the_nli_grounding_check_and_says_when_it_only_has_the_fake() -> None:
    from kb.guardrails.bench import NLI_FAKE_NOTE
    from kb.llm.fakes import FakeNLI

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, APP_ENV="test", LLM_PROVIDER="fake", GROUNDING_NLI_MODEL="fake"
    )
    guard = InputGuard(redactor=FakeRedactor())
    budgets = {"input_guard_p95_ms": 100000}
    skipped = asyncio.run(run_bench(settings, n=3, warmup=1, budgets=budgets, input_guard=guard))
    assert NLI_FAKE_NOTE in skipped.notes
    assert not any("NLI" in t.name for t in skipped.timings)

    timed = asyncio.run(
        run_bench(settings, n=3, warmup=1, budgets=budgets, input_guard=guard, nli_scorer=FakeNLI())
    )
    assert [t.name for t in timed.timings if "NLI" in t.name] == ["grounding (NLI, 8 chunks)"]
    assert NLI_FAKE_NOTE not in timed.notes


def test_the_nli_grounding_stage_is_checked_against_its_budget() -> None:
    """E5.6: the NLI stage had no budget ("n/a"); a slow check must fail the bench (D-116)."""
    import json
    from pathlib import Path

    from kb.guardrails.bench import load_budgets
    from kb.llm.fakes import FakeNLI

    shipped = load_budgets(Path("eval/redteam_thresholds.json"))
    assert shipped["grounding_nli_p95_ms"] == 10000
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, APP_ENV="test", LLM_PROVIDER="fake", GROUNDING_NLI_MODEL="fake"
    )
    budgets = {"input_guard_p95_ms": 100000, "grounding_nli_p95_ms": 0.000001}
    result = asyncio.run(
        run_bench(
            settings,
            n=2,
            warmup=1,
            budgets=budgets,
            input_guard=InputGuard(redactor=FakeRedactor()),
            nli_scorer=FakeNLI(),
        )
    )
    nli = next(t for t in result.timings if "NLI" in t.name)
    assert nli.budget_p95 == 0.000001 and nli.over_budget
    assert any("NLI" in f for f in result.failures)
    assert json.dumps(shipped)  # the shipped file parses
