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
