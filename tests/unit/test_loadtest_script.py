"""The load-test script's pure logic: statistics, budgets, the safety refusal (D-155)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "loadtest.py"
spec = importlib.util.spec_from_file_location("loadtest_script", SCRIPT)
assert spec is not None and spec.loader is not None
lt = importlib.util.module_from_spec(spec)
sys.modules["loadtest_script"] = lt
spec.loader.exec_module(lt)

BUDGET = {"p95_seconds": 2.0, "ttft_p95_seconds": 1.0}


def _results(statuses: list[int], seconds: float = 0.5) -> list[object]:
    return [lt.Result("json_query", s, seconds) for s in statuses]


def test_percentile_uses_nearest_rank_and_handles_empty() -> None:
    assert lt.percentile([], 95) is None
    assert lt.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert lt.percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0


def test_503_and_transport_errors_count_as_errors_but_429_does_not() -> None:
    stats = lt.summarise("json_query", 2, _results([200, 200, 503, 0, 429]), wall=1.0)
    assert stats.ok == 2
    assert stats.error_rate == 0.4
    assert stats.rate_429 == 0.2
    assert stats.rate_503 == 0.2


def test_a_level_over_the_p95_budget_is_not_sustainable() -> None:
    stats = lt.summarise("json_query", 1, _results([200] * 5, seconds=3.0), wall=1.0)
    lt.judge(stats, BUDGET, 0.01)
    assert not stats.sustainable
    assert "p95" in stats.why_not


def test_a_level_with_errors_over_the_ceiling_is_not_sustainable() -> None:
    stats = lt.summarise("json_query", 1, _results([200] * 9 + [503]), wall=1.0)
    lt.judge(stats, BUDGET, 0.01)
    assert not stats.sustainable


def test_a_level_within_budget_is_sustainable() -> None:
    stats = lt.summarise("json_query", 1, _results([200] * 10), wall=1.0)
    lt.judge(stats, BUDGET, 0.01)
    assert stats.sustainable


def test_max_sustainable_stops_at_the_first_failing_level() -> None:
    def level(c: int, ok: bool) -> object:
        s = lt.summarise("x", c, _results([200]), 1.0)
        s.sustainable = ok
        return s

    levels = [level(1, True), level(2, True), level(4, False), level(8, True)]
    assert lt.max_sustainable(levels) == 2
    assert lt.max_sustainable([level(1, False)]) == 0


def test_stage_means_are_deltas_between_two_scrapes() -> None:
    before = lt.parse_metrics(
        'kb_stage_duration_seconds_sum{stage="retrieve"} 1.0\n'
        'kb_stage_duration_seconds_count{stage="retrieve"} 2.0\n'
    )
    after = lt.parse_metrics(
        'kb_stage_duration_seconds_sum{stage="retrieve"} 4.0\n'
        'kb_stage_duration_seconds_count{stage="retrieve"} 5.0\n'
        "kb_queue_rejected_total 3.0\n"
    )
    means, rejected = lt.stage_means(before, after)
    assert means == {"retrieve": 1.0}
    assert rejected == 3.0


def test_a_managed_database_is_refused_without_the_explicit_flag() -> None:
    url = "postgresql+psycopg://u:p@db.abcdef.supabase.co:5432/postgres"
    with pytest.raises(lt.UnsafeTargetError):
        lt.check_target(url, None, allow_managed=False)
    lt.check_target(url, None, allow_managed=True)


def test_the_local_database_and_a_local_server_are_accepted() -> None:
    lt.check_target(lt.LOCAL_DB, "http://127.0.0.1:8000", allow_managed=False)


def test_a_remote_server_is_refused_without_the_explicit_flag() -> None:
    with pytest.raises(lt.UnsafeTargetError):
        lt.check_target(lt.LOCAL_DB, "https://kb.example.com", allow_managed=False)


def test_the_database_url_never_comes_from_dotenv() -> None:
    assert lt.resolve_database_url(None, {}) == lt.LOCAL_DB
    assert lt.resolve_database_url("x", {"DATABASE_URL": "y"}) == "x"


def test_the_budgets_file_covers_every_scenario_for_both_modes() -> None:
    import json

    budgets = json.loads(lt.BUDGETS.read_text("utf-8"))
    for mode in ("fake", "real"):
        for scenario in lt.SCENARIOS:
            assert budgets[mode][scenario]["p95_seconds"] > 0
    assert 0 < budgets["max_error_rate"] < 1
