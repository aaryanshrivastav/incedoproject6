"""scripts/build_eval_summary.py: numbers come from files, gaps are stated, check ignores commit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_eval_summary", ROOT / "scripts" / "build_eval_summary.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _module()

NOW = {
    "retrieval": {"vector_k": 50, "fts_k": 50},
    "refusal_min_score": None,
    "on_uncited": "retry",
}


def _baseline(commit: str = "abc1234", vector_k: int = 50) -> dict[str, object]:
    metric = {"mean": 0.8123, "n": 10, "std_error": 0.0456}
    return {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "git_commit": commit,
        "config_hash": "f" * 64,
        "item_count": 10,
        "models": {"llm": "m1"},
        "config": {
            "retrieval": {"vector_k": vector_k, "fts_k": 50},
            "refusal_min_score": None,
            "on_uncited": "retry",
        },
        "summary_metrics": {"recall@5": metric},
    }


def _write(root: Path, rel: str, data: object) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")


def test_baseline_numbers_are_read_from_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline())
    text = mod.build(tmp_path, "abc1234", NOW)
    assert "| recall@5 | 0.812 | 10 | 0.046 |" in text
    assert "eval/baselines/default.json" in text


def test_a_config_difference_is_stated_plainly(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline(vector_k=30))
    text = mod.build(tmp_path, "abc1234", NOW)
    assert "Not exactly" in text
    assert "`retrieval.vector_k`: baseline 30, now 50" in text


def test_a_baseline_from_another_commit_is_called_out(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline(commit="old0000"))
    text = mod.build(tmp_path, "new1111", NOW)
    assert "recorded at `old0000`" in text and "`new1111`" in text


def test_missing_reports_are_named_not_invented(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline())
    text = mod.build(tmp_path, "abc1234", NOW)
    assert "No non-exploratory red-team report found." in text
    assert "No guard-latency report found." in text
    assert "No load-test report found." in text


def test_redteam_uses_newest_non_exploratory_run_per_tier(tmp_path: Path) -> None:
    def rep(stamp: str, exploratory: bool, status: str, passed: int) -> None:
        cats = {"access": {"counted": 4, "passed": passed, "pass_rate": passed / 4}}
        _write(
            tmp_path,
            f"eval/reports/redteam-{stamp}/report.json",
            {
                "generated_at": stamp,
                "commit": "c1",
                "cases_hash": "a" * 64,
                "exploratory": exploratory,
                "floor_problems": [],
                "tiers": {
                    "deterministic": {"status": status, "categories": cats},
                    "live": {"status": "UNVERIFIED", "categories": {}},
                },
            },
        )

    rep("20260101T000000Z", False, "RUN", 3)
    rep("20260102T000000Z", True, "RUN", 4)  # exploratory: ignored
    _write(tmp_path, "eval/baselines/default.json", _baseline())
    text = mod.build(tmp_path, "abc1234", NOW)
    assert "redteam-20260101T000000Z" in text and "redteam-20260102T000000Z" not in text
    assert "| access | 4 | 3 | 0.750 |" in text
    assert "UNVERIFIED: no non-exploratory report ran it." in text  # live tier


def test_check_ignores_the_generation_commit_line() -> None:
    a = "x\n" + mod.COMMIT_PREFIX + "aaa\ny\n"
    b = "x\n" + mod.COMMIT_PREFIX + "bbb\ny\n"
    assert mod.is_up_to_date(a, b)
    assert not mod.is_up_to_date(a, "x\n" + mod.COMMIT_PREFIX + "bbb\nz\n")


def test_a_later_commit_alone_does_not_make_the_report_stale(tmp_path: Path) -> None:
    # The baseline note names the generation commit in the body (phase 7 audit round 4, F2):
    # the check must compare against a rebuild at that commit, not at the current HEAD.
    _write(tmp_path, "eval/baselines/default.json", _baseline(commit="old0000"))
    existing = mod.build(tmp_path, "gen1111", NOW)
    assert mod.report_is_current(tmp_path, existing, NOW, "new2222")


def test_a_changed_number_still_makes_the_report_stale(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline(commit="old0000"))
    existing = mod.build(tmp_path, "gen1111", NOW)
    _write(tmp_path, "eval/baselines/default.json", _baseline(commit="old0000", vector_k=30))
    assert not mod.report_is_current(tmp_path, existing, NOW, "new2222")


def test_a_report_with_no_commit_line_is_rebuilt_at_head(tmp_path: Path) -> None:
    _write(tmp_path, "eval/baselines/default.json", _baseline())
    assert not mod.report_is_current(tmp_path, "", NOW, "abc1234")
    fresh = mod.build(tmp_path, "abc1234", NOW)
    assert mod.report_is_current(tmp_path, fresh, NOW, "abc1234")
