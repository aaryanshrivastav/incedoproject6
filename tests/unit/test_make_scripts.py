"""7.1: the scripts behind ``make db-migrate`` and ``make eval-baseline``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_baseline = _load("eval_baseline")
db_migrate = _load("db_migrate")


def test_eval_baseline_runs_setup_then_a_single_concurrency_run_then_the_gate() -> None:
    steps = eval_baseline.commands(Path("eval/reports/20261207T000000Z-abc"))
    joined = [" ".join(s) for s in steps]
    assert joined[0].endswith("kb eval setup")
    assert "kb eval run --concurrency 1" in joined[1]
    assert "kb eval gate --report eval/reports/20261207T000000Z-abc" in joined[2]
    assert "--baseline eval/baselines/default.json" in joined[2]


def test_eval_baseline_never_sets_a_baseline_itself() -> None:
    steps = eval_baseline.commands(Path("eval/reports/x"))
    assert not any("baseline" in s and "set" in s for s in (" ".join(c) for c in steps))
    assert eval_baseline.set_baseline_command(Path("eval/reports/x")).startswith(
        "uv run kb eval baseline set"
    )


def test_print_plan_runs_nothing_and_shows_the_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert eval_baseline.main(["--print-plan"]) == 0
    out = capsys.readouterr().out
    assert "kb eval setup" in out and "kb eval baseline set" in out


def test_latest_report_dir_picks_the_newest_timestamped_folder(tmp_path: Path) -> None:
    for name in ("20261125T192135Z-a", "20261203T200053Z-b", "notes"):
        (tmp_path / name).mkdir()
    (tmp_path / "20269999T000000Z-file").write_text("x", encoding="utf-8")  # a file, ignored
    assert eval_baseline.latest_report_dir(tmp_path) == tmp_path / "20261203T200053Z-b"
    assert eval_baseline.latest_report_dir(tmp_path / "missing") is None


def test_the_makefile_has_the_new_targets() -> None:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("db-migrate:", "eval-baseline:", "perf:"):
        assert target in text
    assert "scripts/db_migrate.py" in text and "scripts/eval_baseline.py" in text


def test_db_migrate_refuses_a_non_local_test_database(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "db_migrate.py")],
        env={**__import__("os").environ, "TEST_DATABASE_URL": "postgresql://u:p@db.example.com/x"},
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 2
    assert "not this machine" in result.stderr
