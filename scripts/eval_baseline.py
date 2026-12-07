"""Re-run the golden evaluation and gate it against the CURRENT baseline (``make eval-baseline``).

Steps: ``kb eval setup`` (re-ingest the golden corpus), ``kb eval run --concurrency 1`` (one
full run, close to an hour on this CPU) and ``kb eval gate`` against the current baseline
(``eval/baselines/default.json``).
It then prints the command that would set a NEW baseline. It never sets one itself: replacing
a baseline is a deliberate step that belongs in its own commit (D-029).

Needs the real local models (Ollama) and the database in ``DATABASE_URL``. Do not run it from
CI. ``--print-plan`` shows the commands without running them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = Path("eval/reports")
BASELINE = Path("eval/baselines/default.json")


def commands(report_dir: Path | None) -> list[list[str]]:
    """The commands in order; the gate and baseline commands need the new report directory."""
    steps = [
        ["uv", "run", "kb", "eval", "setup"],
        ["uv", "run", "kb", "eval", "run", "--concurrency", "1", "--out", REPORTS.as_posix()],
    ]
    if report_dir is not None:
        steps.append(
            [
                "uv",
                "run",
                "kb",
                "eval",
                "gate",
                "--report",
                report_dir.as_posix(),
                "--baseline",
                BASELINE.as_posix(),
            ]
        )
    return steps


def set_baseline_command(report_dir: Path) -> str:
    """The command that would replace the baseline, as a string to print."""
    return f"uv run kb eval baseline set {report_dir.as_posix()}"


def latest_report_dir(root: Path) -> Path | None:
    """The newest run folder under ``root`` (folder names start with a UTC timestamp)."""
    if not root.is_dir():
        return None
    runs = sorted(p for p in root.iterdir() if p.is_dir() and p.name[:8].isdigit())
    return runs[-1] if runs else None


def main(argv: list[str]) -> int:
    """Run setup, run, gate; print how to set a new baseline. Returns the gate's exit code."""
    if "--print-plan" in argv:
        placeholder = REPORTS / "<new-report-dir>"
        for step in commands(placeholder):
            print(" ".join(step))
        print(set_baseline_command(placeholder))
        return 0
    before = latest_report_dir(ROOT / REPORTS)
    for step in commands(None):
        print(f"\n$ {' '.join(step)}", flush=True)
        if subprocess.run(step, cwd=ROOT, check=False).returncode != 0:
            print("Step failed; stopping.", file=sys.stderr)
            return 1
    report = latest_report_dir(ROOT / REPORTS)
    if report is None or report == before:
        print("The run produced no new report folder.", file=sys.stderr)
        return 1
    rel = REPORTS / report.name
    gate = commands(rel)[-1]
    print(f"\n$ {' '.join(gate)}", flush=True)
    code = subprocess.run(gate, cwd=ROOT, check=False).returncode
    print(f"\nGate against the current baseline: {'PASSED' if code == 0 else 'FAILED'}")
    print("To set a NEW baseline from this run (deliberate; commit it on its own):")
    print(f"  {set_baseline_command(rel)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
