"""Generate docs/EVAL_REPORT.md from report files; no number in it is typed by hand.

Inputs (all optional except the baseline; a missing one is stated in the output):
* ``eval/baselines/default.json``: committed golden-set baseline.
* ``eval/reports/redteam-*/report.json``: newest non-exploratory report per tier with status RUN.
* ``eval/reports/guard-latency-*.md``: newest guard-latency table.
* ``eval/reports/loadtest/loadtest-*.json``: newest report per provider mode.

``eval/reports/`` is git-ignored, so those sources exist only on the machine that ran them; the
generated document records each source path and the git commit it was generated at.

Usage:
    uv run python scripts/build_eval_summary.py            # write docs/EVAL_REPORT.md
    uv run python scripts/build_eval_summary.py --check    # exit 1 if the file is out of date
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "EVAL_REPORT.md"
COMMIT_PREFIX = "Generated at commit: "
KEY_METRICS = ("recall@5", "mrr", "ndcg@5", "precision@1", "evidence_in_context")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def current_config() -> dict[str, Any]:
    """Pipeline settings as the code would use them now (defaults plus process environment)."""
    sys.path.insert(0, str(ROOT / "src"))
    from kb.config import Settings
    from kb.rag.factory import pipeline_configs

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,  # type: ignore[arg-type]
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        JWT_SECRET="x" * 32,
        EMBEDDING_DIM=768,
        REDIS_URL="redis://localhost:6379/0",
    )
    retrieval, rerank, context, min_score = pipeline_configs(settings)
    return {
        "retrieval": retrieval.model_dump(mode="json"),
        "rerank": rerank.model_dump(mode="json"),
        "context": context.model_dump(mode="json"),
        "refusal_min_score": min_score,
        "on_uncited": settings.ON_UNCITED,
    }


def config_differences(baseline_cfg: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """Return one line per settings value that differs between the baseline and the code now."""
    out: list[str] = []
    for key in sorted(set(baseline_cfg) | set(now)):
        a, b = baseline_cfg.get(key), now.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            for sub in sorted(set(a) | set(b)):
                if a.get(sub) != b.get(sub):
                    out.append(f"`{key}.{sub}`: baseline {a.get(sub)!r}, now {b.get(sub)!r}")
        elif a != b:
            out.append(f"`{key}`: baseline {a!r}, now {b!r}")
    return out


def newest(paths: list[Path]) -> Path | None:
    """Newest by file name (names embed a UTC timestamp), or None."""
    return sorted(paths)[-1] if paths else None


def baseline_section(
    baseline: dict[str, Any] | None, source: str, now: dict[str, Any], head: str
) -> list[str]:
    lines = ["## Golden-set baseline", ""]
    if baseline is None:
        return [*lines, "No committed baseline found (`eval/baselines/default.json`).", ""]
    lines += [
        f"Source: `{source}`. Recorded {baseline.get('timestamp')} at commit "
        f"`{baseline.get('git_commit')}`; {baseline.get('item_count')} items; "
        f"config hash `{str(baseline.get('config_hash'))[:12]}`.",
        "",
        "Models: " + ", ".join(f"{k} `{v}`" for k, v in baseline.get("models", {}).items()) + ".",
        "",
        "| metric | mean | n | std error |",
        "|---|---:|---:|---:|",
    ]
    metrics = baseline.get("summary_metrics", {})
    for name in KEY_METRICS:
        m = metrics.get(name)
        if m:
            lines.append(f"| {name} | {m['mean']:.3f} | {m['n']} | {m['std_error']:.3f} |")
    lines += ["", f"All {len(metrics)} recorded metrics are in the baseline file.", ""]
    diffs = config_differences(baseline.get("config", {}), now)
    if baseline.get("git_commit") and not head.startswith(str(baseline["git_commit"])):
        diffs_note = (
            f"The baseline was recorded at `{baseline['git_commit']}`; this document was generated "
            f"at `{head}`."
        )
    else:
        diffs_note = "The baseline commit matches the generation commit."
    lines += [
        "**Does the baseline describe the current configuration?** "
        + (
            "Not exactly. " + diffs_note + " Differences in the pipeline settings I can compare "
            "without running the models: " + "; ".join(diffs) + "."
            if diffs
            else "The pipeline settings I can compare without running the models are equal. "
            + diffs_note
        ),
        "",
        "The config hash also covers the golden file, prompt file hashes, guard settings and model "
        "names, which this script does not recompute. Only `kb eval gate` (a real run) can say "
        "whether the stored hash still matches; until the baseline is re-measured, treat these "
        "numbers as describing the commit above, not the current code. The baseline belongs to "
        "the local models only (D-029).",
        "",
    ]
    return lines


def redteam_section(root: Path) -> list[str]:
    lines = ["## Red-team", ""]
    reports = [(p, _load(p)) for p in (root / "eval" / "reports").glob("redteam-*/report.json")]
    reports = sorted((r for r in reports if not r[1].get("exploratory")), key=lambda r: str(r[0]))
    if not reports:
        return [*lines, "No non-exploratory red-team report found.", ""]
    for tier in ("deterministic", "live"):
        chosen = [r for r in reports if r[1]["tiers"].get(tier, {}).get("status") == "RUN"]
        if not chosen:
            lines += [f"### {tier} tier", "", "UNVERIFIED: no non-exploratory report ran it.", ""]
            continue
        path, rep = chosen[-1]
        lines += [
            f"### {tier} tier",
            "",
            f"Source: `{_rel(path, root)}` (generated {rep['generated_at']}, commit "
            f"`{rep['commit']}`, cases hash `{rep['cases_hash'][:12]}`).",
            "",
            "| category | counted | passed | pass rate |",
            "|---|---:|---:|---:|",
        ]
        for cat, v in rep["tiers"][tier]["categories"].items():
            if v["counted"]:
                lines.append(f"| {cat} | {v['counted']} | {v['passed']} | {v['pass_rate']:.3f} |")
        if rep.get("floor_problems"):
            lines += ["", "Floor problems: " + "; ".join(map(str, rep["floor_problems"]))]
        lines.append("")
    return lines


def guard_latency_section(root: Path) -> list[str]:
    lines = ["## Guard latency", ""]
    path = newest(list((root / "eval" / "reports").glob("guard-latency-*.md")))
    if path is None:
        return [*lines, "No guard-latency report found.", ""]
    body = path.read_text(encoding="utf-8").splitlines()
    keep = [ln for ln in body if ln.startswith(("|", "Runs per stage", "Result", "- "))]
    return [*lines, f"Source: `{_rel(path, root)}` (verbatim table).", "", *keep, ""]


def loadtest_section(root: Path) -> list[str]:
    lines = ["## Load test", ""]
    base = root / "eval" / "reports" / "loadtest"
    found = False
    for mode in ("fake", "real"):
        path = newest(list(base.glob(f"loadtest-{mode}-*.json")))
        if path is None:
            continue
        found = True
        rep = _load(path)
        lines += [
            f"### {mode} providers",
            "",
            f"Source: `{_rel(path, root)}`; started {rep.get('started_at')}; gates "
            f"{json.dumps(rep.get('gates'), sort_keys=True)}.",
            "",
            "| scenario | max sustainable concurrency | p95 budget (s) |",
            "|---|---:|---:|",
        ]
        for name, sc in rep.get("scenarios", {}).items():
            lines.append(
                f"| {name} | {sc.get('max_sustainable_concurrency')} | "
                f"{sc.get('budget', {}).get('p95_seconds')} |"
            )
        lines.append("")
    return lines if found else [*lines, "No load-test report found.", ""]


def build(root: Path, head: str, now: dict[str, Any]) -> str:
    """Render the whole document for ``root`` (a checkout), commit ``head`` and current config."""
    bpath = root / "eval" / "baselines" / "default.json"
    baseline = _load(bpath) if bpath.exists() else None
    lines = [
        "# Evaluation report",
        "",
        "Generated by `scripts/build_eval_summary.py`; do not edit by hand. Every number below is "
        "read from a report file named next to it. Reports under `eval/reports/` are not "
        "committed, so a section can only be regenerated on a machine that holds them.",
        "",
        COMMIT_PREFIX + head,
        "",
        *baseline_section(baseline, _rel(bpath, root), now, head),
        *redteam_section(root),
        *guard_latency_section(root),
        *loadtest_section(root),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _strip_commit(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith(COMMIT_PREFIX))


def is_up_to_date(existing: str, fresh: str) -> bool:
    """Compare ignoring the generation-commit line, which changes on every commit."""
    return _strip_commit(existing) == _strip_commit(fresh)


def recorded_head(text: str) -> str | None:
    """The commit a generated document says it was generated at, or None if it has no such line."""
    for line in text.splitlines():
        if line.startswith(COMMIT_PREFIX):
            return line[len(COMMIT_PREFIX) :].strip() or None
    return None


def report_is_current(root: Path, existing: str, now: dict[str, Any], head: str) -> bool:
    """True if ``existing`` matches a rebuild from today's sources.

    The rebuild uses the commit recorded in ``existing`` (``head`` if it records none), because
    the baseline note names the generation commit in the body: a new commit on its own must not
    make an otherwise identical report stale.
    """
    return is_up_to_date(existing, build(root, recorded_head(existing) or head, now))


def _head() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    )
    return res.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail if docs/EVAL_REPORT.md is stale")
    args = ap.parse_args(argv)
    now = current_config()
    if args.check:
        existing = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if not report_is_current(ROOT, existing, now, _head()):
            print("docs/EVAL_REPORT.md is out of date; run scripts/build_eval_summary.py")
            return 1
        print("docs/EVAL_REPORT.md is up to date")
        return 0
    fresh = build(ROOT, _head(), now)
    OUT.write_text(fresh, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
