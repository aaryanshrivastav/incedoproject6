"""Write a readable test-failure summary for GitHub Actions from JUnit XML files (7.1).

A red CI run is only useful if you can see why without signing in to read the raw log. This
script reads the JUnit files pytest wrote (``--junitxml``) and prints Markdown with the totals,
the name of every failing or erroring test and the last lines of each traceback. In CI the output
goes to ``$GITHUB_STEP_SUMMARY``; locally it goes to standard output.

Usage:
    python scripts/ci_summary.py reports/junit-unit.xml [more.xml ...] [--title TEXT]
        [--tail 30] [--extra "Tesseract: tesseract 5.3.4"]

Exit status is always 0: the test step already decides pass or fail, this only reports.
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET  # noqa: S405 - the files are written by our own pytest run
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TAIL = 30
MAX_FAILURES_SHOWN = 40


@dataclass
class Failure:
    """One failing or erroring test."""

    name: str
    kind: str  # "failed" or "error"
    message: str
    tail: list[str]


@dataclass
class Totals:
    """Counts over every JUnit file."""

    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    time: float = 0.0


def _tail(text: str, count: int) -> list[str]:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return lines[-count:]


def parse_junit(path: Path, tail: int = DEFAULT_TAIL) -> tuple[Totals, list[Failure]]:
    """Read one JUnit file.

    Returns:
        The totals and the failing tests with the last ``tail`` lines of each traceback.

    Raises:
        ET.ParseError: the file is not valid XML (the caller reports it).
    """
    root = ET.parse(path).getroot()  # noqa: S314
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = Totals()
    failures: list[Failure] = []
    for suite in suites:
        totals.tests += int(suite.get("tests", 0))
        totals.failures += int(suite.get("failures", 0))
        totals.errors += int(suite.get("errors", 0))
        totals.skipped += int(suite.get("skipped", 0))
        totals.time += float(suite.get("time", 0.0))
        for case in suite.iter("testcase"):
            for kind in ("failure", "error"):
                node = case.find(kind)
                if node is None:
                    continue
                name = f"{case.get('classname', '')}::{case.get('name', '')}".strip(":")
                failures.append(
                    Failure(
                        name=name,
                        kind="failed" if kind == "failure" else "error",
                        message=(node.get("message") or "").strip().splitlines()[0][:300]
                        if (node.get("message") or "").strip()
                        else "",
                        tail=_tail(node.text or "", tail),
                    )
                )
    return totals, failures


def render(
    files: list[Path], *, title: str, tail: int = DEFAULT_TAIL, extra: list[str] | None = None
) -> str:
    """Markdown for the step summary."""
    out: list[str] = [f"## {title}", ""]
    for line in extra or []:
        out.append(f"- {line}")
    if extra:
        out.append("")
    total = Totals()
    failures: list[Failure] = []
    unreadable: list[str] = []
    for path in files:
        if not path.exists():
            unreadable.append(f"`{path}` was not written (the run may have crashed before pytest)")
            continue
        try:
            t, f = parse_junit(path, tail)
        except ET.ParseError as exc:
            unreadable.append(f"`{path}` is not valid XML: {exc}")
            continue
        total.tests += t.tests
        total.failures += t.failures
        total.errors += t.errors
        total.skipped += t.skipped
        total.time += t.time
        failures.extend(f)
    passed = total.tests - total.failures - total.errors - total.skipped
    status = "FAILED" if failures or unreadable or total.tests == 0 else "passed"
    out.append(
        f"**{status}**: {passed} passed, {total.failures} failed, {total.errors} errors, "
        f"{total.skipped} skipped, {total.tests} total in {total.time:.0f} s"
    )
    out.append("")
    if total.tests == 0 and not unreadable:
        out.append("- WARNING: no tests ran, so this run proves nothing")
    for line in unreadable:
        out.append(f"- WARNING: {line}")
    if unreadable:
        out.append("")
    if failures:
        out.append("### Failing tests")
        out.append("")
        for item in failures:
            out.append(f"- `{item.name}` ({item.kind})")
        out.append("")
        out.append(f"### Last {tail} lines of each traceback")
        out.append("")
        for item in failures[:MAX_FAILURES_SHOWN]:
            out.append(f"<details><summary><code>{item.name}</code></summary>")
            out.append("")
            out.append("```")
            out.extend(item.tail or [item.message or "(no traceback recorded)"])
            out.append("```")
            out.append("</details>")
            out.append("")
        if len(failures) > MAX_FAILURES_SHOWN:
            out.append(f"... and {len(failures) - MAX_FAILURES_SHOWN} more (see the artifact).")
            out.append("")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Entry point: write the summary to ``$GITHUB_STEP_SUMMARY`` (appending) or stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--title", default="Test results")
    parser.add_argument("--tail", type=int, default=DEFAULT_TAIL)
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args(argv)
    text = render(args.files, title=args.title, tail=args.tail, extra=args.extra)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
