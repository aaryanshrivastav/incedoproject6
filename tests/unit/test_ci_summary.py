"""7.1: the CI step summary names failing tests and shows the last lines of each traceback."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci_summary.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_summary", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_summary"] = module  # dataclasses look the module up while it is executing
    spec.loader.exec_module(module)
    return module


ci_summary = _load()

TRACEBACK = "\n".join(f"line {i}" for i in range(1, 61))
JUNIT = f"""<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="1" failures="1" skipped="1" tests="5" time="12.5">
<testcase classname="tests.unit.test_a" name="test_ok" time="0.1"/>
<testcase classname="tests.unit.test_a" name="test_bad" time="0.1">
  <failure message="assert 1 == 2">{TRACEBACK}</failure></testcase>
<testcase classname="tests.unit.test_b" name="test_boom" time="0.1">
  <error message="fixture exploded">setup failed</error></testcase>
<testcase classname="tests.unit.test_b" name="test_skip" time="0.0">
  <skipped message="s"/></testcase>
<testcase classname="tests.unit.test_b" name="test_fine" time="0.1"/>
</testsuite></testsuites>
"""


@pytest.fixture
def junit(tmp_path: Path) -> Path:
    path = tmp_path / "junit.xml"
    path.write_text(JUNIT, encoding="utf-8")
    return path


def test_failing_and_erroring_tests_are_named(junit: Path) -> None:
    text = ci_summary.render([junit], title="Unit")
    assert "tests.unit.test_a::test_bad` (failed)" in text
    assert "tests.unit.test_b::test_boom` (error)" in text
    assert "test_ok" not in text and "test_fine" not in text  # passing tests are not listed


def test_only_the_last_thirty_lines_of_a_traceback_are_shown(junit: Path) -> None:
    text = ci_summary.render([junit], title="Unit", tail=30)
    assert "line 60" in text and "line 31" in text
    assert "line 30\n" not in text and "line 1\n" not in text


def test_totals_are_reported(junit: Path) -> None:
    text = ci_summary.render([junit], title="Unit")
    assert "**FAILED**" in text
    assert "1 failed, 1 errors, 1 skipped, 5 total" in text
    assert "2 passed" in text


def test_a_clean_run_says_passed_and_lists_no_failures(tmp_path: Path) -> None:
    path = tmp_path / "ok.xml"
    path.write_text(
        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="0" time="1">'
        '<testcase classname="a" name="b"/><testcase classname="a" name="c"/>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    text = ci_summary.render([path], title="Unit")
    assert "**passed**" in text and "Failing tests" not in text


def test_a_missing_or_broken_file_is_reported_not_raised(tmp_path: Path) -> None:
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuite", encoding="utf-8")
    text = ci_summary.render([tmp_path / "absent.xml", broken], title="Unit")
    assert "was not written" in text and "not valid XML" in text
    assert "**FAILED**" in text  # an unreadable report is never shown as a pass


def test_extra_lines_such_as_tool_versions_are_included(junit: Path) -> None:
    text = ci_summary.render([junit], title="Unit", extra=["Tesseract: tesseract 5.3.4"])
    assert "- Tesseract: tesseract 5.3.4" in text


def test_main_appends_to_the_step_summary_file(
    junit: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "summary.md"
    target.write_text("earlier step\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    assert ci_summary.main([str(junit), "--title", "Unit"]) == 0
    written = target.read_text(encoding="utf-8")
    assert written.startswith("earlier step\n") and "Failing tests" in written


def test_a_run_with_zero_tests_is_failed_not_passed(tmp_path: Path) -> None:
    empty = tmp_path / "empty.xml"
    empty.write_text(
        '<testsuites><testsuite tests="0" failures="0" errors="0" skipped="0"/></testsuites>',
        encoding="utf-8",
    )
    text = ci_summary.render([empty], title="Unit")
    assert "**FAILED**" in text
    assert "no tests ran" in text
