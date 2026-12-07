"""Promote and roll back prompt versions (D-135).

Promotion changes ``prompts/registry.json`` (the active version and its history) and adds the
candidate's hash to ``prompts/registry.lock``, which releases the file: from then on it is
immutable. It needs a promotable comparison report for exactly the active version versus the
candidate, with matching file hashes, produced after the candidate file was last modified. It
never commits; the caller prints the git commands.

The verdict stored in the report is not trusted on its own (audit phase 6, F2): the report must
come from the canonical golden set (``eval/golden/golden.jsonl``, whose hash it records), have
evaluated items and metrics, carry every required condition, and have no failed condition or
failing gated metric.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kb.evaluation.golden import GoldenFormatError, golden_file_hash
from kb.evaluation.prompt_compare import REQUIRED_CONDITIONS, CompareReport, load_compare_report
from kb.generation.prompts import (
    PromptLoadError,
    PromptRegistry,
    parse_prompt_file,
    prompt_file_name,
)

CANONICAL_GOLDEN = Path("eval/golden/golden.jsonl")


class PromotionError(Exception):
    """Raised when a promotion or rollback is refused; the message says why."""


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def check_promotion(
    registry: PromptRegistry,
    name: str,
    version: str,
    report_dir: Path | None,
    golden_path: Path = CANONICAL_GOLDEN,
) -> CompareReport:
    """Verify every promotion precondition and return the report.

    Args:
        golden_path: The canonical golden set; the report must have been run on exactly it.

    Raises:
        PromotionError: no report, a report for other versions or a stale one, hashes that no
            longer match, another golden set, no items or metrics, a missing or failed
            condition, a failing gated metric, or an invalid or already-active candidate.
    """
    if report_dir is None:
        raise PromotionError("A comparison report is required (--report DIR).")
    try:
        active = registry.active(name)
        candidate_path = registry.root / prompt_file_name(name, version)
        candidate = parse_prompt_file(candidate_path)
    except PromptLoadError as exc:
        raise PromotionError(str(exc)) from exc
    if version == active:
        raise PromotionError(f"{name} {version} is already the active version.")
    try:
        report = load_compare_report(report_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise PromotionError(f"Cannot read the comparison report: {exc}") from exc
    if report.prompt_name != name:
        raise PromotionError(f"The report is for prompt '{report.prompt_name}', not '{name}'.")
    if report.a.version != active or report.b.version != version:
        raise PromotionError(
            f"The report compares {report.a.version} -> {report.b.version}; promoting {name} "
            f"{version} needs a report for the active version {active} -> {version}."
        )
    active_sha = parse_prompt_file(registry.root / prompt_file_name(name, active)).meta.sha256
    if report.a.sha256 != active_sha:
        raise PromotionError("The active prompt file differs from the one the report measured.")
    if report.b.sha256 != candidate.meta.sha256:
        raise PromotionError(
            "The candidate file changed after the comparison (hash mismatch); run compare again."
        )
    produced = datetime.fromisoformat(report.timestamp)
    modified = datetime.fromtimestamp(candidate_path.stat().st_mtime, UTC)
    if produced < modified:
        raise PromotionError(
            "The report is older than the candidate file's last modification; run compare again."
        )
    _check_report_contents(report, golden_path)
    return report


def _check_report_contents(report: CompareReport, golden_path: Path) -> None:
    """Re-derive the verdict from the report's contents instead of its stored flag (F2)."""
    try:
        canonical = golden_file_hash(golden_path)
    except (OSError, ValueError, GoldenFormatError) as exc:
        raise PromotionError(f"Cannot read the canonical golden set {golden_path}: {exc}") from exc
    if report.golden_hash != canonical:
        raise PromotionError(
            f"The report was run on another golden set ({report.golden_hash[:8]}); promotion "
            f"needs a comparison on {_display(golden_path)} ({canonical[:8]})."
        )
    if report.n_items < 1 or not report.metrics:
        raise PromotionError("The report has no evaluated items or no metrics.")
    present = {c.name for c in report.conditions}
    missing = [c for c in REQUIRED_CONDITIONS if c not in present]
    if missing:
        raise PromotionError("The report is missing required conditions: " + ", ".join(missing))
    failed = [c.name for c in report.conditions if not c.passed]
    regressed = [m.metric for m in report.metrics if m.gated and m.status == "FAIL"]
    failed += [f"{metric} (gated, FAIL)" for metric in regressed]
    if failed or not report.promotable:
        raise PromotionError("The report is not promotable: " + (", ".join(failed) or "verdict"))


def promote(
    registry: PromptRegistry, name: str, version: str, report_dir: Path | None, operator: str
) -> dict[str, Any]:
    """Make ``version`` the active version of ``name`` and release its file.

    Returns:
        The history entry written to ``registry.json``.

    Raises:
        PromotionError: see :func:`check_promotion`.
    """
    check_promotion(registry, name, version, report_dir)
    registry.release(name, version)
    return registry.activate(
        name,
        version,
        action="promote",
        report=_display(report_dir) if report_dir is not None else None,
        operator=operator,
    )


def rollback_target(registry: PromptRegistry, name: str) -> str:
    """The version a rollback would reactivate (the one the active version replaced)."""
    active = registry.active(name)
    for entry in reversed(registry.history(name)):
        if entry.get("action") != "rollback" and entry.get("to") == active:
            previous = entry.get("from")
            if previous:
                return str(previous)
            break
    raise PromotionError(f"{name} {active} has no earlier promoted version to roll back to.")


def rollback(registry: PromptRegistry, name: str, operator: str) -> dict[str, Any]:
    """Reactivate the previous promoted version and record it in the history.

    Raises:
        PromotionError: nothing earlier to return to, or the earlier file is missing or edited.
    """
    target = rollback_target(registry, name)
    try:
        registry.get(name, target)  # verifies the file exists and still matches the lock
    except PromptLoadError as exc:
        raise PromotionError(f"Cannot roll back to {name} {target}: {exc}") from exc
    return registry.activate(name, target, action="rollback", report=None, operator=operator)
