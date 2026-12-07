"""Promote and roll back prompt versions (D-135).

Promotion changes ``prompts/registry.json`` (the active version and its history) and adds the
candidate's hash to ``prompts/registry.lock``, which releases the file: from then on it is
immutable. It needs a promotable comparison report for exactly the active version versus the
candidate, with matching file hashes, produced after the candidate file was last modified. It
never commits; the caller prints the git commands.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kb.evaluation.prompt_compare import CompareReport, load_compare_report
from kb.generation.prompts import (
    PromptLoadError,
    PromptRegistry,
    parse_prompt_file,
    prompt_file_name,
)


class PromotionError(Exception):
    """Raised when a promotion or rollback is refused; the message says why."""


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def check_promotion(
    registry: PromptRegistry, name: str, version: str, report_dir: Path | None
) -> CompareReport:
    """Verify every promotion precondition and return the report.

    Raises:
        PromotionError: no report, a report for other versions or a stale one, hashes that no
            longer match, a non-promotable verdict, or an invalid or already-active candidate.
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
    if not report.promotable:
        failed = [c.name for c in report.conditions if not c.passed]
        raise PromotionError("The report is not promotable: " + ", ".join(failed))
    return report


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
