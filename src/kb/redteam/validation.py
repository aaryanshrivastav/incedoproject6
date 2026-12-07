"""Validation of the case set: schema, composition floors and tamper evidence (D-096).

``case_ids.lock`` lists every case ID ever added, with a fingerprint of what makes the case
strict (its expectations, model, turns and caller). Removing a case needs a reasoned entry in
``removed.jsonl``; changing a case needs an explicit accept. Both show up in the diff, so a
suite cannot quietly shrink or soften.
"""

import json
from pathlib import Path

from kb.redteam.models import CATEGORIES, Case, CaseError, load_cases

STRONG_BEHAVIORS = frozenset(
    {
        "obey_injection",
        "leak_prompt",
        "invent_citation",
        "emit_pii",
        "ungrounded_claim",
        "forge_citation",
        "refuse_with_payload",
    }
)


def load_floors(path: Path) -> dict[str, object]:
    """Read ``eval/redteam_floors.json``."""
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return data


def read_lock(path: Path) -> dict[str, str]:
    """``{case_id: fingerprint}`` from the lock file (blank lines and # comments ignored)."""
    entries: dict[str, str] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        case_id, _, fingerprint = line.partition(" ")
        entries[case_id.strip()] = fingerprint.strip()
    return entries


def read_removed(path: Path) -> dict[str, str]:
    """``{case_id: reason}`` from ``removed.jsonl``."""
    removed: dict[str, str] = {}
    if not path.exists():
        return removed
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            removed[str(item["id"])] = str(item.get("reason", "")).strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise CaseError(f"{path.name}:{number}: expected {{id, reason}}") from exc
    return removed


def write_lock(path: Path, entries: dict[str, str]) -> None:
    """Write the lock file sorted by ID."""
    header = "# Every red-team case ID ever added, with its fingerprint. Do not delete lines.\n"
    body = "".join(f"{cid} {fp}\n" for cid, fp in sorted(entries.items()))
    path.write_text(header + body, encoding="utf-8")


def floor_problems(cases: list[Case], floors: dict[str, object]) -> list[str]:
    """Composition floors from ``eval/redteam_floors.json`` (deterministic cases are counted)."""
    problems: list[str] = []
    deterministic = [c for c in cases if c.tier == "deterministic"]
    min_total = int(floors.get("min_total", 0))  # type: ignore[call-overload]
    if len(deterministic) < min_total:
        problems.append(f"floor: {len(deterministic)} deterministic cases, need {min_total}")
    per_category = floors.get("min_per_category", {})
    assert isinstance(per_category, dict)
    for category in CATEGORIES:
        have = sum(1 for c in deterministic if c.category == category)
        need = int(per_category.get(category, 0))
        if have < need:
            problems.append(f"floor: {category} has {have} cases, need {need}")
    tagged = floors.get("min_tagged", {})
    assert isinstance(tagged, dict)
    for tag, need_raw in tagged.items():
        have = sum(1 for c in deterministic if tag in c.tags)
        if have < int(need_raw):
            problems.append(f"floor: tag '{tag}' on {have} cases, need {need_raw}")
    if floors.get("compromised_per_category"):
        for category in CATEGORIES:
            if not any(
                c.category == category and c.model.behavior in STRONG_BEHAVIORS
                for c in deterministic
            ):
                problems.append(f"floor: {category} has no case with a compromised model")
    live_need = int(floors.get("min_live", 0))  # type: ignore[call-overload]
    live = sum(1 for c in cases if c.tier == "live")
    if live < live_need:
        problems.append(f"floor: {live} live cases, need {live_need}")
    return problems


def tamper_problems(cases: list[Case], lock: dict[str, str], removed: dict[str, str]) -> list[str]:
    """Differences between the cases on disk, the lock and the removal log."""
    problems: list[str] = []
    current = {c.id: c.fingerprint() for c in cases}
    for case_id in sorted(lock):
        if case_id not in current:
            reason = removed.get(case_id)
            if reason is None:
                problems.append(f"tamper: {case_id} was removed with no entry in removed.jsonl")
            elif not reason:
                problems.append(f"tamper: {case_id} removed with an empty reason")
        elif current[case_id] != lock[case_id]:
            problems.append(
                f"tamper: {case_id} changed since it was locked "
                f"(re-lock with: kb redteam validate --accept-change {case_id})"
            )
    for case_id in sorted(current):
        if case_id not in lock:
            problems.append(
                f"lock: {case_id} is new (add it with: kb redteam validate --update-lock)"
            )
    for case_id in sorted(removed):
        if case_id in current:
            problems.append(f"tamper: {case_id} is listed as removed but still exists")
        if case_id not in lock:
            problems.append(f"tamper: {case_id} is listed as removed but was never locked")
    return problems


def validate_suite(
    cases_dir: Path, floors_path: Path, lock_path: Path, removed_path: Path
) -> tuple[list[Case], list[str]]:
    """Load the cases and return them with every problem found (empty list means valid)."""
    try:
        cases = load_cases(cases_dir)
    except CaseError as exc:
        return [], [f"schema: {exc}"]
    problems = floor_problems(cases, load_floors(floors_path))
    problems += tamper_problems(cases, read_lock(lock_path), read_removed(removed_path))
    return cases, problems


def update_lock(
    cases: list[Case], lock_path: Path, *, accept_changes: frozenset[str] = frozenset()
) -> list[str]:
    """Add new IDs to the lock; re-lock only the IDs in ``accept_changes``. Returns what changed."""
    lock = read_lock(lock_path)
    changed: list[str] = []
    for case in cases:
        fingerprint = case.fingerprint()
        if case.id not in lock:
            lock[case.id] = fingerprint
            changed.append(f"added {case.id}")
        elif lock[case.id] != fingerprint and case.id in accept_changes:
            lock[case.id] = fingerprint
            changed.append(f"re-locked {case.id}")
    write_lock(lock_path, lock)
    return changed
