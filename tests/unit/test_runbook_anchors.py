"""Every alert's runbook anchor exists, and the runbook index lists every alert (7.4)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "ops" / "prometheus" / "rules.yml"
RUNBOOK = ROOT / "docs" / "RUNBOOK.md"


def _slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    found: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if match:
            found.add(_slug(match.group(1)))
    return found


def _alerts() -> list[tuple[str, str]]:
    data = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    out: list[tuple[str, str]] = []
    for group in data["groups"]:
        for rule in group["rules"]:
            if "alert" in rule:
                out.append((rule["alert"], rule["annotations"]["runbook"]))
    return out


def test_there_are_alerts_to_check() -> None:
    assert len(_alerts()) >= 14


@pytest.mark.parametrize(("alert", "runbook"), _alerts(), ids=lambda v: str(v))
def test_each_alert_runbook_annotation_points_at_an_existing_heading(
    alert: str, runbook: str
) -> None:
    file_part, _, anchor = runbook.partition("#")
    target = ROOT / file_part
    assert target.is_file(), f"{alert}: {file_part} does not exist"
    assert anchor, f"{alert}: the runbook annotation has no #anchor"
    assert anchor in _anchors(target), f"{alert}: no heading '{anchor}' in {file_part}"


@pytest.mark.parametrize(("alert", "runbook"), _alerts(), ids=lambda v: str(v))
def test_the_runbook_index_links_each_alert_to_the_same_section(alert: str, runbook: str) -> None:
    text = RUNBOOK.read_text(encoding="utf-8")
    name = Path(runbook.partition("#")[0]).name
    anchor = runbook.partition("#")[2]
    assert f"| {alert} |" in text, f"{alert} is missing from docs/RUNBOOK.md"
    assert f"]({name}#{anchor})" in text, f"{alert}: docs/RUNBOOK.md does not link {name}#{anchor}"


def test_every_relative_link_in_the_runbook_resolves() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#\s]+\.md)(?:#([^)\s]+))?\)", text):
        path = RUNBOOK.parent / target[0]
        assert path.is_file(), f"broken link: {target[0]}"
        if target[1]:
            assert target[1] in _anchors(path), f"broken anchor: {target[0]}#{target[1]}"


def test_the_runbook_covers_the_operational_tasks() -> None:
    anchors = _anchors(RUNBOOK)
    for required in (
        "backup-and-restore", "migrations", "rotating-secrets", "guest-data", "caches",
        "models", "changing-the-embedding-model", "changing-a-prompt",
    ):  # fmt: skip
        assert required in anchors, f"RUNBOOK.md has no '{required}' section"
