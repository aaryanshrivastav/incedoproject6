"""Every workflow declares least-privilege permissions, concurrency and timeouts (7.4, D-158)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
FILES = sorted(WORKFLOWS.glob("*.yml"))
EXPECTED = {
    "ci.yml", "web.yml", "redteam.yml", "eval.yml", "observability.yml", "security.yml",
    "docker.yml", "quickstart.yml", "prompt-compare.yml",
}  # fmt: skip
WRITE_OK: dict[tuple[str, str], dict[str, str]] = {}  # no job may hold more than contents: read


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_every_expected_workflow_exists() -> None:
    assert EXPECTED <= {p.name for p in FILES}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_a_workflow_sets_top_level_read_only_permissions(path: Path) -> None:
    perms = _load(path).get("permissions")
    assert perms == {"contents": "read"}, f"{path.name} must set permissions: contents: read"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_a_workflow_has_a_concurrency_group(path: Path) -> None:
    assert _load(path).get("concurrency"), f"{path.name} has no concurrency group"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_job_has_a_timeout(path: Path) -> None:
    for name, job in _load(path)["jobs"].items():
        if "uses" in job:  # a reusable-workflow call: the called jobs carry their own timeouts
            continue
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and 0 < timeout <= 180, f"{path.name}:{name} timeout"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_only_the_documented_jobs_hold_write_permissions(path: Path) -> None:
    for name, job in _load(path)["jobs"].items():
        perms = job.get("permissions") or {}
        extra = {k: v for k, v in perms.items() if v != "read"}
        assert extra == WRITE_OK.get((path.name, name), {}), f"{path.name}:{name} grants {extra}"


def test_no_job_can_write_packages() -> None:
    holders = [
        (p.name, job_name)
        for p in FILES
        for job_name, job in _load(p)["jobs"].items()
        if (job.get("permissions") or {}).get("packages") == "write"
    ]
    assert holders == []


def test_no_workflow_pushes_an_image() -> None:
    for path in FILES:
        pushes = re.findall(r"^\s*push:\s*true\s*$", path.read_text(encoding="utf-8"), re.M)
        assert not pushes, f"{path.name} push: true"


def test_the_pull_request_image_build_does_not_push() -> None:
    text = (WORKFLOWS / "docker.yml").read_text(encoding="utf-8")
    assert re.search(r"^\s*push:\s*false\s*$", text, re.M)
