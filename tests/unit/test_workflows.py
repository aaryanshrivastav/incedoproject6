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


# -- the demo's hourly schedule (D-177) --------------------------------------------------------


def _demo() -> dict[str, Any]:
    return _load(WORKFLOWS / "demo.yml")


def _run_gate(event: str, until: str, tmp_path: Path) -> str:
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    script = tmp_path / "gate.sh"
    script.write_text(_demo()["jobs"]["gate"]["steps"][0]["run"], encoding="utf-8")
    out = tmp_path / "out.txt"
    out.write_text("", encoding="utf-8")
    # Relative paths: a Windows bash may not understand drive-letter paths.
    subprocess.run(
        [bash, "-c", f"EVENT='{event}' UNTIL='{until}' GITHUB_OUTPUT=out.txt bash gate.sh"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    return out.read_text(encoding="utf-8").strip()


def test_the_demo_runs_every_hour_and_by_hand() -> None:
    triggers = _demo()[True]  # PyYAML reads the key `on` as the boolean True
    assert "workflow_dispatch" in triggers
    assert [s["cron"] for s in triggers["schedule"]] == ["7 * * * *"]


def test_a_scheduled_demo_serves_only_after_the_gate_says_so() -> None:
    job = _demo()["jobs"]["demo"]
    assert job["needs"] == "gate"
    assert job["if"] == "needs.gate.outputs.serve == 'true'"


def test_a_scheduled_run_ends_before_the_next_hour_starts() -> None:
    assert int(_demo()["env"]["SCHEDULED_MINUTES"]) <= 55


@pytest.mark.parametrize(
    ("event", "until", "expected"),
    [
        ("workflow_dispatch", "", "serve=true"),
        ("schedule", "", "serve=false"),  # no end date: the schedule is off
        ("schedule", "2099-01-01", "serve=true"),
        ("schedule", "2020-01-01", "serve=false"),  # past the end date
        ("schedule", "not-a-date", "serve=false"),
    ],
)
def test_the_schedule_gate(event: str, until: str, expected: str, tmp_path: Path) -> None:
    assert _run_gate(event, until, tmp_path) == expected
