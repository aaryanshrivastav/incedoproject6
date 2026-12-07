"""The audit gate fails on high findings unless a reasoned, unexpired entry covers them."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_audit_allowlist.py"
spec = importlib.util.spec_from_file_location("check_audit_allowlist", SCRIPT)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules["check_audit_allowlist"] = mod
spec.loader.exec_module(mod)

TODAY = date(2026, 12, 7)
NPM = {
    "vulnerabilities": {
        "react-router": {
            "via": [
                {
                    "source": 1,
                    "name": "react-router",
                    "severity": "high",
                    "title": "ReDoS",
                    "url": "https://github.com/advisories/GHSA-x8j4-g9rr-8j87",
                },
                {
                    "source": 2,
                    "name": "react-router",
                    "severity": "moderate",
                    "title": "Open redirect",
                    "url": "https://github.com/advisories/GHSA-wrjc-x8rr-h8h6",
                },
            ]
        },
        "react-router-dom": {"via": ["react-router"]},
    }
}
PIP = {"dependencies": [{"name": "pkg", "version": "1", "vulns": [{"id": "PYSEC-2026-1"}]}]}


def _write(tmp_path: Path, name: str, data: object) -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def _allow(tmp_path: Path, body: str) -> Path:
    return _write(tmp_path, "allow.yml", "entries:\n" + body)


GOOD = """  - id: GHSA-x8j4-g9rr-8j87
    ecosystem: npm
    package: react-router
    reason: client-only SPA
    expires: 2027-03-07
"""


def test_only_findings_at_or_above_the_severity_floor_count_for_npm() -> None:
    found = mod.npm_findings(NPM, "high")
    assert [(f.advisory, f.severity) for f in found] == [("GHSA-X8J4-G9RR-8J87", "high")]
    assert len(mod.npm_findings(NPM, "moderate")) == 2


def test_a_high_finding_without_an_allowlist_entry_fails(tmp_path: Path) -> None:
    rc = mod.main(
        ["--npm", str(_write(tmp_path, "n.json", NPM)), "--allowlist", str(tmp_path / "none.yml"),
         "--today", "2026-12-07"]
    )  # fmt: skip
    assert rc == 1


def test_a_valid_allowlist_entry_lets_the_finding_pass(tmp_path: Path) -> None:
    rc = mod.main(
        ["--npm", str(_write(tmp_path, "n.json", NPM)), "--allowlist", str(_allow(tmp_path, GOOD)),
         "--today", "2026-12-07"]
    )  # fmt: skip
    assert rc == 0


def test_an_expired_entry_fails_both_the_finding_and_the_allowlist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = mod.main(
        ["--npm", str(_write(tmp_path, "n.json", NPM)), "--allowlist", str(_allow(tmp_path, GOOD)),
         "--today", "2027-03-08"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 1
    assert "BLOCKING" in out and "expired on 2027-03-07" in out


def test_an_entry_without_a_reason_is_rejected(tmp_path: Path) -> None:
    body = GOOD.replace("    reason: client-only SPA\n", "")
    _, problems = mod.load_allowlist(_allow(tmp_path, body), TODAY)
    assert any("'reason' is required" in p for p in problems)


def test_an_entry_without_an_expiry_or_with_a_bad_one_is_rejected(tmp_path: Path) -> None:
    _, missing = mod.load_allowlist(
        _allow(tmp_path, GOOD.replace("    expires: 2027-03-07\n", "")), TODAY
    )
    assert any("'expires' is required" in p for p in missing)
    _, bad = mod.load_allowlist(_allow(tmp_path, GOOD.replace("2027-03-07", "next spring")), TODAY)
    assert any("YYYY-MM-DD" in p for p in bad)


def test_an_unknown_ecosystem_is_rejected(tmp_path: Path) -> None:
    _, problems = mod.load_allowlist(_allow(tmp_path, GOOD.replace("npm", "cargo")), TODAY)
    assert any("ecosystem" in p for p in problems)


def test_pip_findings_all_count_and_an_entry_for_another_ecosystem_does_not_cover_them(
    tmp_path: Path,
) -> None:
    pip_args = ["--pip", str(_write(tmp_path, "p.json", PIP)), "--today", "2026-12-07"]
    assert mod.main([*pip_args, "--allowlist", str(tmp_path / "none.yml")]) == 1
    wrong = _allow(tmp_path, GOOD.replace("GHSA-x8j4-g9rr-8j87", "PYSEC-2026-1"))  # ecosystem npm
    assert mod.main([*pip_args, "--allowlist", str(wrong)]) == 1
    right = _allow(
        tmp_path, GOOD.replace("GHSA-x8j4-g9rr-8j87", "PYSEC-2026-1").replace("npm", "pip")
    )
    assert mod.main([*pip_args, "--allowlist", str(right)]) == 0


def test_a_clean_report_passes() -> None:
    assert mod.main(["--allowlist", str(SCRIPT.parent.parent / ".security" / "allowlist.yml"),
                     "--today", "2026-12-07"]) == 0  # fmt: skip


def test_the_committed_allowlist_is_valid_today() -> None:
    # A fixed date: expiry is enforced by security.yml on the day, not by a time-dependent test.
    entries, problems = mod.load_allowlist(
        SCRIPT.parent.parent / ".security" / "allowlist.yml", TODAY
    )
    assert problems == [], "the committed allowlist has a malformed entry"
    assert entries
