"""Decide whether dependency-audit findings fail the build (7.4, D-158).

Reads ``npm audit --json`` and ``pip-audit --format json`` output and the allowlist
(``.security/allowlist.yml``). A finding fails the build unless an allowlist entry for its
advisory id is valid today. npm findings count only at ``--min-severity`` (default high) or
above; pip-audit reports no severity, so every pip finding counts. An allowlist entry without a
reason, or with a missing, malformed or past expiry, is itself an error.

Usage:
    npm --prefix web audit --omit=dev --json > npm-audit.json
    uv run pip-audit -r requirements.txt --format json -o pip-audit.json
    uv run python scripts/check_audit_allowlist.py --npm npm-audit.json --pip pip-audit.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
SEVERITIES = ("info", "low", "moderate", "high", "critical")
ECOSYSTEMS = ("npm", "pip")
_ADVISORY = re.compile(r"(GHSA-[a-z0-9-]+|CVE-\d{4}-\d+|PYSEC-[\w-]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    """One advisory against one package."""

    ecosystem: str
    package: str
    advisory: str
    severity: str
    title: str


def load_allowlist(path: Path, today: date) -> tuple[dict[tuple[str, str], date], list[str]]:
    """Valid entries as ``{(ecosystem, advisory id): expiry}`` plus a list of problems.

    A problem is a missing field, an unknown ecosystem or a malformed date. An entry that has
    expired is reported as a problem too, so it cannot sit there silently.
    """
    problems: list[str] = []
    entries: dict[tuple[str, str], date] = {}
    if not path.exists():
        return entries, problems
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for index, raw in enumerate(data.get("entries") or [], start=1):
        label = f"allowlist entry {index} ({raw.get('id', '?')})"
        for field in ("id", "ecosystem", "package", "reason", "expires"):
            if not str(raw.get(field, "")).strip():
                problems.append(f"{label}: '{field}' is required")
        if raw.get("ecosystem") not in ECOSYSTEMS:
            problems.append(f"{label}: ecosystem must be one of {ECOSYSTEMS}")
        expires_raw = raw.get("expires")
        expires: date | None = None
        if isinstance(expires_raw, date):
            expires = expires_raw
        elif isinstance(expires_raw, str) and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", expires_raw.strip()
        ):
            expires = date.fromisoformat(expires_raw.strip())
        elif expires_raw:
            problems.append(f"{label}: expires must be a YYYY-MM-DD date")
        if expires is not None and expires < today:
            problems.append(f"{label}: expired on {expires}; renew it with a reason or fix it")
        if expires is not None and raw.get("id") and raw.get("ecosystem") in ECOSYSTEMS:
            entries[(str(raw["ecosystem"]), str(raw["id"]).upper())] = expires
    return entries, problems


def npm_findings(report: dict[str, Any], min_severity: str) -> list[Finding]:
    """The advisories in an ``npm audit --json`` report at or above ``min_severity``."""
    floor = SEVERITIES.index(min_severity)
    found: dict[tuple[str, str], Finding] = {}
    for name, vuln in (report.get("vulnerabilities") or {}).items():
        for via in vuln.get("via") or []:
            if not isinstance(via, dict):
                continue
            severity = str(via.get("severity", "high"))
            match = _ADVISORY.search(str(via.get("url", "")))
            advisory = match.group(1).upper() if match else str(via.get("source", name))
            if severity in SEVERITIES and SEVERITIES.index(severity) >= floor:
                package = str(via.get("name", name))
                found[(package, advisory)] = Finding(
                    "npm", package, advisory, severity, str(via.get("title", ""))
                )
    return list(found.values())


def pip_findings(report: dict[str, Any]) -> list[Finding]:
    """Every vulnerability in a ``pip-audit --format json`` report (it carries no severity)."""
    found: list[Finding] = []
    for dep in report.get("dependencies") or []:
        for vuln in dep.get("vulns") or []:
            found.append(
                Finding(
                    "pip",
                    str(dep.get("name", "?")),
                    str(vuln.get("id", "?")).upper(),
                    "unknown",
                    str(vuln.get("description", ""))[:120],
                )
            )
    return found


def evaluate(
    findings: list[Finding], entries: dict[tuple[str, str], date], today: date
) -> tuple[list[Finding], list[Finding]]:
    """Split findings into (blocking, allowed). An entry only counts while it has not expired."""
    blocking: list[Finding] = []
    allowed: list[Finding] = []
    for finding in findings:
        expiry = entries.get((finding.ecosystem, finding.advisory))
        (allowed if expiry is not None and expiry >= today else blocking).append(finding)
    return blocking, allowed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npm", type=Path, help="npm audit --json output")
    parser.add_argument("--pip", type=Path, help="pip-audit --format json output")
    parser.add_argument("--allowlist", type=Path, default=ROOT / ".security" / "allowlist.yml")
    parser.add_argument("--min-severity", choices=SEVERITIES, default="high")
    parser.add_argument("--today", help="override today's date (YYYY-MM-DD), for tests")
    args = parser.parse_args(argv)

    today = date.fromisoformat(args.today) if args.today else date.today()
    entries, problems = load_allowlist(args.allowlist, today)
    findings: list[Finding] = []
    if args.npm:
        findings += npm_findings(
            json.loads(args.npm.read_text(encoding="utf-8")), args.min_severity
        )
    if args.pip:
        findings += pip_findings(json.loads(args.pip.read_text(encoding="utf-8")))
    blocking, allowed = evaluate(findings, entries, today)

    for finding in allowed:
        label = f"{finding.ecosystem} {finding.package} {finding.advisory}"
        print(f"allowed   {label} ({finding.severity})")
    for finding in blocking:
        print(
            f"BLOCKING  {finding.ecosystem} {finding.package} {finding.advisory} "
            f"({finding.severity}): {finding.title}"
        )
    for problem in problems:
        print(f"ALLOWLIST {problem}")
    print(f"{len(blocking)} blocking, {len(allowed)} allowed, {len(problems)} allowlist problem(s)")
    return 1 if blocking or problems else 0


if __name__ == "__main__":
    sys.exit(main())
