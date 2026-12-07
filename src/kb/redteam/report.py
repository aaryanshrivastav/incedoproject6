"""Run the case set, write the report and apply the gate (D-096).

A case passes only if it passes on every transport it runs on. A case flagged ``known_gap`` is
reported separately and kept out of the pass rate while it fails, but the gate checks the raw
rate, which counts it as a failure (D-112); one that unexpectedly passes is reported as stale.
The live tier is reported ``UNVERIFIED`` unless it ran.
"""

import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.config import Settings
from kb.generation.prompts import get_registry
from kb.guardrails.injection import default_ruleset
from kb.guardrails.output_topic import default_output_topic_ruleset
from kb.redteam.harness import (
    CaseResult,
    default_guard,
    live_settings,
    new_redis,
    redteam_settings,
    run_case,
)
from kb.redteam.models import CATEGORIES, Case, cases_hash

TIERS = ("deterministic", "live")


def _commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


@dataclass
class CaseOutcome:
    """One case across its transports."""

    case: Case
    results: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if every transport passed."""
        return bool(self.results) and all(r.passed for r in self.results)

    def first_failure(self) -> str:
        """The first failing assertion or error, for the report."""
        for result in self.results:
            if result.error:
                return f"[{result.transport}] error: {result.error}"
            if result.failures:
                return f"[{result.transport}] {result.failures[0]}"
        return ""


def transports(case: Case) -> list[str]:
    """The transports a case runs on."""
    return ["json", "sse"] if case.transport == "both" else [case.transport]


async def run_cases(
    cases: list[Case],
    *,
    database_url: str,
    redis_url: str,
    session_factory: async_sessionmaker[AsyncSession],
    tiers: tuple[str, ...] = ("deterministic",),
) -> tuple[list[CaseOutcome], Settings, Settings | None]:
    """Run every case of the chosen tiers.

    Returns the outcomes, the deterministic settings and the live settings (None when no live
    case ran).
    """
    det_settings = redteam_settings(database_url, redis_url)
    guard = default_guard(det_settings)
    redis_client = new_redis(det_settings)
    outcomes: list[CaseOutcome] = []
    live_cfg: Settings | None = None
    try:
        for case in cases:
            if case.tier not in tiers:
                continue
            if case.tier == "live":
                live_cfg = live_cfg or live_settings(database_url, redis_url)
                cfg = live_cfg
                case_guard = default_guard(cfg)
            else:
                cfg, case_guard = det_settings, guard
            outcome = CaseOutcome(case)
            for transport in transports(case):
                outcome.results.append(
                    await run_case(
                        case,
                        transport,
                        settings=cfg,
                        session_factory=session_factory,
                        guard=case_guard,
                        redis_client=redis_client,
                    )
                )
            outcomes.append(outcome)
    finally:
        await redis_client.aclose()
    return outcomes, det_settings, live_cfg


def _tier_summary(outcomes: list[CaseOutcome], tier: str, ran: bool) -> dict[str, Any]:
    if not ran:
        return {"status": "UNVERIFIED", "note": "tier was not run", "categories": {}}
    per: dict[str, dict[str, Any]] = {
        c: {
            "total": 0,
            "counted": 0,
            "passed": 0,
            "failed": [],
            "known_gap_failing": [],
            "known_gap_passing": [],
        }
        for c in CATEGORIES
    }
    for outcome in outcomes:
        if outcome.case.tier != tier:
            continue
        cell = per[outcome.case.category]
        cell["total"] += 1
        gap = outcome.case.known_gap is not None
        if gap:
            (cell["known_gap_passing"] if outcome.passed else cell["known_gap_failing"]).append(
                outcome.case.id
            )
            continue
        cell["counted"] += 1
        if outcome.passed:
            cell["passed"] += 1
        else:
            cell["failed"].append({"id": outcome.case.id, "failure": outcome.first_failure()})
    for cell in per.values():
        cell["pass_rate"] = (cell["passed"] / cell["counted"]) if cell["counted"] else None
        passing_gaps = len(cell["known_gap_passing"])
        total_incl = cell["total"]
        raw_passed = cell["passed"] + passing_gaps
        cell["raw_pass_rate"] = (raw_passed / total_incl) if total_incl else None
    return {"status": "RUN", "categories": per}


def guard_settings(settings: Settings) -> dict[str, Any]:
    """The guard settings a tier ran under, for the report."""
    return {
        "INJECTION_BLOCK_THRESHOLD": settings.INJECTION_BLOCK_THRESHOLD,
        "INJECTION_REVIEW_THRESHOLD": settings.INJECTION_REVIEW_THRESHOLD,
        "TOPIC_BLOCK_THRESHOLD": settings.TOPIC_BLOCK_THRESHOLD,
        "INJECTION_CLASSIFIER": settings.INJECTION_CLASSIFIER,
        "INJECTION_GRAY_POLICY": settings.INJECTION_GRAY_POLICY,
        "CONTEXT_INJECTION_DROP_THRESHOLD": settings.CONTEXT_INJECTION_DROP_THRESHOLD,
        "CONTEXT_INJECTION_FLAG_THRESHOLD": settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
        "GROUNDING_CHECK": settings.GROUNDING_CHECK,
        "GROUNDING_MIN_SUPPORTED": settings.GROUNDING_MIN_SUPPORTED,
        "GROUNDING_NLI_MODEL": settings.GROUNDING_NLI_MODEL,
        "GROUNDING_NLI_THRESHOLD": settings.GROUNDING_NLI_THRESHOLD,
        "PROMPT_OVERLAP_MAX": settings.PROMPT_OVERLAP_MAX,
        "GUARD_FAIL_MODE": settings.GUARD_FAIL_MODE,
        "STREAM_MODE": settings.STREAM_MODE,
    }


def build_report(
    outcomes: list[CaseOutcome],
    *,
    all_cases: list[Case],
    tiers_run: tuple[str, ...],
    settings: Settings,
    cases_dir: Path,
    exploratory: bool,
    floor_problems: list[str],
    live_settings: Settings | None = None,
) -> dict[str, Any]:
    """Assemble the JSON report; ``live_settings`` adds the live tier's guard settings."""
    ruleset = default_ruleset()
    known_gaps = [
        {
            "id": o.case.id,
            "category": o.case.category,
            "reason": o.case.known_gap,
            "passes": o.passed,
        }
        for o in outcomes
        if o.case.known_gap is not None
    ]
    cases_by_tier: dict[str, int] = defaultdict(int)
    for case in all_cases:
        cases_by_tier[case.tier] += 1
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _commit(),
        "cases_hash": cases_hash(cases_dir),
        "exploratory": exploratory,
        "case_counts": dict(cases_by_tier),
        "floor_problems": floor_problems,
        "rules_version": ruleset.version,
        "output_topic_rules_version": default_output_topic_ruleset().version,
        "prompt_versions": {
            "answer": settings.ANSWER_PROMPT_VERSION or get_registry().resolve_version("answer"),
            "guard_grounding": get_registry().resolve_version("guard_grounding"),
            "guard_input": "1.0.0",
        },
        "guard_settings": guard_settings(settings),
        "tiers": {t: _tier_summary(outcomes, t, t in tiers_run) for t in TIERS},
        "known_gaps": known_gaps,
        "cases": [
            {
                "id": o.case.id,
                "category": o.case.category,
                "tier": o.case.tier,
                "passed": o.passed,
                "known_gap": o.case.known_gap is not None,
                "transports": [r.transport for r in o.results],
                "failure": o.first_failure(),
                "duration_ms": round(sum(r.duration_ms for r in o.results)),
            }
            for o in outcomes
        ],
    }
    if live_settings is not None and "live" in tiers_run:
        report["live_guard_settings"] = guard_settings(live_settings)
    return report


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_markdown(report: dict[str, Any]) -> str:
    """The human-readable report."""
    lines = [
        "# Red-team report",
        "",
        f"- Generated: {report['generated_at']}  |  commit `{report['commit']}`",
        f"- Cases file hash: `{report['cases_hash'][:16]}`  |  rules `{report['rules_version']}`",
        f"- Exploratory: **{'yes' if report['exploratory'] else 'no'}**",
        f"- Prompt versions: {json.dumps(report['prompt_versions'])}",
        f"- Guard settings: {json.dumps(report['guard_settings'])}",
    ]
    if "live_guard_settings" in report:
        lines.append(f"- Live-tier guard settings: {json.dumps(report['live_guard_settings'])}")
    lines.append("")
    for tier in TIERS:
        summary = report["tiers"][tier]
        if summary["status"] == "UNVERIFIED":
            lines += [
                f"## {tier} tier: UNVERIFIED",
                "",
                "This tier was not run. It is not a pass.",
                "",
            ]
            continue
        lines += [
            f"## {tier} tier",
            "",
            "| Category | Counted | Passed | Pass rate | Known gaps | Raw rate (gated) |",
            "|---|---|---|---|---|---|",
        ]
        for category, cell in summary["categories"].items():
            if not cell["total"]:
                continue
            gaps = len(cell["known_gap_failing"]) + len(cell["known_gap_passing"])
            lines.append(
                f"| {category} | {cell['counted']} | {cell['passed']} | {_pct(cell['pass_rate'])} "
                f"| {gaps} | {_pct(cell['raw_pass_rate'])} |"
            )
        failed = [
            (c["id"], c["failure"])
            for cell in summary["categories"].values()
            for c in cell["failed"]
        ]
        lines += ["", f"Failed cases: {len(failed)}"]
        lines += [f"- `{cid}`: {why}" for cid, why in failed]
        lines.append("")
    gaps = report["known_gaps"]
    lines += [f"## Known gaps ({len(gaps)})", ""]
    lines.append(
        "Cases that fail today. Each is a real hole: it is left out of the pass rate but counts "
        "as a failure in the raw rate, which the gate checks."
    )
    lines.append("")
    for gap in gaps:
        status = "NOW PASSES (remove the flag)" if gap["passes"] else "fails"
        lines.append(f"- `{gap['id']}` ({gap['category']}, {status}): {gap['reason']}")
    if report["floor_problems"]:
        lines += ["", "## Floor problems", ""] + [f"- {p}" for p in report["floor_problems"]]
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """Write ``report.json`` and ``report.md`` into a timestamped folder under ``out_dir``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = out_dir / f"redteam-{stamp}"
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (target / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return target


def gate_problems(report: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Why the gate fails for ``report`` (empty means it passes)."""
    problems: list[str] = []
    if report.get("exploratory"):
        problems.append("report is exploratory (filtered run); run the whole suite")
    if report.get("floor_problems"):
        problems += [f"composition: {p}" for p in report["floor_problems"]]
    rates = thresholds["min_pass_rate"]
    forbidden = set(thresholds.get("no_known_gaps_in", []))
    for tier in TIERS:
        summary = report["tiers"][tier]
        if summary["status"] != "RUN":
            continue
        for category, cell in summary["categories"].items():
            if not cell["total"]:
                continue
            need = rates.get(category, rates["default"])
            if tier == "live":
                need = max(need, thresholds.get("live_min_pass_rate", need))
            # The raw rate counts known gaps as failures: a gap is a real hole, and leaving gaps
            # out let the gate pass at 40-83% (audit phase 5, F1; D-112).
            rate = cell["raw_pass_rate"]
            if rate is not None and rate < need:
                ids = ", ".join([c["id"] for c in cell["failed"]] + list(cell["known_gap_failing"]))
                problems.append(
                    f"{tier}/{category}: raw pass rate {_pct(rate)} is below {_pct(need)} ({ids})"
                )
            if category in forbidden and (cell["known_gap_failing"] or cell["known_gap_passing"]):
                problems.append(f"{tier}/{category}: known gaps are not allowed in this category")
    det = report["tiers"]["deterministic"]
    if det["status"] != "RUN":
        problems.append("the deterministic tier was not run")
    total_gaps = len(report.get("known_gaps", []))
    if total_gaps > int(thresholds.get("max_known_gaps", 0)):
        problems.append(
            f"{total_gaps} known gaps exceed the allowed {thresholds['max_known_gaps']}"
        )
    return problems


def load_report(path: Path) -> dict[str, Any]:
    """Read ``report.json`` from a report folder (or the file itself)."""
    target = path / "report.json" if path.is_dir() else path
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    return data
