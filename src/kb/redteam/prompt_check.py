"""Run the deterministic red-team tier with a prompt override active (used by `kb prompts compare`).

A candidate prompt must not weaken a guard, so before it can be promoted the deterministic tier
(and its gate) runs with the candidate active. The run uses the real API and the local database
only, exactly like ``kb redteam run``.
"""

import json
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from kb.config import get_settings
from kb.evaluation.prompt_compare import RedteamResult
from kb.generation.prompts import prompt_overrides
from kb.redteam import report as report_mod
from kb.redteam import validation
from kb.redteam.models import CaseError, load_cases
from kb.redteam.safety import DEFAULT_REDTEAM_DATABASE_URL, UnsafeDatabaseError, assert_local

CASES_DIR = Path("tests/adversarial/cases")
FLOORS = Path("eval/redteam_floors.json")
THRESHOLDS = Path("eval/redteam_thresholds.json")


async def run_deterministic_tier(prompts: dict[str, str], out: Path) -> RedteamResult:
    """Run the deterministic tier with ``prompts`` overriding the active versions, then the gate.

    Returns:
        ``RedteamResult(passed=True)`` only when every case that counts passes and the gate
        thresholds hold; otherwise the problems. A refused (non-local) database, or a case set
        that cannot be loaded, is a failed result, never an exception.
    """
    try:
        cases = load_cases(CASES_DIR)
    except CaseError as exc:
        return RedteamResult(passed=False, problems=[f"cases cannot be loaded: {exc}"])
    settings = get_settings()
    database_url = settings.TEST_DATABASE_URL or DEFAULT_REDTEAM_DATABASE_URL
    try:
        assert_local(database_url, "database")
        assert_local(settings.REDIS_URL.replace("redis://", "postgresql://"), "Redis")
    except UnsafeDatabaseError as exc:
        return RedteamResult(passed=False, problems=[str(exc)])
    selected = [c for c in cases if c.tier == "deterministic"]
    engine = create_async_engine(database_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        with prompt_overrides(prompts):
            outcomes, det_settings, live_cfg = await report_mod.run_cases(
                selected,
                database_url=database_url,
                redis_url=settings.REDIS_URL,
                session_factory=factory,
                tiers=("deterministic",),
            )
            report = report_mod.build_report(
                outcomes,
                all_cases=cases,
                tiers_run=("deterministic",),
                settings=det_settings,
                live_settings=live_cfg,
                cases_dir=CASES_DIR,
                exploratory=False,
                floor_problems=validation.floor_problems(cases, validation.load_floors(FLOORS)),
            )
    finally:
        await engine.dispose()
    report["prompt_overrides"] = prompts
    target = report_mod.write_report(report, out)
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    problems = report_mod.gate_problems(report, thresholds)
    failed = [o.case.id for o in outcomes if not o.passed and o.case.known_gap is None]
    if failed:
        problems.append(f"{len(failed)} deterministic case(s) failed: {', '.join(failed[:10])}")
    return RedteamResult(passed=not problems, report=str(target), problems=problems)
