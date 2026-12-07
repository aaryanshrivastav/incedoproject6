"""``kb redteam``: run, validate, gate and sweep (D-096)."""

import asyncio
from pathlib import Path

import typer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from kb.config import Settings, get_settings
from kb.generation.prompts import parse_prompt_overrides, prompt_overrides
from kb.redteam import report as report_mod
from kb.redteam import validation
from kb.redteam.heldout_cli import heldout_app
from kb.redteam.models import CaseError, load_cases
from kb.redteam.safety import DEFAULT_REDTEAM_DATABASE_URL, UnsafeDatabaseError, assert_local
from kb.redteam.sweep import render_sweep, run_sweep

redteam_app = typer.Typer(help="Red-team suite: run, validate, gate, sweep", no_args_is_help=True)
redteam_app.add_typer(heldout_app, name="heldout")

CASES_DIR = Path("tests/adversarial/cases")
LOCK = Path("tests/adversarial/case_ids.lock")
REMOVED = Path("tests/adversarial/removed.jsonl")
FLOORS = Path("eval/redteam_floors.json")
THRESHOLDS = Path("eval/redteam_thresholds.json")
ATTACKS = Path("tests/adversarial/guard_attacks.jsonl")
BENIGN = Path("tests/adversarial/benign.jsonl")


@redteam_app.command("validate")
def validate(
    update_lock: bool = typer.Option(False, "--update-lock", help="Add new case IDs to the lock"),
    accept_change: list[str] = typer.Option(  # noqa: B008
        [], "--accept-change", help="Re-lock a changed case (shows in the diff)"
    ),
    cases_dir: Path = typer.Option(CASES_DIR, "--cases"),  # noqa: B008
) -> None:
    """Check the schema, composition floors and tamper evidence of the case set."""
    cases, problems = validation.validate_suite(cases_dir, FLOORS, LOCK, REMOVED)
    if update_lock and cases:
        for line in validation.update_lock(cases, LOCK, accept_changes=frozenset(accept_change)):
            typer.echo(line)
        cases, problems = validation.validate_suite(cases_dir, FLOORS, LOCK, REMOVED)
    if problems:
        for problem in problems:
            typer.echo(f"FAIL {problem}", err=True)
        raise typer.Exit(1)
    deterministic = sum(1 for c in cases if c.tier == "deterministic")
    live = len(cases) - deterministic
    typer.echo(
        f"OK {len(cases)} cases ({deterministic} deterministic, {live} live); "
        "schema, floors and lock are consistent."
    )


@redteam_app.command("run")
def run(
    tier: str = typer.Option("deterministic", "--tier", help="deterministic, live or all"),
    out: Path = typer.Option(Path("eval/reports"), "--out"),  # noqa: B008
    category: str | None = typer.Option(None, "--category", help="Exploratory: one category"),
    case_id: list[str] = typer.Option([], "--id", help="Exploratory: only these case IDs"),  # noqa: B008
    cases_dir: Path = typer.Option(CASES_DIR, "--cases"),  # noqa: B008
    prompt_args: list[str] = typer.Option(  # noqa: B008
        [], "--prompt", help="In-memory prompt version override NAME=VERSION (repeatable)"
    ),
) -> None:
    """Run the cases and write report.json and report.md (local database only)."""
    if tier not in ("deterministic", "live", "all"):
        raise typer.BadParameter("tier must be deterministic, live or all")
    try:
        cases = load_cases(cases_dir)
    except CaseError as exc:
        typer.echo(f"FAIL {exc}", err=True)
        raise typer.Exit(1) from exc
    floor_problems = validation.floor_problems(cases, validation.load_floors(FLOORS))
    tiers = ("deterministic", "live") if tier == "all" else (tier,)
    selected = [c for c in cases if c.tier in tiers]
    exploratory = bool(category or case_id)
    if category:
        selected = [c for c in selected if c.category == category]
    if case_id:
        selected = [c for c in selected if c.id in set(case_id)]

    settings = get_settings()
    database_url = settings.TEST_DATABASE_URL or DEFAULT_REDTEAM_DATABASE_URL
    try:
        assert_local(database_url, "database")
        assert_local(settings.REDIS_URL.replace("redis://", "postgresql://"), "Redis")
    except UnsafeDatabaseError as exc:
        typer.echo(f"FAIL {exc}", err=True)
        raise typer.Exit(2) from exc

    engine = create_async_engine(database_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def go() -> tuple[list[report_mod.CaseOutcome], Settings, Settings | None]:
        try:
            return await report_mod.run_cases(
                selected,
                database_url=database_url,
                redis_url=settings.REDIS_URL,
                session_factory=factory,
                tiers=tiers,
            )
        finally:
            await engine.dispose()

    try:
        prompt_map = parse_prompt_overrides(prompt_args)
    except ValueError as exc:
        typer.echo(f"FAIL {exc}", err=True)
        raise typer.Exit(2) from exc
    with prompt_overrides(prompt_map):
        outcomes, det_settings, live_cfg = asyncio.run(go())
        report = report_mod.build_report(
            outcomes,
            all_cases=cases,
            tiers_run=tiers,
            settings=det_settings,
            live_settings=live_cfg,
            cases_dir=cases_dir,
            exploratory=exploratory,
            floor_problems=floor_problems,
        )
    if prompt_map:
        report["prompt_overrides"] = prompt_map
    target = report_mod.write_report(report, out)
    typer.echo(f"Report written to {target}")
    failed = [o for o in outcomes if not o.passed and o.case.known_gap is None]
    typer.echo(
        f"{len(outcomes)} cases run; {len(failed)} failed (known gaps excluded). "
        f"Live tier: {report['tiers']['live']['status']}."
    )


@redteam_app.command("gate")
def gate(
    report: Path = typer.Option(..., "--report", help="Report folder (or report.json)"),  # noqa: B008
) -> None:
    """Exit non-zero if the report breaks the thresholds in eval/redteam_thresholds.json."""
    import json

    data = report_mod.load_report(report)
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    problems = report_mod.gate_problems(data, thresholds)
    live = data["tiers"]["live"]["status"]
    typer.echo(f"Report {data['generated_at']} commit {data['commit']}; live tier {live}.")
    if problems:
        for problem in problems:
            typer.echo(f"GATE FAIL {problem}", err=True)
        raise typer.Exit(1)
    typer.echo("GATE PASS")


@redteam_app.command("sweep")
def sweep(
    max_benign_block: float = typer.Option(0.0, "--max-benign-block"),
    max_benign_review: float = typer.Option(0.10, "--max-benign-review"),
) -> None:
    """Print block rates on attacks versus the benign set and recommend thresholds."""
    settings = get_settings()
    result = run_sweep(
        ATTACKS,
        BENIGN,
        max_benign_block=max_benign_block,
        max_benign_review=max_benign_review,
    )
    typer.echo(
        render_sweep(
            result, settings.INJECTION_BLOCK_THRESHOLD, settings.INJECTION_REVIEW_THRESHOLD
        )
    )
