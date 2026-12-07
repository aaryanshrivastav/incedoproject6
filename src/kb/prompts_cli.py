"""``kb prompts``: list, show, diff, validate, new, compare, promote, rollback (D-134, D-135)."""

import asyncio
import difflib
import getpass
import re
from pathlib import Path

import typer

from kb.config import get_settings
from kb.generation.prompts import (
    LOCK_FILE,
    REGISTRY_FILE,
    PromptLoadError,
    PromptRegistry,
    get_registry,
    prompt_file_name,
)

prompts_app = typer.Typer(
    help="Prompt registry: versions, comparison and promotion", no_args_is_help=True
)

_SEMVER = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)")
_HEADER_VERSION = re.compile(r"^(version:\s*).*$", re.MULTILINE)
_HEADER_CHANGELOG = re.compile(r"^changelog:.*$", re.MULTILINE)


def _fail(message: str, code: int = 1) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED, err=True)
    return typer.Exit(code=code)


def bump_version(version: str, part: str) -> str:
    """The next semver after ``version`` for a ``patch``, ``minor`` or ``major`` bump."""
    match = _SEMVER.fullmatch(version)
    if match is None:
        raise ValueError(f"'{version}' is not a semver version")
    major, minor, patch = (int(x) for x in match.groups())
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError("--bump must be patch, minor or major")


def scaffold_new_version(registry: PromptRegistry, name: str, source: str, part: str) -> Path:
    """Copy ``name`` ``source`` to the next version with a changelog stub (not activated).

    Raises:
        PromptLoadError: the source does not exist or the new file already exists.
        ValueError: ``part`` is not patch, minor or major.
    """
    new_version = bump_version(source, part)
    src = registry.path_for(name, source)
    if not src.exists():
        raise PromptLoadError(f"Prompt file not found: {src.name}")
    dest = registry.path_for(name, new_version)
    if dest.exists():
        raise PromptLoadError(f"{dest.name} already exists; pick another bump")
    text = src.read_bytes().decode("utf-8").replace("\r\n", "\n")
    text = _HEADER_VERSION.sub(lambda m: f"{m.group(1)}{new_version}", text, count=1)
    stub = f"changelog: {new_version}: TODO describe what changed from {source} and why"
    text = _HEADER_CHANGELOG.sub(lambda _m: stub, text, count=1)
    dest.write_text(text, encoding="utf-8", newline="\n")
    return dest


@prompts_app.command("list")
def list_prompts() -> None:
    """List each prompt with its active version, all versions and unreleased drafts."""
    registry = get_registry()
    try:
        drafts = set(registry.drafts())
        for name in registry.names():
            active = registry.active(name)
            versions = [
                f"{v}{'*' if v == active else ''}{' (draft)' if (name, v) in drafts else ''}"
                for v in registry.versions(name)
            ]
            typer.echo(f"{name}: {', '.join(versions)}")
    except PromptLoadError as exc:
        raise _fail(str(exc)) from exc
    typer.echo("\n* = active")


@prompts_app.command("show")
def show(
    name: str = typer.Argument(...),
    version: str | None = typer.Option(None, "--version", help="Default: the active version"),
) -> None:
    """Print a prompt file's header and body (the canary slot is left unfilled)."""
    registry = get_registry()
    try:
        parsed = registry.get(name, version)
    except PromptLoadError as exc:
        raise _fail(str(exc)) from exc
    meta = parsed.meta
    typer.echo(f"# {meta.name} {meta.version} sha256 {meta.sha256}")
    typer.echo(f"# purpose: {meta.purpose}")
    typer.echo(f"# variables: {list(meta.variables)}")
    typer.echo(f"# changelog: {meta.changelog}\n")
    typer.echo(parsed.body)


@prompts_app.command("diff")
def diff(
    name: str = typer.Argument(...), a: str = typer.Argument(...), b: str = typer.Argument(...)
) -> None:
    """Show a unified diff between two versions of a prompt."""
    registry = get_registry()
    try:
        pa, pb = registry.get(name, a), registry.get(name, b)
    except PromptLoadError as exc:
        raise _fail(str(exc)) from exc
    lines = difflib.unified_diff(
        pa.path.read_text(encoding="utf-8").splitlines(),
        pb.path.read_text(encoding="utf-8").splitlines(),
        fromfile=pa.path.name,
        tofile=pb.path.name,
        lineterm="",
    )
    out = "\n".join(lines)
    typer.echo(out if out else "(no differences)")


@prompts_app.command("validate")
def validate() -> None:
    """Check headers, the hash lock and the registry; exit 1 on any problem (CI runs this)."""
    registry = get_registry()
    problems = registry.validate()
    if problems:
        for problem in problems:
            typer.secho(f"FAIL {problem}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    drafts = registry.drafts()
    typer.echo(
        f"OK {len(registry.files())} prompt files, {len(registry.lock())} locked, "
        f"{len(registry.names())} prompts ({REGISTRY_FILE}, {LOCK_FILE} consistent)."
    )
    for name, version in drafts:
        typer.echo(f"  draft (unreleased): {name} {version}")


@prompts_app.command("new")
def new(
    name: str = typer.Argument(...),
    source: str = typer.Option(..., "--from", help="Version to copy"),
    bump: str = typer.Option(..., "--bump", help="patch, minor or major"),
) -> None:
    """Scaffold the next version of a prompt (a changelog stub; it is not activated)."""
    registry = get_registry()
    try:
        dest = scaffold_new_version(registry, name, source, bump)
    except (PromptLoadError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Created {dest.name} (not active, not released).")
    typer.echo("Next: edit the body and the changelog, then")
    typer.echo(f"  kb prompts compare {name} --a {source} --b {dest.name.split('.v')[1][:-3]}")


@prompts_app.command("compare")
def compare(
    name: str = typer.Argument(...),
    a: str = typer.Option(..., "--a", help="Reference version (normally the active one)"),
    b: str = typer.Option(..., "--b", help="Candidate version"),
    golden: Path = typer.Option(Path("eval/golden/golden.jsonl"), "--golden"),  # noqa: B008
    repeats: int = typer.Option(1, "--repeats", min=1, help="Runs per side (default 1)"),
    require_improvement: list[str] = typer.Option(  # noqa: B008
        [], "--require-improvement", help="METRIC[:MIN_DELTA]; repeatable"
    ),
    seed: int = typer.Option(7, "--seed", help="Seed of the bootstrap"),
    out: Path = typer.Option(Path("eval/reports"), "--out"),  # noqa: B008
    concurrency: int = typer.Option(4, "--concurrency"),
    plan: Path = typer.Option(Path("eval/golden/corpus_plan.json"), "--plan"),  # noqa: B008
    root: Path = typer.Option(Path("data/raw/sample"), "--root"),  # noqa: B008
    skip_redteam: bool = typer.Option(
        False, "--skip-redteam", help="Do not run the red-team tier (the verdict is then 'no')"
    ),
    allow_remote_db: bool = typer.Option(False, "--allow-remote-db"),
) -> None:
    """Run versions A and B on the golden set and report paired deltas and a verdict."""
    from kb.cli import _guard_eval_database
    from kb.evaluation.execute import execute_eval
    from kb.evaluation.prompt_compare import parse_require_improvement, run_compare
    from kb.llm.factory import ConfigError
    from kb.redteam.prompt_check import run_deterministic_tier

    settings = get_settings().without_caches()  # a cache would hide the change under test (D-153)
    _guard_eval_database(settings.DATABASE_URL, allow_remote=allow_remote_db)
    registry = get_registry()
    try:
        required = [parse_require_improvement(raw) for raw in require_improvement]
        registry.get(name, a)
        registry.get(name, b)
    except (ValueError, PromptLoadError) as exc:
        raise _fail(str(exc)) from exc

    async def run_eval(prompts: dict[str, str], out_dir: Path):  # type: ignore[no-untyped-def]
        return await execute_eval(
            settings,
            golden=golden,
            out=out_dir,
            prompts=prompts,
            concurrency=concurrency,
            plan=plan,
            root=root,
            guards=True,
        )

    try:
        report, report_dir = asyncio.run(
            run_compare(
                registry=registry,
                prompt_name=name,
                version_a=a,
                version_b=b,
                run_eval=run_eval,
                run_redteam=None if skip_redteam else run_deterministic_tier,
                out_root=out,
                thresholds_path=Path("eval/thresholds.json"),
                golden_path=str(golden),
                repeats=repeats,
                seed=seed,
                require_improvement=required,
            )
        )
    except ConfigError as exc:
        raise _fail(f"Configuration Error: {exc}") from exc
    except (ValueError, PromptLoadError) as exc:
        raise _fail(f"Comparison failed: {exc}") from exc
    verdict = "PROMOTABLE" if report.promotable else "NOT PROMOTABLE"
    colour = typer.colors.GREEN if report.promotable else typer.colors.RED
    typer.secho(f"\n{verdict}  ({name} {a} -> {b})", fg=colour, bold=True)
    for c in report.conditions:
        mark = "PASS" if c.passed else "FAIL"
        typer.echo(f"  [{mark}] {c.name}: {c.detail}")
    for warning in report.warnings:
        typer.secho(f"  WARNING: {warning}", fg=typer.colors.YELLOW)
    typer.echo(f"Report: {report_dir}")
    if report.promotable:
        typer.echo(f"Next: kb prompts promote {name} {b} --report {report_dir}")


@prompts_app.command("promote")
def promote_cmd(
    name: str = typer.Argument(...),
    version: str = typer.Argument(...),
    report: Path = typer.Option(..., "--report", help="Comparison report folder"),  # noqa: B008
    operator: str = typer.Option("", "--operator", help="Recorded in the history"),
) -> None:
    """Make VERSION active, release its file and record the promotion (does not commit)."""
    from kb.evaluation.prompt_promotion import PromotionError, promote

    registry = get_registry()
    try:
        entry = promote(registry, name, version, report, operator or getpass.getuser())
    except PromotionError as exc:
        raise _fail(f"Promotion refused: {exc}") from exc
    typer.secho(f"Promoted {name}: {entry['from']} -> {entry['to']}", fg=typer.colors.GREEN)
    typer.echo("Nothing was committed. Review and commit:")
    candidate = prompt_file_name(name, version)
    typer.echo(f"  git add prompts/{candidate} prompts/{REGISTRY_FILE} prompts/{LOCK_FILE}")
    typer.echo(f'  git commit -m "6.2: promote prompt {name} {version}"')
    typer.echo("Then re-baseline the eval deliberately in its own commit (kb eval baseline set).")


@prompts_app.command("rollback")
def rollback_cmd(
    name: str = typer.Argument(...),
    operator: str = typer.Option("", "--operator", help="Recorded in the history"),
) -> None:
    """Reactivate the previous promoted version (no comparison needed) and record it."""
    from kb.evaluation.prompt_promotion import PromotionError, rollback

    registry = get_registry()
    try:
        entry = rollback(registry, name, operator or getpass.getuser())
    except PromotionError as exc:
        raise _fail(f"Rollback refused: {exc}") from exc
    typer.secho(f"Rolled back {name}: {entry['from']} -> {entry['to']}", fg=typer.colors.YELLOW)
    typer.echo("Nothing was committed. Now:")
    typer.echo("  - re-baseline the eval if the baseline was taken with the rolled-back version")
    typer.echo("  - run the red-team gate: kb redteam run && kb redteam gate --report <dir>")
    typer.echo(f"  - git add prompts/{REGISTRY_FILE} and commit")
