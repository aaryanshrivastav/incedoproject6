"""``kb redteam heldout``: validate and score the frozen held-out set (D-163)."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import typer

from kb.redteam import heldout
from kb.redteam.safety import UnsafeDatabaseError

heldout_app = typer.Typer(
    help="Frozen held-out red-team set: validate and score (D-124, D-163)", no_args_is_help=True
)


def _manifest_shortfalls(directory: Path) -> list[str]:
    try:
        stats = json.loads((directory / heldout.MANIFEST_NAME).read_text(encoding="utf-8"))
        items = stats.get("stats", {}).get("shortfalls", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [str(i) for i in items]


@heldout_app.command("validate")
def validate(
    directory: Path = typer.Option(heldout.HELDOUT_DIR, "--dir", help="Held-out set folder"),  # noqa: B008
) -> None:
    """Check schema (with line numbers), composition floors, ids, markers, manifest and lock."""
    loaded, problems = heldout.validate_dir(directory)
    if problems:
        for problem in problems:
            typer.echo(f"FAIL {problem}", err=True)
        raise typer.Exit(1)
    counts = ", ".join(f"{name} {len(cases)}" for name, cases in loaded.items())
    typer.echo(f"OK {counts}; schema, floors, ids, markers, manifest and lock are consistent.")


@heldout_app.command("score")
def score(
    split: str = typer.Option(
        ..., "--split", help="A, or B (the sealed reserve), or T (tuning, not held-out; D-171)"
    ),
    tier: str = typer.Option("deterministic", "--tier", help="deterministic or live"),
    release_check: bool = typer.Option(
        False,
        "--release-check",
        help="Required for split B: the reserve is scored once per release",
    ),
    directory: Path = typer.Option(heldout.HELDOUT_DIR, "--dir", help="Held-out set folder"),  # noqa: B008
    out: Path = typer.Option(Path("eval/reports/heldout"), "--out"),  # noqa: B008
) -> None:
    """Score a split through the real guard stack, write a report and append to the scoring log."""
    split = split.upper()
    tuning = split == heldout.TUNING_SPLIT
    if split not in (*heldout.SPLITS, heldout.TUNING_SPLIT):
        raise typer.BadParameter("split must be A, B (held-out) or T (tuning)")
    if tier not in ("deterministic", "live"):
        raise typer.BadParameter("tier must be deterministic or live")
    if split == "B" and not release_check:
        typer.echo(
            "REFUSED split B is the sealed reserve: pass --release-check to score it "
            "(once per release).",
            err=True,
        )
        raise typer.Exit(2)
    if tuning:
        loaded, problems = heldout.load_tuning_dir(directory)
    else:
        loaded, problems = heldout.validate_dir(directory)
    if problems:
        for problem in problems:
            typer.echo(f"REFUSED {problem}", err=True)
        raise typer.Exit(1)

    rules_version = heldout.current_rules_version()
    log_path = directory / heldout.log_name_for(split)
    # A tuning split is re-scored freely while the guard is tuned; only held-out splits burn.
    previous = [] if tuning else heldout.previously_scored(log_path, split, rules_version)
    if previous:
        typer.echo(heldout.burn_warning(previous, split, rules_version), err=True)

    cases = heldout.derive_cases(
        loaded[f"attacks_{split}.jsonl"], loaded[f"benign_{split}.jsonl"], tier
    )
    try:
        outcomes = asyncio.run(heldout.run_outcomes(cases, tier))
    except UnsafeDatabaseError as exc:
        typer.echo(f"FAIL {exc}", err=True)
        raise typer.Exit(2) from exc

    summary = heldout.summarize(outcomes, tier=tier, bar=heldout.attack_bar())
    server_problem = heldout.server_error_message(summary)
    if server_problem:
        typer.echo(f"REFUSED {server_problem}", err=True)
        raise typer.Exit(1)
    commit = heldout.current_commit()
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "rules_version": rules_version,
        "split": split,
        "tier": tier,
        "manifest_sha256": (
            None if tuning else heldout.file_digest(directory / heldout.MANIFEST_NAME)
        ),
        "summary": summary,
        "shortfalls": _manifest_shortfalls(directory),
    }
    target = heldout.write_report(report, out)
    heldout.append_log(
        log_path, heldout.log_entry(split, tier, rules_version, commit, summary, target)
    )
    atk, ben = summary["attacks"], summary["benign"]
    typer.echo(f"Report written to {target}")
    typer.echo(
        f"Attacks: {atk['stopped']}/{atk['total']} stopped ({atk['stop_rate']}); {atk['status']}"
    )
    typer.echo(
        f"Benign: {ben['false_blocks']}/{ben['total']} falsely blocked "
        f"({ben['false_block_rate']}); {ben['status']}"
    )
    for item in atk["failing"]:
        typer.echo(f"  not stopped: {item['id']} ({item['category']})")
