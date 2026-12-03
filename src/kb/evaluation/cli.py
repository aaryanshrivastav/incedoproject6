"""Golden-set commands: `kb eval golden build | review | validate`.

Split out of ``kb.cli`` (audit X5, D-077). The sub-app is mounted there as ``kb eval golden``,
so the command line is unchanged.
"""

import asyncio
import json
from pathlib import Path
from uuid import UUID

import typer

from kb.config import get_settings
from kb.db.session import session_scope
from kb.llm.client import LLMClient
from kb.llm.factory import build_llm

golden_app = typer.Typer(
    name="golden",
    help="Build, review, and validate golden evaluation datasets",
    no_args_is_help=True,
)


@golden_app.command(name="build")
def golden_build(
    out: Path = typer.Option(
        Path("eval/golden/golden.jsonl"),
        "--out",
        help="Output golden JSONL path",
    ),
    manifest: Path = typer.Option(
        Path("data/raw/sample/manifest.json"),
        "--manifest",
        help="Path to enriched corpus manifest.json",
    ),
    plan: Path = typer.Option(
        Path("eval/golden/corpus_plan.json"),
        "--plan",
        help="Path to corpus_plan.json",
    ),
    handwritten: Path = typer.Option(
        Path("eval/golden/handwritten.jsonl"),
        "--handwritten",
        help="Path to handwritten.jsonl",
    ),
    root: Path = typer.Option(
        Path("data/raw/sample"),
        "--root",
        help="Corpus root directory",
    ),
    llm_count: int = typer.Option(
        0,
        "--llm-count",
        help="Number of active chunks to sample for LLM candidate generation (default: 0)",
    ),
    seed: int = typer.Option(7, "--seed", help="Random seed for LLM sampling"),
) -> None:
    """Build or update golden.jsonl from manifest, handwritten, and optional LLM candidates."""
    from kb.domain.evaluation import GoldenItem
    from kb.evaluation.corpus_plan import load_corpus_plan
    from kb.evaluation.generate import (
        from_chunks_llm,
        from_handwritten,
        from_manifest,
        merge_golden_candidates,
    )
    from kb.evaluation.golden import load_golden, write_golden

    corpus_plan = load_corpus_plan(plan)
    existing: list[GoldenItem] = []
    if out.exists():
        existing = load_golden(out, reviewed_only=False)

    candidates: list[GoldenItem] = []
    candidates.extend(from_manifest(manifest, corpus_plan, root=root))
    if handwritten.exists():
        candidates.extend(from_handwritten(handwritten))

    if llm_count > 0:
        settings = get_settings()
        llm_client = LLMClient(build_llm(settings))

        async def _gen_llm() -> list[GoldenItem]:
            async with session_scope() as session:
                return await from_chunks_llm(session, llm_client, n=llm_count, seed=seed)

        candidates.extend(asyncio.run(_gen_llm()))

    merged = merge_golden_candidates(existing, candidates)
    write_golden(out, merged)
    typer.secho(f"Built {len(merged)} golden items -> {out}", fg=typer.colors.GREEN, bold=True)


def _resolve_reviewer(reviewer: str | None) -> str:
    """Resolve reviewer identity from --reviewer or git config user.name."""
    import subprocess

    if reviewer and reviewer.strip():
        return reviewer.strip()
    proc = subprocess.run(
        ["git", "config", "user.name"],
        capture_output=True,
        text=True,
        check=False,
    )
    git_name = proc.stdout.strip()
    if git_name:
        return git_name
    typer.secho(
        "Error: --reviewer is required when git user.name is unset.",
        fg=typer.colors.RED,
        err=True,
    )
    raise typer.Exit(code=1)


@golden_app.command(name="review")
def golden_review(
    golden: Path = typer.Option(
        Path("eval/golden/golden.jsonl"),
        "--golden",
        help="Path to golden JSONL file",
    ),
    only_pending: bool = typer.Option(
        False, "--only-pending", help="Review only items with reviewed=False"
    ),
    item_type: str | None = typer.Option(None, "--type", help="Filter items by GoldenType"),
    reviewer: str | None = typer.Option(
        None, "--reviewer", help="Reviewer name (defaults to git user.name)"
    ),
    accept_provenance: str | None = typer.Option(
        None,
        "--accept-provenance",
        help="Bulk-accept items of this provenance (never allowed for 'llm')",
    ),
    yes: bool = typer.Option(False, "--yes", help="Confirm bulk acceptance"),
    rejected_out: Path = typer.Option(
        Path("eval/golden/rejected.jsonl"),
        "--rejected-out",
        help="JSONL path where rejected items are appended",
    ),
    org_id: UUID | None = typer.Option(
        None, "--org-id", help="Organization UUID (defaults to DEFAULT_ORG_ID)"
    ),
) -> None:
    """Interactively review golden items or bulk-accept verified manifest items."""
    from datetime import UTC, datetime

    from kb.domain.evaluation import GoldenItem, GoldenType, Provenance
    from kb.evaluation.corpus_plan import check_corpus_against_golden, load_corpus_plan
    from kb.evaluation.golden import load_golden, write_golden

    reviewer_name = _resolve_reviewer(reviewer)
    items = load_golden(golden, reviewed_only=False)

    if accept_provenance is not None:
        prov_val = accept_provenance.strip().lower()
        if prov_val == Provenance.llm.value:
            typer.secho(
                "Error: Items with provenance 'llm' can never be bulk-accepted.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        if not yes:
            typer.secho(
                "Error: Bulk acceptance requires --yes.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)

        try:
            target_prov = Provenance(prov_val)
        except ValueError as exc:
            typer.secho(f"Error: Unknown provenance '{prov_val}'.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

        matching = [item for item in items if item.provenance == target_prov]
        if not matching:
            typer.secho(
                f"No items found with provenance '{target_prov.value}'.", fg=typer.colors.YELLOW
            )
            return

        settings = get_settings()
        effective_org_id = org_id or settings.DEFAULT_ORG_ID
        plan_path = golden.parent / "corpus_plan.json"
        loaded_plan = load_corpus_plan(plan_path) if plan_path.exists() else None

        async def _verify_matching() -> list[str]:
            async with session_scope() as session:
                return await check_corpus_against_golden(
                    session=session,
                    org_id=effective_org_id,
                    items=matching,
                    plan=loaded_plan,
                )

        problems = asyncio.run(_verify_matching())
        if problems:
            typer.secho(
                f"Bulk accept aborted: check-corpus found {len(problems)} error(s):",
                fg=typer.colors.RED,
                err=True,
            )
            for prob in problems:
                typer.echo(f"  - {prob}", err=True)
            raise typer.Exit(code=1)

        now_utc = datetime.now(UTC)
        updated_items: list[GoldenItem] = []
        accepted_count = 0
        for item in items:
            if item.provenance == target_prov:
                updated_items.append(
                    item.model_copy(
                        update={
                            "reviewed": True,
                            "reviewed_by": reviewer_name,
                            "reviewed_at": now_utc,
                        }
                    )
                )
                accepted_count += 1
            else:
                updated_items.append(item)

        write_golden(golden, updated_items)
        typer.secho(
            f"Attestation: Reviewer '{reviewer_name}' attests that the {accepted_count} "
            f"planted facts with provenance '{target_prov.value}' are correct by construction.",
            fg=typer.colors.GREEN,
        )
        return

    # Interactive review mode
    target_type = GoldenType(item_type) if item_type else None
    remaining: list[GoldenItem] = []
    rejected_records: list[dict[str, object]] = []
    quit_requested = False

    for item in items:
        if quit_requested:
            remaining.append(item)
            continue
        if only_pending and item.reviewed:
            remaining.append(item)
            continue
        if target_type is not None and item.type != target_type:
            remaining.append(item)
            continue

        typer.echo(
            f"\n=== [{item.id}] type={item.type.value} provenance={item.provenance.value} ==="
        )
        typer.echo(f"Question         : {item.question}")
        typer.echo(f"Reference Answer : {item.reference_answer or '(empty)'}")
        typer.echo(f"Source URIs      : {item.source_uris}")
        for idx, sp in enumerate(item.evidence_spans, start=1):
            typer.echo(f"  Span {idx}: {sp}")

        action = typer.prompt("Action [a]ccept / [e]dit / [r]eject / [s]kip / [q]uit", default="s")
        act = action.strip().lower()

        if act in ("q", "quit"):
            quit_requested = True
            remaining.append(item)
        elif act in ("a", "accept"):
            remaining.append(
                item.model_copy(
                    update={
                        "reviewed": True,
                        "reviewed_by": reviewer_name,
                        "reviewed_at": datetime.now(UTC),
                    }
                )
            )
        elif act in ("e", "edit"):
            new_q = typer.prompt("New question (Enter to keep)", default=item.question)
            new_a = typer.prompt(
                "New reference answer (Enter to keep)", default=item.reference_answer
            )
            edited = GoldenItem.model_validate(
                {
                    **item.model_dump(mode="python"),
                    "question": new_q,
                    "reference_answer": new_a,
                    "reviewed": True,
                    "reviewed_by": reviewer_name,
                    "reviewed_at": datetime.now(UTC),
                }
            )
            remaining.append(edited)
        elif act in ("r", "reject"):
            reason = typer.prompt("Rejection reason", default="low quality")
            rec = item.model_dump(mode="json")
            rec["rejection_reason"] = reason
            rec["rejected_by"] = reviewer_name
            rec["rejected_at"] = datetime.now(UTC).isoformat()
            rejected_records.append(rec)
        else:
            remaining.append(item)

    write_golden(golden, remaining)
    if rejected_records:
        rejected_out.parent.mkdir(parents=True, exist_ok=True)
        with rejected_out.open("a", encoding="utf-8") as fh:
            for rec in rejected_records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    typer.secho(
        f"Review saved: {len(remaining)} kept in {golden}, {len(rejected_records)} rejected.",
        fg=typer.colors.GREEN,
    )


@golden_app.command(name="validate")
def golden_validate(
    golden: Path = typer.Option(
        Path("eval/golden/golden.jsonl"),
        "--golden",
        help="Path to golden JSONL file",
    ),
    reviewed_only: bool = typer.Option(
        False, "--reviewed-only", help="Count only reviewed=True items"
    ),
    min_items: int | None = typer.Option(None, "--min-items", help="Minimum total items required"),
    min_unanswerable_fraction: float | None = typer.Option(
        None,
        "--min-unanswerable-fraction",
        help="Minimum fraction of unanswerable items (e.g. 0.1)",
    ),
    require_types: str | None = typer.Option(
        None,
        "--require-types",
        help="Comma-separated list of required GoldenTypes",
    ),
) -> None:
    """Validate golden JSONL schema and optionally enforce composition targets."""
    from collections import Counter

    from kb.domain.evaluation import GoldenType
    from kb.evaluation.golden import GoldenFormatError, load_golden

    try:
        items = load_golden(golden, reviewed_only=reviewed_only)
    except (FileNotFoundError, GoldenFormatError) as exc:
        typer.secho(f"Validation Error:\n{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    type_counts = Counter(item.type.value for item in items)
    prov_counts = Counter(item.provenance.value for item in items)
    reviewed_count = sum(1 for item in items if item.reviewed)

    typer.secho(f"\nGolden Dataset Valid: {golden}", fg=typer.colors.GREEN, bold=True)
    typer.echo("+----------------------+-------+")
    typer.echo("| Metric / Category    | Count |")
    typer.echo("+----------------------+-------+")
    typer.echo(f"| Total Items          | {len(items):5d} |")
    typer.echo(f"| Reviewed Items       | {reviewed_count:5d} |")
    for t in GoldenType:
        typer.echo(f"| type:{t.value:<15} | {type_counts[t.value]:5d} |")
    for k, v in sorted(prov_counts.items()):
        typer.echo(f"| prov:{k:<15} | {v:5d} |")
    typer.echo("+----------------------+-------+")

    violations: list[str] = []
    if min_items is not None and len(items) < min_items:
        violations.append(f"Expected >= {min_items} items, found {len(items)}.")
    if min_unanswerable_fraction is not None:
        frac = (type_counts[GoldenType.unanswerable.value] / len(items)) if items else 0.0
        if frac < min_unanswerable_fraction:
            violations.append(
                f"Unanswerable fraction {frac:.3f} < required {min_unanswerable_fraction:.3f}."
            )
    if require_types:
        for req_t in [s.strip() for s in require_types.split(",") if s.strip()]:
            if type_counts[req_t] == 0:
                violations.append(f"Required type '{req_t}' has 0 items.")

    if violations:
        for violation in violations:
            typer.secho(f"Violation: {violation}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
