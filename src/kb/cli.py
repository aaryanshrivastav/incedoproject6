"""Command line interface for the knowledge assistant."""

import asyncio
import json
from pathlib import Path
from urllib.parse import urlparse
from uuid import UUID

import typer

from kb import __version__
from kb.config import get_settings
from kb.db.repositories import DocumentRepository, HubRepository
from kb.db.session import session_scope
from kb.domain.models import DocumentScope
from kb.domain.retrieval import AccessContext
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.factory import build_embedder, build_llm, build_reranker
from kb.logging_config import configure_logging
from kb.rag.factory import build_rag_service

app = typer.Typer(
    name="kb",
    help="Enterprise GenAI Knowledge Assistant CLI",
    no_args_is_help=True,
)

docs_app = typer.Typer(
    name="docs",
    help="Inspect ingested knowledge repository documents",
    no_args_is_help=True,
)
app.add_typer(docs_app, name="docs")

eval_app = typer.Typer(
    name="eval",
    help="Evaluation dataset, corpus setup, and benchmark commands",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

golden_app = typer.Typer(
    name="golden",
    help="Build, review, and validate golden evaluation datasets",
    no_args_is_help=True,
)
eval_app.add_typer(golden_app, name="golden")

baseline_app = typer.Typer(
    name="baseline",
    help="Manage evaluation baselines",
    no_args_is_help=True,
)
eval_app.add_typer(baseline_app, name="baseline")

auth_app = typer.Typer(
    name="auth",
    help="Authentication and dev token utilities",
    no_args_is_help=True,
)
app.add_typer(auth_app, name="auth")


@app.callback()
def main() -> None:
    """Enterprise GenAI Knowledge Assistant."""
    try:
        level = get_settings().LOG_LEVEL
    except Exception:
        # Commands that need settings raise their own error. `kb version` must still run
        # without a complete .env, so fall back to the default level here.
        level = "INFO"
    configure_logging(level)


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo(f"kb version {__version__}")


@app.command(name="ingest")
def ingest(
    path: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to file or directory to ingest",
    ),
    hub: str = typer.Option(
        "default",
        "--hub",
        "-h",
        help="Target hub name",
    ),
    scope: str = typer.Option(
        "hub",
        "--scope",
        "-s",
        help="Document scope: 'hub' or 'global'",
    ),
    acl_tag: list[str] = typer.Option(
        None,
        "--acl-tag",
        "-t",
        help="Access control tag (repeatable)",
    ),
    org_id: UUID | None = typer.Option(
        None,
        "--org-id",
        help="Organization UUID (defaults to DEFAULT_ORG_ID)",
    ),
    source_root: Path | None = typer.Option(
        None,
        "--source-root",
        help="Base root directory for relative source_uri computation",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Output raw JSON summary",
    ),
    fail_on_error: bool = typer.Option(
        False,
        "--fail-on-error",
        help="Exit with non-zero status if any files fail",
    ),
) -> None:
    """Ingest a file or directory of documents into the knowledge repository."""
    settings = get_settings()
    effective_org_id = org_id or settings.DEFAULT_ORG_ID

    try:
        doc_scope = DocumentScope(scope.lower())
    except ValueError:
        typer.secho(
            f"Error: Invalid scope '{scope}'. Must be 'hub' or 'global'.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2) from None

    embedder = build_embedder(settings)
    pipeline = IngestionPipeline(embedder=embedder)

    request = IngestRequest(
        org_id=effective_org_id,
        hub_name=hub,
        scope=doc_scope,
        acl_tags=acl_tag or [],
        source_root=source_root,
    )

    summary = asyncio.run(pipeline.ingest_path(path, request))

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "total_files": summary.total_files,
                    "created": summary.created,
                    "updated": summary.updated,
                    "skipped": summary.skipped,
                    "metadata_updated": summary.metadata_updated,
                    "failed": summary.failed,
                    "chunks_created": summary.chunks_created,
                    "failures": summary.failures,
                },
                indent=2,
            )
        )
    else:
        typer.echo("\n--- Ingestion Summary ---")
        typer.echo(f"  Total Files Processed : {summary.total_files}")
        typer.echo(f"  Documents Created     : {summary.created}")
        typer.echo(f"  Documents Updated     : {summary.updated}")
        typer.echo(f"  Documents Skipped     : {summary.skipped}")
        typer.echo(f"  Metadata Updated      : {summary.metadata_updated}")
        typer.echo(f"  Documents Failed      : {summary.failed}")
        typer.echo(f"  Total Chunks Created  : {summary.chunks_created}")

        if summary.failures:
            typer.secho("\nFailures:", fg=typer.colors.RED, bold=True)
            for uri, reason in summary.failures:
                typer.echo(f"  - {uri}: {reason}")

    if fail_on_error and summary.failed > 0:
        raise typer.Exit(code=1)


@docs_app.command(name="list")
def list_docs(
    hub: str | None = typer.Option(
        None,
        "--hub",
        "-h",
        help="Filter by hub name",
    ),
    status: str | None = typer.Option(
        None,
        "--status",
        "-s",
        help="Filter by document status (active, superseded, failed)",
    ),
    org_id: UUID | None = typer.Option(
        None,
        "--org-id",
        help="Organization UUID (defaults to DEFAULT_ORG_ID)",
    ),
) -> None:
    """List documents stored in the knowledge repository."""
    settings = get_settings()
    effective_org_id = org_id or settings.DEFAULT_ORG_ID

    async def _list() -> None:
        async with session_scope() as session:
            doc_repo = DocumentRepository(session)
            hub_repo = HubRepository(session)

            hub_id = None
            if hub is not None:
                # Look the hub up only: listing must never create one.
                hub_model = await hub_repo.get_by_name(effective_org_id, hub)
                if hub_model is None:
                    typer.echo(f"No hub named {hub!r}.", err=True)
                    raise typer.Exit(code=1)
                hub_id = hub_model.id

            docs = await doc_repo.list(effective_org_id, hub_id=hub_id, status=status)

            if not docs:
                typer.echo("No documents found matching criteria.")
                return

            header = (
                f"{'ID':<38} {'VER':<5} {'STATUS':<12} {'SCOPE':<8} {'TITLE':<25} {'SOURCE URI'}"
            )
            typer.echo(header)
            typer.echo("-" * len(header))
            for d in docs:
                title_preview = d.title[:23] + ".." if len(d.title) > 25 else d.title
                doc_id_str = str(d.id)
                typer.echo(
                    f"{doc_id_str:<38} {d.version:<5} {d.status:<12} {d.scope:<8} "
                    f"{title_preview:<25} {d.source_uri}"
                )

    asyncio.run(_list())


@docs_app.command(name="delete")
def delete_doc(
    document_id: UUID = typer.Argument(..., help="Document UUID (see `kb docs list`)"),
    org_id: UUID | None = typer.Option(
        None,
        "--org-id",
        help="Organization UUID (defaults to DEFAULT_ORG_ID)",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Soft-delete a document: it stops being retrieved; rows and history are kept."""
    from sqlalchemy import select

    from kb.db.models import DocumentModel

    settings = get_settings()
    effective_org_id = org_id or settings.DEFAULT_ORG_ID

    async def _delete() -> None:
        async with session_scope() as session:
            doc = (
                await session.execute(
                    select(DocumentModel).where(
                        DocumentModel.id == document_id,
                        DocumentModel.org_id == effective_org_id,
                        DocumentModel.status.in_(("active", "failed")),
                    )
                )
            ).scalar_one_or_none()
            if doc is None:
                typer.secho(
                    f"No active or failed document {document_id} in org {effective_org_id}.",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(code=1)
            if not yes and not typer.confirm(f"Delete '{doc.title}' (version {doc.version})?"):
                typer.echo("Aborted.")
                raise typer.Exit(code=1)
            await DocumentRepository(session).soft_delete(doc.id)
        typer.echo(f"Deleted document {document_id}.")

    asyncio.run(_delete())


@app.command(name="ask")
def ask(
    question: str = typer.Argument(
        ...,
        help="Question to ask the knowledge assistant",
    ),
    hub: str = typer.Option(
        "default",
        "--hub",
        "-h",
        help="Target hub name",
    ),
    user_tags: list[str] = typer.Option(
        None,
        "--user-tag",
        "-t",
        help="User access control tag (repeatable)",
    ),
    org_id: UUID | None = typer.Option(
        None,
        "--org-id",
        "-o",
        help="Organization UUID (defaults to DEFAULT_ORG_ID from settings)",
    ),
    no_rerank: bool = typer.Option(
        False,
        "--no-rerank",
        help="Disable reranker stage and rely solely on fused hybrid retrieval",
    ),
    show_context: bool = typer.Option(
        False,
        "--show-context",
        help="Print retrieved and assembled context items",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Output raw AnswerResult as JSON",
    ),
) -> None:
    """Ask a question grounded in the knowledge repository with verifiable citations.

    Note: This CLI is a trusted development tool allowing manual specification of hub and
    user tags. In production, the API (Phase 4) derives identity, org_id, and ACL tags
    strictly from the verified auth token.
    """
    settings = get_settings()
    effective_org_id = org_id or settings.DEFAULT_ORG_ID
    tags_set = frozenset(user_tags) if user_tags else frozenset()

    async def _ask() -> None:
        async with session_scope() as session:
            # 1. Look up hub by name
            hub_repo = HubRepository(session)
            hub_model = await hub_repo.get_by_name(effective_org_id, hub)
            if hub_model is None:
                typer.secho(
                    f"Error: Hub '{hub}' not found in organization '{effective_org_id}'.",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(code=1)

            hub_id = hub_model.id

        # 2. Build the pipeline through the shared factory (same settings as the API)
        from kb.db.session import get_session_factory

        rag_service = build_rag_service(
            settings,
            session_factory=get_session_factory(),
            embedder=build_embedder(settings),
            reranker=build_reranker(settings),
            llm_client=LLMClient(build_llm(settings)),
            overrides={"rerank.enabled": settings.RERANK_ENABLED and not no_rerank},
        )
        access = AccessContext(
            org_id=effective_org_id,
            hub_id=hub_id,
            user_tags=tags_set,
        )

        # 3. One retrieval + generation run; the trace carries the assembled context
        result, trace = await rag_service.ask_detailed(question, access)

        if show_context:
            bundle = trace.bundle
            summary_line = (
                f"\n--- Assembled Context ({len(bundle.items)} chunks, "
                f"{bundle.total_tokens} tokens) ---"
            )
            typer.echo(summary_line)
            for idx, item in enumerate(bundle.items, start=1):
                typer.echo(
                    f"[{idx}] Chunk ID: {item.chunk_id} | Doc: {item.document_title} "
                    f"(Score: {item.final_score:.4f})"
                )
                typer.echo(
                    f"    Page: {item.page} | Section: {item.section} | URI: {item.source_uri}"
                )
                typer.echo(f"    Text: {item.text[:120]}...\n")

        # 4. Render output
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
            return

        if result.refusal:
            typer.secho(f"\nRefusal ({result.refusal_reason}):", fg=typer.colors.YELLOW, bold=True)
            typer.echo(result.answer)
            return

        typer.secho("\nAnswer:", fg=typer.colors.GREEN, bold=True)
        typer.echo(result.answer)

        if result.citations:
            typer.secho("\nSources:", bold=True)
            for idx, cit in enumerate(result.citations, start=1):
                page_str = f"Page {cit.page}" if cit.page is not None else "Page N/A"
                sec_str = f"Section: {cit.section}" if cit.section else ""
                loc_str = f" ({page_str}, {sec_str})" if sec_str else f" ({page_str})"
                trunc_suffix = "..." if cit.snippet_truncated else ""
                typer.echo(f"[{idx}] {cit.document_title}{loc_str} - {cit.source_uri}")
                typer.echo(f'    "{cit.snippet}{trunc_suffix}"\n')

    asyncio.run(_ask())


_LOCAL_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _guard_eval_database(database_url: str, *, allow_remote: bool) -> None:
    """Show which database host an eval command will use and refuse non-local hosts.

    `kb eval setup` ingests a corpus and `kb eval run` queries it, so pointing them at a shared
    or production database by accident is costly. Only the host is printed, never credentials.
    """
    host = urlparse(database_url).hostname or ""
    typer.echo(f"Database host: {host or '<unknown>'}")
    if host in _LOCAL_DB_HOSTS or allow_remote:
        return
    typer.secho(
        f"Refusing to run against non-local database host '{host or '<unknown>'}'. "
        "Point DATABASE_URL at a local database, or pass --allow-remote-db if this is intended.",
        fg=typer.colors.RED,
        err=True,
    )
    raise typer.Exit(code=1)


@eval_app.command(name="setup")
def eval_setup(
    plan: Path = typer.Option(
        Path("eval/golden/corpus_plan.json"),
        "--plan",
        help="Path to corpus plan JSON file",
    ),
    root: Path = typer.Option(
        Path("data/raw/sample"),
        "--root",
        help="Corpus root directory",
    ),
    org_id: UUID | None = typer.Option(
        None, "--org-id", help="Organization UUID (defaults to DEFAULT_ORG_ID)"
    ),
    allow_remote_db: bool = typer.Option(
        False,
        "--allow-remote-db",
        help="Allow a DATABASE_URL whose host is not localhost",
    ),
) -> None:
    """Idempotently ingest evaluation corpus files according to a corpus plan."""
    from kb.db.session import get_session_factory
    from kb.evaluation.corpus_plan import load_corpus_plan

    settings = get_settings()
    _guard_eval_database(settings.DATABASE_URL, allow_remote=allow_remote_db)
    effective_org_id = org_id or settings.DEFAULT_ORG_ID
    corpus_plan = load_corpus_plan(plan)
    assignments = corpus_plan.resolve_files(root)

    if not assignments:
        typer.secho(f"No files matched plan '{plan}' under '{root}'.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    embedder = build_embedder(settings)
    session_factory = get_session_factory()
    pipeline = IngestionPipeline(embedder=embedder, session_factory=session_factory)

    async def _setup() -> None:
        total_created = 0
        total_updated = 0
        total_skipped = 0
        total_meta_updated = 0
        total_failed = 0
        total_chunks = 0

        for file_path, group in assignments:
            req = IngestRequest(
                org_id=effective_org_id,
                hub_name=group.hub,
                scope=group.scope,
                acl_tags=list(group.acl_tags),
                source_root=root,
            )
            res = await pipeline.ingest_file(file_path, req)
            total_chunks += res.chunks_created
            if res.status.value == "created":
                total_created += 1
            elif res.status.value == "updated":
                total_updated += 1
            elif res.status.value == "skipped":
                total_skipped += 1
            elif res.status.value == "metadata_updated":
                total_meta_updated += 1
            elif res.status.value == "failed":
                total_failed += 1

        typer.echo("\n--- Eval Corpus Setup Summary ---")
        typer.echo(f"  Files Processed  : {len(assignments)}")
        typer.echo(f"  Created          : {total_created}")
        typer.echo(f"  Updated          : {total_updated}")
        typer.echo(f"  Skipped          : {total_skipped}")
        typer.echo(f"  Metadata Updated : {total_meta_updated}")
        typer.echo(f"  Failed           : {total_failed}")
        typer.echo(f"  New Chunks       : {total_chunks}")

    asyncio.run(_setup())


@eval_app.command(name="check-corpus")
def eval_check_corpus(
    golden: Path = typer.Option(
        Path("eval/golden/golden.jsonl"),
        "--golden",
        help="Path to golden JSONL file",
    ),
    root: Path = typer.Option(
        Path("data/raw/sample"),
        "--root",
        help="Corpus root directory",
    ),
    plan: Path | None = typer.Option(
        Path("eval/golden/corpus_plan.json"),
        "--plan",
        help="Optional corpus plan JSON for verifying ACL/hub metadata",
    ),
    org_id: UUID | None = typer.Option(
        None, "--org-id", help="Organization UUID (defaults to DEFAULT_ORG_ID)"
    ),
) -> None:
    """Preflight check verifying documents, ACL/hub metadata, spans, and unanswerable tokens."""
    from kb.evaluation.corpus_plan import check_corpus_against_golden, load_corpus_plan
    from kb.evaluation.golden import GoldenFormatError, load_golden

    settings = get_settings()
    effective_org_id = org_id or settings.DEFAULT_ORG_ID

    try:
        items = load_golden(golden, reviewed_only=False)
    except (FileNotFoundError, GoldenFormatError) as exc:
        typer.secho(f"Golden Format Error:\n{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    loaded_plan = load_corpus_plan(plan) if plan is not None and plan.exists() else None

    async def _check() -> list[str]:
        async with session_scope() as session:
            return await check_corpus_against_golden(
                session=session,
                org_id=effective_org_id,
                items=items,
                plan=loaded_plan,
                root=root,
            )

    problems = asyncio.run(_check())
    if problems:
        typer.secho(f"Corpus Preflight FAILED ({len(problems)} problem(s)):", fg=typer.colors.RED)
        for prob in problems:
            typer.echo(f"  - {prob}")
        raise typer.Exit(code=1)

    typer.secho(
        f"Corpus Preflight PASSED: all {len(items)} golden items verified against active corpus.",
        fg=typer.colors.GREEN,
        bold=True,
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


@eval_app.command(name="run")
def eval_run(
    golden: Path = typer.Option(
        Path("eval/golden/golden.jsonl"),
        "--golden",
        help="Path to golden JSONL file",
    ),
    out: Path = typer.Option(
        Path("eval/reports"),
        "--out",
        help="Output directory for timestamped evaluation report",
    ),
    include_unreviewed: bool = typer.Option(
        False,
        "--include-unreviewed",
        help="Include unreviewed items (stamps report exploratory=true; never baselined)",
    ),
    no_judge: bool = typer.Option(
        False,
        "--no-judge",
        help="Skip LLM-as-a-judge metrics",
    ),
    set_overrides: list[str] = typer.Option(
        [],
        "--set",
        help="In-memory config override (key=value)",
    ),
    limit: int | None = typer.Option(None, "--limit", help="Limit number of items evaluated"),
    concurrency: int = typer.Option(4, "--concurrency", help="Max concurrent evaluations"),
    k_values: str = typer.Option("1,3,5,8", "--k", help="Comma-separated k values for retrieval"),
    plan: Path | None = typer.Option(
        Path("eval/golden/corpus_plan.json"),
        "--plan",
        help="Corpus plan JSON for preflight verification",
    ),
    root: Path = typer.Option(
        Path("data/raw/sample"),
        "--root",
        help="Corpus root directory for preflight verification",
    ),
    allow_remote_db: bool = typer.Option(
        False,
        "--allow-remote-db",
        help="Allow a DATABASE_URL whose host is not localhost",
    ),
) -> None:
    """Run evaluation suite over golden dataset and write report.json + report.md."""
    from kb.db.session import get_session_factory
    from kb.evaluation.corpus_plan import load_corpus_plan
    from kb.evaluation.metrics.judge import NativeJudgeEvaluator
    from kb.evaluation.runner import (
        apply_config_overrides,
        parse_set_overrides,
        run_evaluation,
    )
    from kb.llm.factory import ConfigError, build_judge

    settings = get_settings()
    _guard_eval_database(settings.DATABASE_URL, allow_remote=allow_remote_db)
    try:
        overrides = parse_set_overrides(set_overrides)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    ret_cfg, rerank_cfg, ctx_cfg, min_score = apply_config_overrides(settings, overrides)
    ks = tuple(int(part.strip()) for part in k_values.split(",") if part.strip())

    try:
        embedder = build_embedder(settings)
        reranker = build_reranker(settings)
        llm = build_llm(settings)
        judge_llm = None if no_judge else build_judge(settings)
    except ConfigError as exc:
        typer.secho(f"Configuration Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    session_factory = get_session_factory()
    rag_service = build_rag_service(
        settings,
        session_factory=session_factory,
        embedder=embedder,
        reranker=reranker,
        llm_client=LLMClient(llm),
        overrides=overrides,
    )
    judge_eval = NativeJudgeEvaluator(LLMClient(judge_llm)) if judge_llm is not None else None
    loaded_plan = load_corpus_plan(plan) if plan is not None and plan.exists() else None

    models = {
        "llm": getattr(llm, "model_name", settings.LLM_MODEL or settings.LLM_PROVIDER),
        "embedder": getattr(embedder, "model_name", settings.EMBEDDING_MODEL),
        "reranker": settings.RERANKER_MODEL or settings.RERANKER_PROVIDER,
        "judge": (
            getattr(judge_llm, "model_name", settings.JUDGE_MODEL or settings.JUDGE_PROVIDER)
            if judge_llm is not None
            else "none"
        ),
    }

    async def _run() -> None:
        report, report_dir = await run_evaluation(
            golden_path=golden,
            out_dir=out,
            session_factory=session_factory,
            rag_service=rag_service,
            settings=settings,
            retrieval_cfg=ret_cfg,
            rerank_cfg=rerank_cfg,
            context_cfg=ctx_cfg,
            refusal_min_score=min_score,
            models=models,
            judge=judge_eval,
            plan=loaded_plan,
            corpus_root=root,
            include_unreviewed=include_unreviewed,
            limit=limit,
            concurrency=concurrency,
            ks=ks,
        )
        typer.secho(f"\nEvaluation Complete -> {report_dir}", fg=typer.colors.GREEN, bold=True)
        typer.echo(f"  Items       : {report.item_count} (exploratory={report.exploratory})")
        typer.echo(f"  Config Hash : {report.config_hash[:12]}")
        for warn in report.warnings:
            typer.secho(f"  WARNING: {warn}", fg=typer.colors.YELLOW)
        if report.failed_items:
            for failure in report.failed_items:
                typer.secho(
                    f"  FAILED {failure.id}: {failure.error_type}: {failure.message}",
                    fg=typer.colors.RED,
                    err=True,
                )
            # The report is written, but a run with failed items must not look successful.
            raise typer.Exit(code=1)

    try:
        asyncio.run(_run())
    except ValueError as exc:
        typer.secho(f"Evaluation Error:\n{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@baseline_app.command(name="set")
def eval_baseline_set(
    report_dir: Path = typer.Argument(..., help="Path to evaluation report directory"),
    name: str = typer.Option("default", "--name", help="Baseline name (default: 'default')"),
    baselines_dir: Path = typer.Option(
        Path("eval/baselines"),
        "--baselines-dir",
        help="Directory for committed baseline files",
    ),
) -> None:
    """Promote a non-exploratory, valid evaluation report to eval/baselines/<name>.json."""
    from kb.evaluation.gate import save_baseline

    try:
        out_path = save_baseline(report_dir, name=name, baselines_dir=baselines_dir)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Baseline Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(f"Baseline saved -> {out_path}", fg=typer.colors.GREEN, bold=True)
    typer.echo("Note: Updating a baseline should be committed in its own deliberate commit.")


@eval_app.command(name="gate")
def eval_gate(
    report: Path = typer.Option(..., "--report", help="Path to candidate report directory"),
    baseline: Path = typer.Option(
        Path("eval/baselines/default.json"),
        "--baseline",
        help="Path to baseline JSON file",
    ),
    thresholds: Path = typer.Option(
        Path("eval/thresholds.json"),
        "--thresholds",
        help="Path to thresholds JSON file",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON gate result"),
    allow_golden_change: bool = typer.Option(
        False,
        "--allow-golden-change",
        help="Allow golden_hash mismatch against baseline",
    ),
) -> None:
    """Check evaluation report against baseline and thresholds. Exits non-zero on regression."""
    from kb.evaluation.gate import evaluate_gate

    result = evaluate_gate(
        report_path=report,
        baseline_path=baseline,
        thresholds_path=thresholds,
        allow_golden_change=allow_golden_change,
    )

    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        for info in result.info_messages:
            typer.secho(info, fg=typer.colors.CYAN)
        for hf in result.hard_failures:
            typer.secho(hf, fg=typer.colors.RED, bold=True)

        typer.echo("\n| Metric | Baseline | Current | Delta | StdErr | Threshold | Status |")
        typer.echo("|---|---|---|---|---|---|---|")
        for row in result.rows:
            b_str = f"{row.baseline:.4f}" if row.baseline is not None else "N/A"
            c_str = f"{row.current:.4f}" if row.current is not None else "N/A"
            d_str = f"{row.delta:+.4f}" if row.delta is not None else "N/A"
            se_str = f"{row.std_error:.4f}" if row.std_error is not None else "N/A"
            typer.echo(
                f"| {row.metric} | {b_str} | {c_str} | {d_str} | {se_str} | "
                f"{row.threshold} | {row.status} |"
            )

    if not result.passed:
        raise typer.Exit(code=1)


@eval_app.command(name="calibrate")
def eval_calibrate(
    report: Path = typer.Option(..., "--report", help="Path to evaluation report directory"),
    max_false_refusal: float = typer.Option(
        0.10,
        "--max-false-refusal",
        help="Maximum allowed false refusal rate on answerable items",
    ),
) -> None:
    """Sweep REFUSAL_MIN_SCORE thresholds and recommend optimal threshold without editing config."""
    from kb.evaluation.calibrate import calibrate_report

    res = calibrate_report(report, max_false_refusal_rate=max_false_refusal)
    typer.secho(f"\n{res.caveat}", fg=typer.colors.YELLOW)
    typer.echo("\n| Threshold | False Refusal | Missed Refusal | Balanced Accuracy |")
    typer.echo("|---|---|---|---|")
    for pt in res.points:
        typer.echo(
            f"| {pt.threshold:.4f} | {pt.false_refusal_rate:.4f} | "
            f"{pt.missed_refusal_rate:.4f} | {pt.balanced_accuracy:.4f} |"
        )
    if res.recommended_threshold is not None:
        typer.secho(
            f"\nRecommended REFUSAL_MIN_SCORE: {res.recommended_threshold:.4f} "
            f"(balanced_accuracy={res.recommended_balanced_accuracy:.4f})",
            fg=typer.colors.GREEN,
            bold=True,
        )
    else:
        typer.secho(
            "\nNo threshold satisfied the false_refusal_rate constraint.", fg=typer.colors.RED
        )


@auth_app.command(name="issue-token")
def auth_issue_token(
    user: str = typer.Option(..., "--user", help="Subject user_id (sub claim)"),
    org: UUID | None = typer.Option(
        None, "--org", help="Organization UUID (defaults to DEFAULT_ORG_ID)"
    ),
    tag: list[str] = typer.Option([], "--tag", help="ACL tag (repeatable)"),
    hub: list[str] = typer.Option([], "--hub", help="Hub name or UUID (repeatable)"),
    role: list[str] = typer.Option(["reader"], "--role", help="Role (repeatable)"),
    ttl: int = typer.Option(3600, "--ttl", help="Token lifetime in seconds"),
) -> None:
    """Issue a signed dev HS256 JWT without logging it."""
    from sqlalchemy import select

    from kb.api.auth import VALID_ROLES, issue_hs256_token
    from kb.db.models import HubModel

    settings = get_settings()
    effective_org = org or settings.DEFAULT_ORG_ID

    invalid = [r for r in role if r not in VALID_ROLES]
    if not role or invalid:
        typer.secho(f"Invalid role(s): {invalid}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    async def _resolve_hubs() -> list[UUID]:
        resolved: list[UUID] = []
        if not hub:
            return resolved
        async with session_scope() as session:
            for hub_ref in hub:
                try:
                    hub_uuid = UUID(hub_ref)
                    stmt = select(HubModel.id).where(
                        HubModel.id == hub_uuid, HubModel.org_id == effective_org
                    )
                except ValueError:
                    stmt = select(HubModel.id).where(
                        HubModel.name == hub_ref, HubModel.org_id == effective_org
                    )
                found = (await session.execute(stmt)).scalar_one_or_none()
                if found is None:
                    typer.secho(
                        f"Hub '{hub_ref}' not found in org '{effective_org}'.",
                        fg=typer.colors.RED,
                        err=True,
                    )
                    raise typer.Exit(code=1)
                resolved.append(UUID(str(found)))
        return resolved

    hub_uuids = asyncio.run(_resolve_hubs())
    token = issue_hs256_token(
        settings=settings,
        user_id=user,
        org_id=effective_org,
        tags=tag,
        hubs=hub_uuids,
        roles=role,
        ttl_seconds=ttl,
    )
    typer.echo(token)


if __name__ == "__main__":
    app()


@auth_app.command(name="purge-guests")
def auth_purge_guests(
    older_than_hours: int | None = typer.Option(
        None,
        "--older-than-hours",
        min=1,
        help="Only purge guest workspaces older than this (default: GUEST_RETENTION_HOURS)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report counts without deleting"),
) -> None:
    """Delete expired anonymous guest workspaces (hubs, documents, chunks, conversations)."""
    from datetime import UTC, datetime, timedelta

    from kb.db.repositories import purge_guest_workspaces

    settings = get_settings()
    hours = older_than_hours or settings.GUEST_RETENTION_HOURS
    cutoff = datetime.now(UTC) - timedelta(hours=hours)

    async def _purge() -> tuple[int, int]:
        async with session_scope() as session:
            return await purge_guest_workspaces(session, cutoff, dry_run=dry_run)

    hubs, docs = asyncio.run(_purge())
    verb = "Would delete" if dry_run else "Deleted"
    typer.echo(f"{verb} {hubs} guest hub(s) and {docs} document(s) older than {hours}h.")
