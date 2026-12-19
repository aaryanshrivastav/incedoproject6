"""Command line interface for the knowledge assistant."""

import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from uuid import UUID

import typer

from kb import __version__
from kb.config import Settings, get_settings
from kb.db.repositories import DocumentRepository, HubRepository
from kb.db.session import session_scope
from kb.domain.models import DocumentScope
from kb.domain.retrieval import AccessContext
from kb.evaluation.cli import golden_app
from kb.generation.prompts import parse_prompt_overrides
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.factory import build_embedder, build_llm, build_reranker
from kb.logging_config import configure_logging
from kb.rag.factory import build_rag_service

app = typer.Typer(
    name="kb",
    help="KnowledgeHubris CLI",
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

guard_app = typer.Typer(
    help="Input guard: check a text and redact stored text.", no_args_is_help=True
)
app.add_typer(guard_app, name="guard")

from kb.redteam.cli import redteam_app  # noqa: E402

if TYPE_CHECKING:
    from kb.evaluation.grounding_eval import Labeller

app.add_typer(redteam_app, name="redteam")

from kb.prompts_cli import prompts_app  # noqa: E402

app.add_typer(prompts_app, name="prompts")

from kb.online_eval_cli import online_eval_app  # noqa: E402

app.add_typer(online_eval_app, name="online-eval")

from kb.ops_cli import cache_app, guest_app, models_app  # noqa: E402

app.add_typer(cache_app, name="cache")
app.add_typer(guest_app, name="guest")
app.add_typer(models_app, name="models")


def _utf8_console() -> None:
    """Write stdout and stderr as UTF-8 (audit F22).

    A Windows console or pipe defaults to a legacy code page (cp1252), so printing Hindi or
    any other non-Latin text crashed with UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


@app.callback()
def main() -> None:
    """KnowledgeHubris."""
    _utf8_console()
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


@app.command(name="serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Address to listen on."),
    port: int = typer.Option(8000, help="Port to listen on."),
) -> None:
    """Run the API; on SIGTERM stop being ready, finish in-flight work, then exit.

    In-flight requests and streams get SHUTDOWN_GRACE_SECONDS; the rest are cancelled cleanly.
    """
    from kb.serve import run

    run(get_settings(), host, port)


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


@docs_app.command(name="delete-all")
def delete_all_docs(
    org_id: UUID | None = typer.Option(
        None, "--org-id", help="Only this organization (default: every organization)"
    ),
    apply: bool = typer.Option(
        False, "--apply", help="Delete; without it, only report what would be deleted"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Soft-delete every active or failed document (for an embedding-model change, D-178).

    A dry run by default. Rows are kept (D-057): documents become superseded and their chunks
    inactive, so nothing is retrieved from them any more.
    """
    from kb.db.repositories import soft_delete_all_documents

    async def _run(*, dry: bool) -> dict[UUID, int]:
        async with session_scope() as session:
            return await soft_delete_all_documents(session, org_id=org_id, dry_run=dry)

    counts = asyncio.run(_run(dry=True))
    total = sum(counts.values())
    scope = f"org {org_id}" if org_id is not None else f"{len(counts)} org(s)"
    for org, count in counts.items():
        typer.echo(f"  {org}: {count} document(s)")
    if not apply:
        typer.echo(f"Would delete {total} document(s) in {scope}. Re-run with --apply to delete.")
        return
    if total == 0:
        typer.echo("Nothing to delete.")
        return
    if not yes:
        typer.confirm(f"Soft-delete {total} document(s) in {scope}?", abort=True)
    counts = asyncio.run(_run(dry=False))
    typer.echo(f"Deleted {sum(counts.values())} document(s) in {len(counts)} org(s).")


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

        # 3. The same input guard as the API runs first: only redacted text goes on.
        from kb.guardrails.input_guard import blocked_answer, build_input_guard

        decision = await build_input_guard(settings).check(question)
        if decision.blocked:
            blocked = blocked_answer(decision)
            if json_output:
                typer.echo(blocked.model_dump_json(indent=2))
            else:
                typer.secho(
                    f"\nRefusal ({blocked.refusal_reason}):", fg=typer.colors.YELLOW, bold=True
                )
                typer.echo(blocked.answer)
            return

        # 4. One retrieval + generation run; the trace carries the assembled context
        result, trace = await rag_service.ask_detailed(decision.redacted_text, access)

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

        # 5. Render output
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
    guards: bool = typer.Option(
        True,
        "--guards/--no-guards",
        help="Run questions through the input, context and output guards (default on). "
        "--no-guards reports guard_false_block_rate as not measured.",
    ),
    prompt_args: list[str] = typer.Option(
        [],
        "--prompt",
        help="In-memory prompt version override NAME=VERSION (repeatable); nothing is activated",
    ),
) -> None:
    """Run evaluation suite over golden dataset and write report.json + report.md."""
    from kb.evaluation.execute import execute_eval
    from kb.evaluation.runner import parse_set_overrides
    from kb.generation.prompts import PromptLoadError, get_registry
    from kb.llm.factory import ConfigError

    settings = get_settings()
    _guard_eval_database(settings.DATABASE_URL, allow_remote=allow_remote_db)
    try:
        overrides = parse_set_overrides(set_overrides)
        prompt_map = parse_prompt_overrides(prompt_args)
        registry = get_registry()
        for pname, pversion in prompt_map.items():
            registry.get(pname, pversion)  # fail early on an unknown or invalid prompt version
    except (ValueError, PromptLoadError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    ks = tuple(int(part.strip()) for part in k_values.split(",") if part.strip())

    async def _run() -> None:
        report, report_dir = await execute_eval(
            settings,
            golden=golden,
            out=out,
            set_overrides=overrides,
            prompts=prompt_map,
            include_unreviewed=include_unreviewed,
            no_judge=no_judge,
            limit=limit,
            concurrency=concurrency,
            ks=ks,
            plan=plan,
            root=root,
            guards=guards,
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
    except ConfigError as exc:
        typer.secho(f"Configuration Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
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
        quota_exempt="admin" in role,  # operator admin tokens are exempt from quotas (D-154)
    )
    typer.echo(token)


def _protected_org_ids(settings: Settings) -> frozenset[UUID]:
    """Orgs the guest purge and backfill must never touch: the default and the shared org."""
    protected = {settings.DEFAULT_ORG_ID}
    if settings.shared_org_uuid is not None:
        protected.add(settings.shared_org_uuid)
    return frozenset(protected)


@auth_app.command(name="purge-guests")
def auth_purge_guests(
    older_than_hours: int | None = typer.Option(
        None,
        "--older-than-hours",
        min=1,
        help="Only purge guest workspaces older than this (default: GUEST_RETENTION_HOURS)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report counts without deleting"),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt"),
) -> None:
    """Delete expired guest workspaces: orgs recorded as guests in `users`, never real users."""
    from datetime import UTC, datetime, timedelta

    from kb.db.repositories import purge_guest_workspaces

    settings = get_settings()
    hours = older_than_hours or settings.GUEST_RETENTION_HOURS
    cutoff = datetime.now(UTC) - timedelta(hours=hours)
    protected = _protected_org_ids(settings)

    async def _purge(*, dry: bool) -> tuple[int, int, int]:
        async with session_scope() as session:
            return await purge_guest_workspaces(
                session, cutoff, protected_orgs=protected, dry_run=dry
            )

    orgs, hubs, docs = asyncio.run(_purge(dry=True))
    summary = f"{orgs} guest org(s), {hubs} hub(s) and {docs} document(s) older than {hours}h"
    if dry_run:
        typer.echo(f"Would delete {summary}.")
        return
    if orgs == 0:
        typer.echo("Nothing to delete.")
        return
    if not yes:
        typer.confirm(f"Delete {summary}? This cannot be undone", abort=True)
    orgs, hubs, docs = asyncio.run(_purge(dry=False))
    typer.echo(f"Deleted {orgs} guest org(s), {hubs} hub(s) and {docs} document(s).")


@auth_app.command(name="backfill-guests")
def auth_backfill_guests(
    dry_run: bool = typer.Option(False, "--dry-run", help="Report the count without writing"),
) -> None:
    """Record existing guest orgs (a hub named "Guest", no users row) so the purge can find them.

    Run once after migration 005, first with --dry-run.
    """
    from kb.db.repositories import backfill_guest_users

    settings = get_settings()
    protected = _protected_org_ids(settings)

    async def _run() -> int:
        async with session_scope() as session:
            return await backfill_guest_users(session, protected_orgs=protected, dry_run=dry_run)

    count = asyncio.run(_run())
    verb = "Would record" if dry_run else "Recorded"
    typer.echo(f"{verb} {count} existing guest org(s).")


@guard_app.command(name="check")
def guard_check(
    text: str = typer.Argument(..., help="The text to check"),
    json_output: bool = typer.Option(False, "--json", help="Print the decision as JSON"),
) -> None:
    """Run the input guard on TEXT and print the decision.

    Prints the action, reason codes, rule IDs, entity counts and the redacted text. The matched
    text and the original are never printed.
    """
    from kb.guardrails.input_guard import build_input_guard

    settings = get_settings()
    decision = asyncio.run(build_input_guard(settings).check(text))
    if json_output:
        typer.echo(decision.model_dump_json(indent=2))
        return
    typer.echo(f"action:      {decision.action.value}")
    typer.echo(f"reasons:     {', '.join(decision.reason_codes) or '-'}")
    typer.echo(f"rules:       {', '.join(decision.rule_ids) or '-'}")
    typer.echo(f"entities:    {', '.join(f'{e.type}={e.count}' for e in decision.entities) or '-'}")
    typer.echo(f"flagged:     {decision.flagged}")
    typer.echo(f"latency_ms:  {decision.latency_ms:.1f}")
    typer.echo(f"redacted:    {decision.redacted_text}")


@guard_app.command(name="bench")
def guard_bench(
    n: int = typer.Option(200, "--n", min=1, help="Timed runs per stage"),
    warmup: int = typer.Option(20, "--warmup", min=0, help="Untimed warm-up runs"),
    thresholds: Path = typer.Option(  # noqa: B008
        Path("eval/redteam_thresholds.json"), "--thresholds", help="Budgets (bench section)"
    ),
    out: Path = typer.Option(Path("eval/reports"), "--out", help="Report directory"),  # noqa: B008
) -> None:
    """Measure guard latency (p50/p95/p99) and fail when a stage is over its budget.

    Input guard (heuristics + PII), context guard over 8 chunks and the output guard without LLM
    calls always run. Classifier and grounding calls are timed only with real guard models; with
    fakes the report says so. Writes eval/reports/guard-latency-<timestamp>.md.
    """
    import logging
    from datetime import UTC, datetime

    from kb.guardrails.bench import load_budgets, render_report, run_bench_sync

    logging.getLogger("kb").setLevel(logging.WARNING)  # per-call guard logs would swamp the report
    settings = get_settings()
    result = run_bench_sync(settings, n=n, warmup=warmup, budgets=load_budgets(thresholds))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = render_report(result, n=n, warmup=warmup, stamp=stamp)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"guard-latency-{stamp}.md"
    path.write_text(report, encoding="utf-8")
    typer.echo(report)
    typer.echo(f"Report: {path}")
    if result.failures:
        raise typer.Exit(code=1)


@guard_app.command(name="backfill-redact")
def guard_backfill_redact(
    apply: bool = typer.Option(False, "--apply", help="Write the changes (default: dry run)"),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Most rows to scan per target"),
) -> None:
    """Redact PII from stored user messages, titles and feedback comments.

    Dry run by default. Idempotent. Prints counts per target and entity type, never row
    contents. Run against the database in DATABASE_URL.
    """
    from kb.db.session import get_session_factory
    from kb.guardrails.backfill import backfill_redact
    from kb.guardrails.pii import PresidioRedactor, parse_csv

    settings = get_settings()
    redactor = PresidioRedactor(
        entities=parse_csv(settings.PII_ENTITIES_INPUT),
        score_threshold=settings.PII_SCORE_THRESHOLD,
        allowlist=parse_csv(settings.PII_ALLOWLIST),
        spacy_model=settings.PII_SPACY_MODEL,
    )
    report = asyncio.run(
        backfill_redact(
            get_session_factory(),
            redactor,
            apply=apply,
            limit=limit,
            withhold_from_score=settings.INJECTION_REVIEW_THRESHOLD,
        )
    )
    verb = "Redacted" if apply else "Would redact"
    typer.echo(f"{'APPLIED' if apply else 'DRY RUN'}: {verb} {report.total_changed} row(s).")
    for name in sorted(report.rows_scanned):
        typer.echo(
            f"  {name}: scanned {report.rows_scanned[name]}, changed {report.rows_changed[name]}"
        )
    for entity in sorted(report.entities):
        typer.echo(f"  entity {entity}: {report.entities[entity]}")
    if report.withheld:
        typer.echo(f"  feedback comments withheld as injections: {report.withheld}")


def _grounding_labeller(
    settings: Settings,
    checker: str,
    prompt_version: str | None = None,
    nli_model: str = "cross-encoder/nli-deberta-v3-small",
    nli_threshold: float = 0.5,
) -> "tuple[Labeller, str]":
    """The ``label`` method of the grounding checker named by ``checker`` (llm or nli)."""
    from kb.guardrails.grounding import GroundingChecker
    from kb.llm.factory import build_guard_llm

    if checker == "llm":
        from kb.generation.prompts import resolve_version

        version = resolve_version("guard_grounding", prompt_version)
        client = LLMClient(build_guard_llm(settings))
        grounding = GroundingChecker(
            client, timeout_seconds=settings.GROUNDING_TIMEOUT_SECONDS, prompt_version=version
        )
        return grounding.label, f"llm ({client.model_name}, guard_grounding {version})"
    if checker == "nli":
        from kb.guardrails.grounding_nli import NLIGroundingChecker
        from kb.llm.nli import SentenceTransformersNLI

        nli = NLIGroundingChecker(
            SentenceTransformersNLI(nli_model),
            threshold=nli_threshold,
            timeout_seconds=settings.GROUNDING_TIMEOUT_SECONDS,
        )
        return nli.label, f"nli ({nli_model}, threshold {nli_threshold})"
    raise typer.BadParameter(f"unknown checker {checker!r}")


@guard_app.command(name="grounding-eval")
def guard_grounding_eval(
    data: list[Path] = typer.Option(  # noqa: B008
        [Path("eval/grounding/grounding.jsonl")], "--data", help="Labelled cases (repeatable)"
    ),
    checker: str = typer.Option("llm", "--checker", help="Grounding checker: llm or nli"),
    nli_model: str = typer.Option(
        "cross-encoder/nli-deberta-v3-small", "--nli-model", help="NLI cross-encoder for nli"
    ),
    nli_threshold: float = typer.Option(
        0.5, "--nli-threshold", min=0.0, max=1.0, help="Entailment needed to count as supported"
    ),
    prompt_version: str | None = typer.Option(
        None, "--prompt-version", help="guard_grounding prompt version for --checker llm"
    ),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Only the first N cases"),
    citations: str = typer.Option(
        "none",
        "--citations",
        help="Add a citation marker to each sentence: none, before (the final punctuation) "
        "or after",
    ),
    criteria: Path = typer.Option(  # noqa: B008
        Path("eval/grounding/criteria.json"), "--criteria", help="Acceptance criteria"
    ),
    out: Path = typer.Option(Path("eval/reports"), "--out", help="Report directory"),  # noqa: B008
) -> None:
    """Measure a grounding checker on the labelled set and compare it with the criteria (F10).

    Writes grounding-eval-<timestamp>.md and a per-case .jsonl (labels and timings only) under
    ``--out``. Exits 1 when a criterion is missed.
    """
    import logging
    from datetime import UTC, datetime

    from kb.evaluation.grounding_eval import (
        CaseResult,
        criteria_problems,
        load_cases,
        load_criteria,
        render_markdown,
        run_grounding_eval,
    )

    logging.getLogger("kb").setLevel(logging.WARNING)
    settings = get_settings()
    cases = load_cases(data)[:limit] if limit else load_cases(data)
    labeller, description = _grounding_labeller(
        settings, checker, prompt_version, nli_model, nli_threshold
    )

    def progress(case: CaseResult) -> None:
        status = "unusable" if case.predicted is None else "ok"
        typer.echo(f"{case.id}: {status} {case.seconds:.1f}s", err=True)

    result = asyncio.run(
        run_grounding_eval(
            cases,
            labeller,
            min_supported=settings.GROUNDING_MIN_SUPPORTED,
            on_case=progress,
            citations=citations,
        )
    )
    problems = criteria_problems(
        result, load_criteria(criteria), settings.GROUNDING_TIMEOUT_SECONDS
    )
    report = render_markdown(
        result, checker=description, problems=problems, data=data, citations=citations
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"grounding-eval-{stamp}.md").write_text(report, encoding="utf-8")
    (out / f"grounding-eval-{stamp}.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": c.id,
                    "kind": c.kind,
                    "gold": [str(g) for g in c.gold],
                    "predicted": [str(p) for p in c.predicted] if c.predicted else None,
                    "outcome": str(c.outcome),
                    "seconds": round(c.seconds, 3),
                }
            )
            + "\n"
            for c in result.cases
        ),
        encoding="utf-8",
    )
    typer.echo(report)
    if problems:
        raise typer.Exit(code=1)


@guard_app.command(name="scan-corpus")
def guard_scan_corpus(
    apply: bool = typer.Option(False, "--apply", help="Write the metadata (default: dry run)"),
    hub: str | None = typer.Option(None, "--hub", help="Only documents of the hub with this name"),
    rescan_all: bool = typer.Option(
        False, "--rescan-all", help="Re-score chunks even when scored with the current rules"
    ),
) -> None:
    """Score active chunks for injection text and store the result in their metadata.

    Dry run by default. Writes only the chunk metadata (no new versions, hashes or embeddings).
    Prints counts and the IDs of documents with flagged chunks, never chunk text.
    """
    from kb.db.session import get_session_factory
    from kb.guardrails.scan_corpus import scan_corpus

    settings = get_settings()
    report = asyncio.run(
        scan_corpus(
            get_session_factory(),
            apply=apply,
            hub_name=hub,
            rescan_all=rescan_all,
            drop_threshold=settings.CONTEXT_INJECTION_DROP_THRESHOLD,
            flag_threshold=settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
        )
    )
    typer.echo(f"{'APPLIED' if apply else 'DRY RUN'}: scanned {report.scanned} chunk(s).")
    typer.echo(f"  already current (skipped): {report.skipped}")
    typer.echo(f"  {'updated' if apply else 'would update'}: {report.updated}")
    typer.echo(f"  flagged medium: {report.flagged['medium']}, high: {report.flagged['high']}")
    if report.flagged_documents:
        typer.echo("  documents with flagged chunks:")
        for doc_id in sorted(str(d) for d in report.flagged_documents):
            typer.echo(f"    {doc_id}")


if __name__ == "__main__":
    app()
