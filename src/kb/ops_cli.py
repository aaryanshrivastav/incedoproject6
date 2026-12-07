"""Operator commands for the caches and for abandoned guest data (Phase 7.3; D-153, D-154)."""

import asyncio
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import typer

from kb.cache.store import RedisStore
from kb.config import Settings, get_settings
from kb.db.repositories import purge_guest_workspaces
from kb.db.session import session_scope

cache_app = typer.Typer(help="Redis caches (embedding and answer).", no_args_is_help=True)
guest_app = typer.Typer(help="Abandoned guest workspaces.", no_args_is_help=True)
models_app = typer.Typer(help="Model files for the configured providers.", no_args_is_help=True)

_AGE = re.compile(r"^(\d+)([dh])$")


def parse_age(raw: str) -> timedelta:
    """``7d`` or ``36h`` as a timedelta; anything else is a usage error."""
    match = _AGE.match(raw.strip().lower())
    if match is None or int(match.group(1)) < 1:
        raise typer.BadParameter("use a positive number of days or hours, for example 7d or 36h")
    amount = int(match.group(1))
    return timedelta(days=amount) if match.group(2) == "d" else timedelta(hours=amount)


async def flush_caches(redis_client: Any, settings: Settings, org: UUID | None) -> tuple[int, int]:
    """Delete cached answers (one org's, or all) and, without ``org``, cached embeddings.

    Returns ``(answers, embeddings)`` deleted. Raises whatever Redis raises, so an operator
    sees a failure instead of a silent no-op.
    """
    answers = await RedisStore(
        redis_client,
        prefix="ans:",
        ttl_seconds=settings.ANSWER_CACHE_TTL_SECONDS,
        max_keys=settings.ANSWER_CACHE_MAX_KEYS,
    ).flush(f"{org}:*" if org is not None else "*")
    embeddings = 0
    if org is None:
        embeddings = await RedisStore(
            redis_client,
            prefix="emb:",
            ttl_seconds=settings.EMBED_CACHE_TTL_SECONDS,
            max_keys=settings.EMBED_CACHE_MAX_KEYS,
        ).flush("*")
    return answers, embeddings


@cache_app.command(name="flush")
def cache_flush(
    org: UUID | None = typer.Option(
        None,
        "--org",
        help="Only this org's cached answers (the embedding cache is org-independent and is "
        "left alone)",
    ),
) -> None:
    """Delete cached answers and query embeddings. Correctness never needs this: the corpus
    epoch already makes stale answers unreachable. Use it after a bad deploy or to free memory."""
    import redis.asyncio as aioredis

    settings = get_settings()

    async def _run() -> tuple[int, int]:
        client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
        try:
            return await flush_caches(client, settings, org)
        finally:
            await client.aclose()

    answers, embeddings = asyncio.run(_run())
    scope = f"org {org}" if org is not None else "all orgs"
    typer.echo(f"Deleted {answers} cached answer(s) for {scope} and {embeddings} embedding(s).")


@guest_app.command(name="prune")
def guest_prune(
    older_than: str = typer.Option(
        "7d", "--older-than", help="Only workspaces older than this, e.g. 7d or 36h"
    ),
    apply: bool = typer.Option(
        False, "--apply", help="Delete. Without it the command only reports counts"
    ),
) -> None:
    """Delete abandoned guest workspaces (personal orgs recorded as guests) and their data.

    Dry run by default: prints counts only, never ids or content. The default org and the shared
    org are never touched. Deleting bumps each org's corpus epoch, so cached answers die with it.
    """
    from kb.cli import _protected_org_ids

    settings = get_settings()
    cutoff = datetime.now(UTC) - parse_age(older_than)
    protected = _protected_org_ids(settings)

    async def _run(*, dry: bool) -> tuple[int, int, int]:
        async with session_scope() as session:
            return await purge_guest_workspaces(
                session, cutoff, protected_orgs=protected, dry_run=dry
            )

    orgs, hubs, docs = asyncio.run(_run(dry=not apply))
    summary = f"{orgs} guest org(s), {hubs} hub(s) and {docs} document(s) older than {older_than}"
    if apply:
        typer.echo(f"Deleted {summary}.")
    else:
        typer.echo(f"Dry run: would delete {summary}. Re-run with --apply to delete.")


@models_app.command("download")
def models_download(
    dry_run: bool = typer.Option(False, "--dry-run", help="List the models without downloading"),
) -> None:
    """Download the Hugging Face models the settings will load into HF_HOME.

    Covers the embedder, a cross-encoder reranker and the NLI grounding model, when configured.
    Fake and BM25 providers need nothing. Ollama models are pulled with `ollama pull`, not here.
    """
    from kb.llm.prefetch import planned_models, prefetch

    settings = get_settings()
    specs = planned_models(settings)
    if not specs:
        typer.echo("No Hugging Face models are configured; nothing to download.")
        return
    if dry_run:
        for spec in specs:
            typer.echo(f"would download {spec.role}: {spec.name}")
        return
    for spec, path in prefetch(settings):
        typer.echo(f"downloaded {spec.role}: {spec.name} -> {path}")
