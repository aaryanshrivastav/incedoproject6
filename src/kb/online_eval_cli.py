"""``kb online-eval``: report on sampled live-answer quality (D-136). IDs and scores only."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import typer
from sqlalchemy import select

from kb.db.models import OnlineEvalScoreModel
from kb.db.session import session_scope

online_eval_app = typer.Typer(help="Online quality sampling.", no_args_is_help=True)

_SINCE = re.compile(r"^(\d+)([hdm])$")
_LOWEST = 10


def parse_since(value: str, now: datetime | None = None) -> datetime:
    """Turn ``24h``, ``7d`` or ``30m`` into a UTC cut-off. Raises ValueError on anything else."""
    m = _SINCE.match(value.strip().lower())
    if m is None:
        raise ValueError(f"Cannot read --since {value!r}; use e.g. 30m, 24h or 7d.")
    n, unit = int(m.group(1)), m.group(2)
    delta = {"m": timedelta(minutes=n), "h": timedelta(hours=n), "d": timedelta(days=n)}[unit]
    return (now or datetime.now(UTC)) - delta


def summarize(
    rows: list[tuple[str, str, str | None, float | None, str]], *, by_prompt: bool
) -> list[dict[str, object]]:
    """Group (request_id, prompt_name, prompt_version, score, status) rows into statistics.

    With ``by_prompt`` the group key is ``name@version``, so two prompts that share a version
    string are reported separately (P6-F6).
    """
    groups: dict[str, list[tuple[str, float | None, str]]] = defaultdict(list)
    for request_id, name, version, score, status in rows:
        key = f"{name}@{version or 'unknown'}" if by_prompt else "all"
        groups[key].append((request_id, score, status))
    out: list[dict[str, object]] = []
    for key in sorted(groups):
        items = groups[key]
        scored = [(rid, s) for rid, s, st in items if st == "ok" and s is not None]
        failures = sum(1 for _, _, st in items if st == "judge_failure")
        judged = len(scored) + failures
        lowest = sorted(scored, key=lambda t: (t[1], t[0]))[:_LOWEST]
        out.append(
            {
                "group": key,
                "n": len(scored),
                "mean": (sum(s for _, s in scored) / len(scored)) if scored else None,
                "judge_failure_rate": (failures / judged) if judged else None,
                "lowest": [(rid, s) for rid, s in lowest],
            }
        )
    return out


@online_eval_app.command("report")
def report(
    since: str = typer.Option("24h", "--since", help="Window, e.g. 30m, 24h, 7d."),
    by_prompt: bool = typer.Option(False, "--by-prompt", help="One block per name@version."),
) -> None:
    """Show sample count, mean faithfulness, judge failure rate and the lowest request IDs."""
    try:
        cutoff = parse_since(since)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    async def _load() -> list[tuple[str, str, str | None, float | None, str]]:
        async with session_scope() as session:
            stmt = select(
                OnlineEvalScoreModel.request_id,
                OnlineEvalScoreModel.prompt_name,
                OnlineEvalScoreModel.prompt_version,
                OnlineEvalScoreModel.score,
                OnlineEvalScoreModel.status,
            ).where(OnlineEvalScoreModel.created_at >= cutoff)
            res = (await session.execute(stmt)).all()
            return [
                (r[0], r[1], r[2], float(r[3]) if r[3] is not None else None, r[4]) for r in res
            ]

    rows = asyncio.run(_load())
    if not rows:
        typer.echo(f"No online evaluation samples in the last {since}.")
        return
    for g in summarize(rows, by_prompt=by_prompt):
        mean = g["mean"]
        fail = g["judge_failure_rate"]
        typer.echo(f"[{g['group']}] n={g['n']}")
        typer.echo(
            f"  mean faithfulness: {mean:.3f}"
            if isinstance(mean, float)
            else "  mean faithfulness: n/a"
        )
        typer.echo(
            f"  judge failure rate: {fail:.1%}"
            if isinstance(fail, float)
            else "  judge failure rate: n/a"
        )
        lowest = g["lowest"]
        assert isinstance(lowest, list)
        typer.echo("  lowest request IDs (inspect each trace in Langfuse by this ID):")
        for rid, score in lowest:
            typer.echo(f"    {rid}  {score:.3f}")
