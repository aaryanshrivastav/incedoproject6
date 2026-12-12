"""Load test for the API (Phase 7.3, D-155).

Drives answered JSON queries, SSE queries, document listing and a mix against a running server,
ramping concurrency (1, 2, 4, 8, ...), and reports throughput, p50/p95/p99 latency, time to first
token, error / 429 / 503 rates, per-stage latency (from ``/metrics`` deltas), queue rejections and
the maximum sustainable concurrency: the highest level whose p95 stays under the budget in
``eval/loadtest_budgets.json`` while errors stay under the ceiling.

By default it starts its own server (``kb serve``) on a free port against the local test database
(``localhost:5433``), seeds the sample corpus into a dedicated org, and stops the server when done.
``--providers fake`` measures the stack's own overhead; ``--providers real`` uses the models in
``.env`` (Ollama, sentence-transformers) and is the number that matters.

Safety: it REFUSES to use a database that is not on this machine (Supabase or any managed host)
unless ``--allow-managed-db`` is given, and it never seeds a managed database. ``.env`` is not
read for the database URL: the process environment, ``--database-url`` or the local default is.

Examples:
    uv run python scripts/loadtest.py --providers fake
    uv run python scripts/loadtest.py --providers real --levels 1 2 4 --requests-per-level 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import random
import re
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = ROOT / "eval" / "loadtest_budgets.json"
SAMPLE = ROOT / "data" / "raw" / "sample"
LOCAL_DB = "postgresql+psycopg://kb:kb@localhost:5433/kb"
LOCAL_REDIS = "redis://localhost:6379/0"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "kb-postgres", "host.docker.internal"}
ORG_ID = uuid5(NAMESPACE_URL, "kb:loadtest")
HUB_NAME = "loadtest"
JWT_SECRET = "loadtest-secret-key-minimum-32-characters"
METRICS_TOKEN = "loadtest-metrics-token"
SCENARIOS = ("json_query", "sse_query", "list_documents", "mixed")
MIX = (("list_documents", 0.5), ("json_query", 0.3), ("sse_query", 0.2))
STAGES = (
    "guard_input", "rewrite", "embed_query", "retrieve", "rerank", "context_guard",
    "assemble", "generate", "citations", "guard_output", "persist",
)  # fmt: skip


class UnsafeTargetError(Exception):
    """The database or server is not on this machine and ``--allow-managed-db`` was not given."""


# --------------------------------------------------------------------------- safety


def database_host(url: str) -> str:
    """The host of a database URL (empty when it has none)."""
    return (urlparse(url.replace("+psycopg", "").replace("+asyncpg", "")).hostname or "").lower()


def check_target(database_url: str, base_url: str | None, allow_managed: bool) -> None:
    """Refuse a database (or server) that is not this machine, unless explicitly allowed.

    Raises:
        UnsafeTargetError: with the reason; the load test writes conversations and messages and,
            with seeding, documents, so it must never touch Supabase by accident.
    """
    if allow_managed:
        return
    host = database_host(database_url)
    if host not in LOCAL_HOSTS:
        raise UnsafeTargetError(
            f"DATABASE_URL points at '{host or '?'}', which is not this machine. The load test "
            "writes conversations and messages; use the local test database "
            "(localhost:5433) or pass --allow-managed-db if you really mean it."
        )
    if base_url is not None:
        server = (urlparse(base_url).hostname or "").lower()
        if server not in LOCAL_HOSTS:
            raise UnsafeTargetError(
                f"--base-url host '{server}' is not this machine; pass --allow-managed-db to "
                "load-test a remote server."
            )


def resolve_database_url(cli_value: str | None, environ: dict[str, str]) -> str:
    """``--database-url``, else the process environment's DATABASE_URL, else the local test DB."""
    return cli_value or environ.get("DATABASE_URL") or LOCAL_DB


# --------------------------------------------------------------------------- statistics


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass
class Result:
    """One request's outcome."""

    scenario: str
    status: int
    seconds: float
    ttft: float | None = None
    error: str | None = None


@dataclass
class LevelStats:
    """Summary of one scenario at one concurrency level."""

    scenario: str
    concurrency: int
    requests: int
    wall_seconds: float
    throughput_rps: float
    p50: float | None
    p95: float | None
    p99: float | None
    ttft_p50: float | None
    ttft_p95: float | None
    ok: int
    error_rate: float
    rate_429: float
    rate_503: float
    stage_seconds_mean: dict[str, float] = field(default_factory=dict)
    queue_rejections: float = 0.0
    sustainable: bool = False
    why_not: str = ""


def summarise(scenario: str, concurrency: int, results: list[Result], wall: float) -> LevelStats:
    """Reduce raw results to the numbers the report shows.

    Errors are 5xx (503 included: load shedding is a failure to serve), transport failures and SSE
    ``error`` events. A 429 is policy, not failure, but it is reported on its own.
    """
    n = len(results)
    ok = [r for r in results if r.status == 200 and r.error is None]
    errors = [r for r in results if r.status >= 500 or r.status == 0 or r.error is not None]
    latencies = [r.seconds for r in ok]
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    return LevelStats(
        scenario=scenario,
        concurrency=concurrency,
        requests=n,
        wall_seconds=round(wall, 3),
        throughput_rps=round(len(ok) / wall, 4) if wall > 0 else 0.0,
        p50=percentile(latencies, 50),
        p95=percentile(latencies, 95),
        p99=percentile(latencies, 99),
        ttft_p50=percentile(ttfts, 50),
        ttft_p95=percentile(ttfts, 95),
        ok=len(ok),
        error_rate=round(len(errors) / n, 4) if n else 0.0,
        rate_429=round(sum(r.status == 429 for r in results) / n, 4) if n else 0.0,
        rate_503=round(sum(r.status == 503 for r in results) / n, 4) if n else 0.0,
    )


def judge(stats: LevelStats, budget: dict[str, float], max_error_rate: float) -> None:
    """Set ``sustainable`` (and why not): p95 under budget, errors under the ceiling."""
    reasons: list[str] = []
    if stats.ok == 0:
        reasons.append("no successful request")
    if stats.p95 is not None and stats.p95 > budget["p95_seconds"]:
        reasons.append(f"p95 {stats.p95:.2f}s > budget {budget['p95_seconds']}s")
    ttft_budget = budget.get("ttft_p95_seconds")
    if ttft_budget is not None and stats.ttft_p95 is not None and stats.ttft_p95 > ttft_budget:
        reasons.append(f"ttft p95 {stats.ttft_p95:.2f}s > budget {ttft_budget}s")
    if stats.error_rate >= max_error_rate:
        reasons.append(f"error rate {stats.error_rate:.1%} >= {max_error_rate:.0%}")
    stats.sustainable = not reasons
    stats.why_not = "; ".join(reasons)


def max_sustainable(levels: list[LevelStats]) -> int:
    """The highest concurrency that is sustainable with every lower level sustainable too."""
    best = 0
    for stats in sorted(levels, key=lambda s: s.concurrency):
        if not stats.sustainable:
            break
        best = stats.concurrency
    return best


# --------------------------------------------------------------------------- metrics

_SAMPLE_LINE = re.compile(r"^(?P<name>[A-Za-z_:]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$")


def parse_metrics(text: str) -> dict[tuple[str, str], float]:
    """``{(metric name, labels): value}`` for the series the report uses."""
    out: dict[tuple[str, str], float] = {}
    for line in text.splitlines():
        match = _SAMPLE_LINE.match(line.strip())
        if match is None:
            continue
        name = match["name"]
        if name.startswith(("kb_stage_duration_seconds_", "kb_queue_rejected_total")):
            try:
                out[(name, match["labels"] or "")] = float(match["value"])
            except ValueError:
                continue
    return out


def stage_means(
    before: dict[tuple[str, str], float], after: dict[tuple[str, str], float]
) -> tuple[dict[str, float], float]:
    """Mean seconds per stage over the window, and the queue rejections in it."""
    means: dict[str, float] = {}
    for stage in STAGES:
        key = f'stage="{stage}"'
        d_sum = after.get(("kb_stage_duration_seconds_sum", key), 0.0) - before.get(
            ("kb_stage_duration_seconds_sum", key), 0.0
        )
        d_cnt = after.get(("kb_stage_duration_seconds_count", key), 0.0) - before.get(
            ("kb_stage_duration_seconds_count", key), 0.0
        )
        if d_cnt > 0:
            means[stage] = round(d_sum / d_cnt, 4)
    rejected = sum(
        v - before.get(k, 0.0) for k, v in after.items() if k[0] == "kb_queue_rejected_total"
    )
    return means, rejected


# --------------------------------------------------------------------------- hardware


def total_ram_gib() -> float | None:
    """Physical RAM in GiB without psutil (Windows API or /proc/meminfo)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                    ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong),
                    ("ext", ctypes.c_ulonglong),
                ]  # fmt: skip

            status = MemStatus()
            status.length = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
            return round(status.total / 2**30, 1)
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            return round(int(meminfo.read_text().split()[1]) / 2**20, 1)
    except (OSError, ValueError, AttributeError, IndexError):
        pass
    return None


def cpu_name() -> str:
    """The CPU model string (Windows registry, /proc/cpuinfo, or platform.processor)."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, ImportError):
        pass
    return platform.processor() or platform.machine()


def hardware(providers: str, models: dict[str, str]) -> dict[str, Any]:
    """The machine and the models the run used (stamped into every report)."""
    return {
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "ram_gib": total_ram_gib(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "providers": providers,
        "gpu": "none (CPU only)",
        **models,
    }


# --------------------------------------------------------------------------- requests


async def one_request(
    client: httpx.AsyncClient, scenario: str, hub_id: UUID, headers: dict[str, str], question: str
) -> Result:
    """Run one request of ``scenario`` and time it; never raises."""
    started = time.perf_counter()
    try:
        if scenario == "list_documents":
            resp = await client.get(f"/v1/hubs/{hub_id}/documents", headers=headers)
            return Result(scenario, resp.status_code, time.perf_counter() - started)
        if scenario == "json_query":
            resp = await client.post(
                f"/v1/hubs/{hub_id}/query", json={"question": question}, headers=headers
            )
            return Result(scenario, resp.status_code, time.perf_counter() - started)
        ttft: float | None = None
        error: str | None = None
        async with client.stream(
            "POST",
            f"/v1/hubs/{hub_id}/query",
            json={"question": question, "stream": True},
            headers=headers,
        ) as resp:
            status = resp.status_code
            if status != 200:
                await resp.aread()
            else:
                async for line in resp.aiter_lines():
                    if line.startswith("event: token") and ttft is None:
                        ttft = time.perf_counter() - started
                    elif line.startswith("event: error"):
                        error = "sse_error"
        return Result(scenario, status, time.perf_counter() - started, ttft, error)
    except httpx.HTTPError as exc:
        return Result(scenario, 0, time.perf_counter() - started, None, type(exc).__name__)


async def run_level(
    base_url: str,
    scenario: str,
    concurrency: int,
    requests_total: int,
    hub_id: UUID,
    questions: list[str],
    make_token: Any,
    timeout: float,
    rng: random.Random,
) -> tuple[list[Result], float]:
    """``concurrency`` workers share ``requests_total`` requests; returns results and wall time."""
    plan = [
        scenario
        if scenario != "mixed"
        else rng.choices([m[0] for m in MIX], [m[1] for m in MIX])[0]
        for _ in range(requests_total)
    ]
    picks = [rng.choice(questions) for _ in range(requests_total)]
    results: list[Result] = []
    next_slot = 0

    async def worker(idx: int) -> None:
        nonlocal next_slot
        headers = {"Authorization": f"Bearer {make_token(f'load-{concurrency}-{idx}')}"}
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:
            while next_slot < requests_total:
                slot = next_slot  # no await between read and increment: safe on one loop
                next_slot += 1
                results.append(await one_request(client, plan[slot], hub_id, headers, picks[slot]))

    started = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(concurrency)))
    return results, time.perf_counter() - started


async def scrape(base_url: str, token: str) -> dict[tuple[str, str], float]:
    """The metrics series the report needs; empty when the endpoint is off."""
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10) as client:
            resp = await client.get("/metrics", headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError:
        return {}
    return parse_metrics(resp.text) if resp.status_code == 200 else {}


# --------------------------------------------------------------------------- server and corpus


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_env(providers: str, database_url: str, redis_url: str) -> dict[str, str]:
    """Environment for the server: local DB/Redis, no throttles, the chosen providers.

    Rate limits, quotas, the answer cache, tracing and online evaluation are lifted or off so the
    run measures capacity, not policy. The concurrency gates (``MAX_INFLIGHT_ANSWERS``,
    ``LLM_MAX_CONCURRENCY``) keep their defaults: they are part of what is measured. In real mode
    the models come from ``.env`` (the process environment wins over it for what is set here).
    """
    env = {
        **os.environ,
        "APP_ENV": "test",
        "DATABASE_URL": database_url,
        "REDIS_URL": redis_url,
        "JWT_SECRET": JWT_SECRET,
        "METRICS_ENABLED": "true",
        "METRICS_TOKEN": METRICS_TOKEN,
        "RATE_LIMIT_DEFAULT": "100000", "RATE_LIMIT_QUERY": "100000", "RATE_LIMIT_IP": "100000",
        "RATE_LIMIT_UPLOAD": "100000", "MAX_CONCURRENT_STREAMS_PER_USER": "50",
        "MAX_INFLIGHT_ANSWERS_PER_USER": "50",
        "QUOTA_MAX_QUERIES_PER_USER_PER_DAY": "0", "QUOTA_MAX_MESSAGES_PER_ORG": "0",
        "QUOTA_MAX_CONVERSATIONS_PER_ORG": "0", "QUOTA_MAX_DOCUMENTS_PER_ORG": "0",
        "ANSWER_CACHE_ENABLED": "false",
        "ONLINE_EVAL_SAMPLE_RATE": "0",
    }  # fmt: skip
    # Both modes switch the relevance refusal gates off: a gate-refused request never reaches the
    # model, so leaving it on would time refusals instead of answers (D-154).
    env.update(REFUSAL_MIN_SCORE="", REFUSAL_MIN_VECTOR_SIMILARITY="")
    if providers == "fake":
        env.update(
            EMBEDDING_PROVIDER="fake", LLM_PROVIDER="fake", RERANKER_PROVIDER="fake",
            GROUNDING_CHECK="off", FAKE_LLM_MODE="cite_first",
            REFUSAL_MIN_SCORE="", REFUSAL_MIN_VECTOR_SIMILARITY="",
            LLM_MODEL="fake-model", EMBEDDING_MODEL="fake-embedder", RERANKER_MODEL="",
        )  # fmt: skip
    return env


async def seed_corpus(env: dict[str, str]) -> tuple[UUID, int]:
    """Ingest the sample documents into the load-test org (local database only)."""
    os.environ.update(env)
    sys.path.insert(0, str(ROOT / "src"))
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from kb.config import get_settings
    from kb.db.repositories import HubRepository
    from kb.domain.models import DocumentScope
    from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
    from kb.llm.factory import build_embedder

    get_settings.cache_clear()
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with sf() as session:
            hub = await HubRepository(session).get_or_create(ORG_ID, HUB_NAME)
            hub_id = hub.id
            await session.execute(
                text("DELETE FROM conversations WHERE hub_id = :h"), {"h": str(hub_id)}
            )
            await session.commit()
        pipeline = IngestionPipeline(embedder=build_embedder(settings), session_factory=sf)
        manifest = json.loads((SAMPLE / "manifest.json").read_text("utf-8"))
        ingested = 0
        for source, entry in manifest.items():
            # Answerable entries only; scanned files would add minutes of OCR to the seed.
            path = SAMPLE / source
            if (
                not isinstance(entry, dict)
                or not entry.get("source")
                or source.startswith("scanned_")
                or not path.exists()
            ):
                continue
            result = await pipeline.ingest_file(
                path,
                IngestRequest(
                    org_id=ORG_ID, hub_name=HUB_NAME, scope=DocumentScope.HUB, acl_tags=[]
                ),
            )
            ingested += int(result.status.value != "failed")
        return hub_id, ingested
    finally:
        await engine.dispose()


async def wait_ready(base_url: str, timeout: float) -> float:
    """Poll /health/ready; return the seconds it took. Raises TimeoutError."""
    started = time.perf_counter()
    async with httpx.AsyncClient(base_url=base_url, timeout=5) as client:
        while time.perf_counter() - started < timeout:
            try:
                if (await client.get("/health/ready")).status_code == 200:
                    return time.perf_counter() - started
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"the server was not ready after {timeout:.0f}s")


async def ollama_version() -> str | None:
    """The local Ollama version for the report, when the daemon answers."""
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            return str((await client.get("http://localhost:11434/api/version")).json()["version"])
    except (httpx.HTTPError, ValueError, KeyError):
        return None


# --------------------------------------------------------------------------- report


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def markdown(report: dict[str, Any]) -> str:
    """The human-readable report."""
    hw = report["hardware"]
    lines = [
        f"# Load test: {report['providers']} providers",
        "",
        f"Run at {report['started_at']} UTC. Hardware: {hw['cpu']}, {hw['logical_cores']} logical "
        f"cores, {hw['ram_gib']} GiB RAM, {hw['gpu']}; {hw['os']}.",
        f"Models: llm {hw.get('llm', '?')}, embedder {hw.get('embedder', '?')}, "
        f"reranker {hw.get('reranker', '?')}, ollama {hw.get('ollama', 'n/a')}. "
        f"Server ready after {report['warmup_seconds']:.1f}s; "
        f"{report['corpus_documents']} documents ingested. Gates: "
        + ", ".join(f"{k}={v}" for k, v in report["gates"].items())
        + ".",
        "",
    ]
    for scenario, entry in report["scenarios"].items():
        budget = entry["budget"]
        ttft = (
            f", ttft p95 <= {budget['ttft_p95_seconds']}s" if "ttft_p95_seconds" in budget else ""
        )
        lines += [
            f"## {scenario}",
            "",
            f"Budget: p95 <= {budget['p95_seconds']}s{ttft}, errors < "
            f"{report['max_error_rate']:.0%}. "
            f"**Maximum sustainable concurrency: {entry['max_sustainable_concurrency']}**",
            "",
            "| conc | reqs | ok | rps | p50 s | p95 s | p99 s | ttft p95 s | err | 429 | 503 |"
            " queue rej | within budget |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
        ]
        for s in entry["levels"]:
            lines.append(
                f"| {s['concurrency']} | {s['requests']} | {s['ok']} | {s['throughput_rps']:.3f} |"
                f" {_f(s['p50'])} | {_f(s['p95'])} | {_f(s['p99'])} | {_f(s['ttft_p95'])} |"
                f" {s['error_rate']:.1%} | {s['rate_429']:.1%} | {s['rate_503']:.1%} |"
                f" {s['queue_rejections']:.0f} | {'yes' if s['sustainable'] else 'no'} |"
            )
        stages = entry["levels"][-1]["stage_seconds_mean"] if entry["levels"] else {}
        if stages:
            lines += [
                "",
                "Mean stage time at the highest level (s): "
                + ", ".join(f"{k} {v:.3f}" for k, v in stages.items()),
            ]
        notes = [f"c={s['concurrency']}: {s['why_not']}" for s in entry["levels"] if s["why_not"]]
        if notes:
            lines += ["", "Over budget: " + "; ".join(notes)]
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--providers", choices=("fake", "real"), default="fake")
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument(
        "--requests-per-level",
        type=int,
        default=0,
        help="requests per scenario and level (default: max(16, 8*c) fake, max(4, 4*c) real)",
    )
    p.add_argument("--base-url", help="test a server you started (default: start one)")
    p.add_argument("--database-url", help="default: DATABASE_URL from the environment, else local")
    p.add_argument("--redis-url", default=LOCAL_REDIS)
    p.add_argument("--allow-managed-db", action="store_true")
    p.add_argument("--no-seed", action="store_true", help="the corpus is already loaded")
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--warmup-timeout", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=7, help="random seed for question and mix choice")
    p.add_argument("--out", type=Path, default=ROOT / "eval" / "reports" / "loadtest")
    return p.parse_args(argv)


async def main_async(args: argparse.Namespace) -> int:
    database_url = resolve_database_url(args.database_url, dict(os.environ))
    try:
        check_target(database_url, args.base_url, args.allow_managed_db)
    except UnsafeTargetError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    managed = database_host(database_url) not in LOCAL_HOSTS
    if managed and not args.no_seed:
        print("REFUSED: a managed database is never seeded; add --no-seed", file=sys.stderr)
        return 2

    budgets = json.loads(BUDGETS.read_text("utf-8"))
    max_error = float(budgets["max_error_rate"])
    manifest = json.loads((SAMPLE / "manifest.json").read_text("utf-8"))
    questions = [
        e["question"]
        for e in manifest.values()
        if isinstance(e, dict)
        and e.get("question")
        and e.get("source")
        and not str(e["source"]).startswith("scanned_")
    ]
    rng = random.Random(args.seed)
    env = server_env(args.providers, database_url, args.redis_url)
    server: subprocess.Popen[bytes] | None = None
    base_url: str | None = args.base_url
    corpus_docs = 0
    try:
        hub_id: UUID
        if args.no_seed:
            sys.path.insert(0, str(ROOT / "src"))
            hub_id = await existing_hub(env)
        else:
            print("Seeding the sample corpus ...", flush=True)
            hub_id, corpus_docs = await seed_corpus(env)

        from kb.api.auth import issue_hs256_token
        from kb.config import get_settings

        get_settings.cache_clear()
        settings = get_settings()

        def make_token(user: str) -> str:
            return issue_hs256_token(
                settings=settings,
                user_id=user,
                org_id=ORG_ID,
                hubs=[hub_id],
                roles=["reader"],
                ttl_seconds=6 * 3600,
            )

        if base_url is None:
            args.out.mkdir(parents=True, exist_ok=True)
            log_file = (args.out / "server.log").open("wb")
            port = free_port()
            base_url = f"http://127.0.0.1:{port}"
            print(f"Starting the server on {base_url} ({args.providers} providers) ...", flush=True)
            server = subprocess.Popen(
                [
                    sys.executable, "-c", "from kb.cli import app; app()",
                    "serve", "--port", str(port),
                ],
                env=env,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )  # fmt: skip
        warm = await wait_ready(base_url, args.warmup_timeout)
        print(f"Ready after {warm:.1f}s.", flush=True)

        models = {
            "llm": settings.LLM_MODEL,
            "embedder": settings.EMBEDDING_MODEL,
            "reranker": f"{settings.RERANKER_PROVIDER}",
        }
        if args.providers == "real" and (version := await ollama_version()):
            models["ollama"] = version
        report: dict[str, Any] = {
            "providers": args.providers,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "hardware": hardware(args.providers, models),
            "warmup_seconds": round(warm, 2),
            "corpus_documents": corpus_docs,
            "max_error_rate": max_error,
            "gates": {
                "MAX_INFLIGHT_ANSWERS": settings.MAX_INFLIGHT_ANSWERS,
                "LLM_MAX_CONCURRENCY": settings.LLM_MAX_CONCURRENCY,
            },
            "levels": args.levels,
            "scenarios": {},
        }
        for scenario in args.scenarios:
            budget = budgets[args.providers][scenario]
            stats_list: list[LevelStats] = []
            for level in args.levels:
                total = args.requests_per_level or (
                    max(16, 8 * level) if args.providers == "fake" else max(4, 4 * level)
                )
                before = await scrape(base_url, METRICS_TOKEN)
                results, wall = await run_level(
                    base_url, scenario, level, total, hub_id, questions,
                    make_token, args.request_timeout, rng,
                )  # fmt: skip
                after = await scrape(base_url, METRICS_TOKEN)
                stats = summarise(scenario, level, results, wall)
                stats.stage_seconds_mean, stats.queue_rejections = stage_means(before, after)
                judge(stats, budget, max_error)
                stats_list.append(stats)
                verdict = "OK" if stats.sustainable else f"over: {stats.why_not}"
                print(
                    f"{scenario:15s} c={level:<3d} n={stats.requests:<4d} ok={stats.ok:<4d} "
                    f"p95={_f(stats.p95)} err={stats.error_rate:.1%} "
                    f"503={stats.rate_503:.1%} {verdict}",
                    flush=True,
                )
            report["scenarios"][scenario] = {
                "budget": budget,
                "max_sustainable_concurrency": max_sustainable(stats_list),
                "levels": [asdict(s) for s in stats_list],
            }
        args.out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = args.out / f"loadtest-{args.providers}-{stamp}"
        base.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        md = markdown(report)
        base.with_suffix(".md").write_text(md, encoding="utf-8")
        print("\n" + md)
        print(f"Reports: {base}.json / .md")
        return 0
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                server.kill()


async def existing_hub(env: dict[str, str]) -> UUID:
    """The id of the already-seeded load-test hub (``--no-seed``)."""
    os.environ.update(env)
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from kb.config import get_settings
    from kb.db.repositories import HubRepository

    get_settings.cache_clear()
    engine = create_async_engine(get_settings().DATABASE_URL)
    try:
        async with async_sessionmaker(engine)() as session:
            hub = await HubRepository(session).get_by_name(ORG_ID, HUB_NAME)
            if hub is None:
                raise SystemExit("no load-test hub found; run once without --no-seed")
            return hub.id
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # type: ignore[attr-defined]
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
