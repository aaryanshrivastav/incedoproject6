"""Ingestion, chunking, and latency summary metrics."""

import math
from collections.abc import Sequence

from pydantic import BaseModel


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile (0 <= q <= 100) for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


class ChunkTokenStats(BaseModel):
    """Distribution of chunk token counts across ingested documents."""

    chunk_count: int
    min_tokens: int
    p50_tokens: float
    p95_tokens: float
    max_tokens: int
    mean_tokens: float


def compute_chunk_token_stats(token_counts: Sequence[int]) -> ChunkTokenStats:
    """Summarize chunk token counts."""
    if not token_counts:
        return ChunkTokenStats(
            chunk_count=0,
            min_tokens=0,
            p50_tokens=0.0,
            p95_tokens=0.0,
            max_tokens=0,
            mean_tokens=0.0,
        )
    floats = [float(t) for t in token_counts]
    return ChunkTokenStats(
        chunk_count=len(token_counts),
        min_tokens=min(token_counts),
        p50_tokens=percentile(floats, 50.0),
        p95_tokens=percentile(floats, 95.0),
        max_tokens=max(token_counts),
        mean_tokens=sum(floats) / len(floats),
    )


class LatencyStats(BaseModel):
    """Stage latency summary (milliseconds)."""

    count: int
    p50_ms: float
    p95_ms: float
    mean_ms: float


def compute_latency_stats(durations_ms: Sequence[float]) -> LatencyStats:
    """Summarize latency percentiles in milliseconds."""
    if not durations_ms:
        return LatencyStats(count=0, p50_ms=0.0, p95_ms=0.0, mean_ms=0.0)
    return LatencyStats(
        count=len(durations_ms),
        p50_ms=percentile(durations_ms, 50.0),
        p95_ms=percentile(durations_ms, 95.0),
        mean_ms=sum(durations_ms) / len(durations_ms),
    )
