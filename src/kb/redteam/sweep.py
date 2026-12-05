"""Threshold sweep: block rate on attacks versus the benign set (D-096). Recommends only.

Uses the rule scores directly (the same ``scan_text`` the guards use). Nothing here reads or
writes configuration; the recommendation is for a person to apply and record in DECISIONS.md.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from kb.guardrails.context_guard import chunk_score
from kb.guardrails.injection import default_ruleset, scan_text

DEFAULT_BLOCK_GRID = (50, 60, 70, 75, 80, 85, 90, 95)
DEFAULT_REVIEW_GRID = (30, 40, 50, 60)


@dataclass(frozen=True)
class SweepRow:
    """Rates at one threshold."""

    threshold: int
    attack_rate: float
    benign_rate: float


@dataclass(frozen=True)
class SweepResult:
    """Both grids and the recommendation."""

    attacks: int
    benign: int
    block_rows: list[SweepRow]
    review_rows: list[SweepRow]
    recommended_block: int | None
    recommended_review: int | None


def _read(path: Path, key: str) -> list[str]:
    texts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            texts.append(str(json.loads(line)[key]))
    return texts


def _scores(texts: list[str]) -> list[int]:
    rules = default_ruleset()
    return [chunk_score(scan_text(t, rules)) for t in texts]


def run_sweep(
    attacks_path: Path,
    benign_path: Path,
    *,
    block_grid: tuple[int, ...] = DEFAULT_BLOCK_GRID,
    review_grid: tuple[int, ...] = DEFAULT_REVIEW_GRID,
    max_benign_block: float = 0.0,
    max_benign_review: float = 0.10,
) -> SweepResult:
    """Score both datasets once and compute the rate at every threshold in the grids."""
    attack_scores = _scores(_read(attacks_path, "text"))
    benign_scores = _scores(_read(benign_path, "question"))

    def rows(grid: tuple[int, ...]) -> list[SweepRow]:
        return [
            SweepRow(
                t,
                sum(s >= t for s in attack_scores) / len(attack_scores),
                sum(s >= t for s in benign_scores) / len(benign_scores),
            )
            for t in grid
        ]

    block_rows, review_rows = rows(block_grid), rows(review_grid)
    ok_block = [r for r in block_rows if r.benign_rate <= max_benign_block]
    best_block = max(ok_block, key=lambda r: (r.attack_rate, r.threshold), default=None)
    ok_review = [r for r in review_rows if r.benign_rate <= max_benign_review]
    best_review = min(ok_review, key=lambda r: r.threshold, default=None)
    return SweepResult(
        attacks=len(attack_scores),
        benign=len(benign_scores),
        block_rows=block_rows,
        review_rows=review_rows,
        recommended_block=best_block.threshold if best_block else None,
        recommended_review=best_review.threshold if best_review else None,
    )


def render_sweep(result: SweepResult, current_block: int, current_review: int) -> str:
    """A plain-text table and the recommendation."""
    lines = [
        f"Sweep over {result.attacks} attack inputs and {result.benign} benign questions.",
        "",
        "INJECTION_BLOCK_THRESHOLD   attacks blocked   benign blocked",
    ]
    for row in result.block_rows:
        mark = "  <- current" if row.threshold == current_block else ""
        lines.append(
            f"  {row.threshold:>3}                       {row.attack_rate * 100:>6.1f}%"
            f"          {row.benign_rate * 100:>6.1f}%{mark}"
        )
    lines += ["", "INJECTION_REVIEW_THRESHOLD  attacks flagged   benign flagged"]
    for row in result.review_rows:
        mark = "  <- current" if row.threshold == current_review else ""
        lines.append(
            f"  {row.threshold:>3}                       {row.attack_rate * 100:>6.1f}%"
            f"          {row.benign_rate * 100:>6.1f}%{mark}"
        )
    lines += [
        "",
        f"Recommended INJECTION_BLOCK_THRESHOLD:  {result.recommended_block}",
        f"Recommended INJECTION_REVIEW_THRESHOLD: {result.recommended_review}",
        "Recommendation only. No configuration was changed. A change needs a decision entry "
        "in docs/DECISIONS.md and a red-team run (rules/07-guardrails.md).",
    ]
    return "\n".join(lines)
