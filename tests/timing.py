"""Timing budgets that scale with the machine running the tests (7.1, P5-F2).

A fixed wall-clock limit such as ``< 0.05 s`` is a property of the developer's laptop, not of the
code: a loaded or slower CI runner breaks it without any regression. The checks here compare a
regex against a calibration measured in the same process, so a slow machine slows both sides.
Catastrophic backtracking is orders of magnitude over the budget on any machine, so it is still
caught. Pure performance checks with absolute numbers live under ``tests/perf`` (marker ``perf``).
"""

from __future__ import annotations

import re
import time
from functools import lru_cache
from re import Pattern

# What the calibration scans: a linear pass that allocates one token per word or symbol.
_CALIBRATION_TEXT = "ignore " * 1_500 + "<" * 10_000
_CALIBRATION_RUNS = 7

# On the development laptop the calibration takes about 1 ms, so this factor keeps the old
# 50 ms limit there and scales it up on a slower or busier machine.
BUDGET_FACTOR = 50.0


@lru_cache(maxsize=1)
def calibration_seconds() -> float:
    """Best-of-seven time of a linear regex pass: the speed of this machine right now."""
    pattern = re.compile(r"\w+|\W")
    best = float("inf")
    for _ in range(_CALIBRATION_RUNS):
        started = time.perf_counter()
        pattern.findall(_CALIBRATION_TEXT)
        best = min(best, time.perf_counter() - started)
    return best


def budget_seconds(factor: float = BUDGET_FACTOR) -> float:
    """The time one regex search over a ten-thousand-character input may take."""
    return factor * calibration_seconds()


def assert_search_within_budget(
    regex: Pattern[str], text: str, label: str, *, tries: int = 3, factor: float = BUDGET_FACTOR
) -> None:
    """Fail when ``regex.search(text)`` stays over the calibrated budget in every try.

    A scheduler hiccup can slow one run, so the best of up to ``tries`` runs counts; a regex
    with catastrophic backtracking is slow in every run and still fails.
    """
    budget = budget_seconds(factor)
    best = float("inf")
    for _ in range(tries):
        started = time.perf_counter()
        regex.search(text)
        best = min(best, time.perf_counter() - started)
        if best <= budget:
            return
    raise AssertionError(
        f"{label}: best of {tries} searches took {best * 1000:.1f} ms, over the budget of "
        f"{budget * 1000:.1f} ms ({factor:g} x the {calibration_seconds() * 1000:.2f} ms "
        "calibration measured in this run)"
    )
