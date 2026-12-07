"""Absolute wall-clock limits for the guard rules (marker ``perf``, not part of the blocking run).

These are the original fixed ``< 50 ms`` checks. They describe the developer's machine, so they
run only on request (``pytest -m perf``, ``make perf``) and in the non-blocking CI ``perf`` job.
The blocking run uses calibration-relative budgets in ``tests/unit/test_guard_rules.py``.
"""

import re
import time

import pytest

from kb.guardrails.injection import default_ruleset

pytestmark = pytest.mark.perf

LIMIT_SECONDS = 0.05
STRESS = ["a" * 10_000, "ignore " * 1_500, "<" * 10_000, "the system " * 900, "a b" * 3_300]
COMPACT_STRESS = [
    "a" * 10_000,
    "ignore" * 1_500,
    "<" * 10_000,
    "thesystem" * 1_100,
    "ab" * 5_000,
]


def test_every_rule_runs_under_fifty_ms_on_adversarial_inputs() -> None:
    for rule in default_ruleset().rules:
        regex = re.compile(rule.pattern, re.IGNORECASE)
        for text in STRESS:
            started = time.perf_counter()
            regex.search(text)
            assert time.perf_counter() - started < LIMIT_SECONDS, rule.id


def test_every_compact_rule_runs_under_fifty_ms_on_adversarial_inputs() -> None:
    for rule, regex in default_ruleset().compact_compiled():
        for text in COMPACT_STRESS:
            started = time.perf_counter()
            regex.search(text)
            assert time.perf_counter() - started < LIMIT_SECONDS, rule.id
