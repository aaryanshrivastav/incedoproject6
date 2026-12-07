"""The calibrated budget helper: it tolerates a slow machine and still catches backtracking."""

import re

import pytest

from tests.timing import (
    BUDGET_FACTOR,
    assert_search_within_budget,
    budget_seconds,
    calibration_seconds,
)


def test_the_calibration_is_measured_and_the_budget_scales_with_it() -> None:
    assert calibration_seconds() > 0
    assert budget_seconds() == pytest.approx(BUDGET_FACTOR * calibration_seconds())
    assert budget_seconds(100) == pytest.approx(2 * budget_seconds(50))


def test_a_linear_regex_is_within_the_budget() -> None:
    assert_search_within_budget(re.compile(r"ignore\s+previous"), "ignore " * 1_500, "linear")


def test_catastrophic_backtracking_is_over_the_budget() -> None:
    """Negative control: the helper must still fail on the thing it exists to catch."""
    evil = re.compile(r"(a+)+$")
    with pytest.raises(AssertionError, match="over the budget"):
        assert_search_within_budget(evil, "a" * 23 + "!", "evil", tries=1)


def test_a_slow_machine_does_not_fail_a_regex_that_is_slow_only_in_absolute_terms() -> None:
    """With a generous factor (a machine many times slower) the same linear search passes."""
    assert_search_within_budget(
        re.compile(r"ignore\s+previous"), "ignore " * 1_500, "linear", factor=5_000
    )
