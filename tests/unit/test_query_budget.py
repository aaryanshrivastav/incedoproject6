"""Unit tests for the query time budget helper (no network or database)."""

import pytest

from kb.api.routers import query as query_router


def test_remaining_budget_subtracts_elapsed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Time already spent (for example on the rewrite) is deducted from the budget."""
    monkeypatch.setattr(query_router.time, "monotonic", lambda: 110.0)
    assert query_router._remaining_budget(100.0, 60) == 50.0


def test_remaining_budget_never_goes_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exhausted budget reports zero seconds, never a negative timeout."""
    monkeypatch.setattr(query_router.time, "monotonic", lambda: 500.0)
    assert query_router._remaining_budget(100.0, 60) == 0.0


def test_timeout_error_is_the_uniform_504_envelope() -> None:
    """The budget-exhausted error is a 504 with the fixed timeout code and message."""
    err = query_router._timeout_error()
    assert err.status_code == 504
    assert err.code.value == "timeout"
    assert err.message == "Query generation timed out."
