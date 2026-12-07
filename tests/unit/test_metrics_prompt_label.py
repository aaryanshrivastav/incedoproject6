"""Phase 6 minor F6: prompt metrics carry the prompt name, not only its version string."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from kb.observability import metrics as obs_metrics
from kb.observability.metrics import Metrics


@pytest.fixture
def m() -> Iterator[Metrics]:
    """Install a fresh metrics object: the helpers record on the installed one (``_safe``)."""
    metrics = Metrics(
        routes={"/v1/hubs/{hub_id}/query"},
        models=set(),
        prompt_versions={"2.2.0"},
        prompt_names={"answer", "guard_grounding"},
    )
    obs_metrics.install(metrics)
    yield metrics
    obs_metrics.install(None)


def _answer_series(m: Metrics) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for family in m.registry.collect():
        if family.name != "kb_answers":
            continue
        for s in family.samples:
            if s.name == "kb_answers_total":
                out[(s.labels["outcome"], s.labels["prompt"], s.labels["prompt_version"])] = s.value
    return out


def test_the_same_version_under_two_prompt_names_is_two_series(m: Metrics) -> None:
    route = "/v1/hubs/{hub_id}/query"
    obs_metrics.request_finished(route, "answered", None, "2.2.0", prompt_name="answer")
    obs_metrics.request_finished(route, "answered", None, "2.2.0", prompt_name="guard_grounding")

    series = _answer_series(m)
    assert series[("answered", "answer", "2.2.0")] == 1.0
    assert series[("answered", "guard_grounding", "2.2.0")] == 1.0


def test_an_unknown_prompt_name_is_bounded_to_other(m: Metrics) -> None:
    obs_metrics.request_finished(
        "/v1/hubs/{hub_id}/query", "answered", None, "2.2.0", prompt_name="user-typed-name"
    )
    assert list(_answer_series(m)) == [("answered", "other", "2.2.0")]


def test_the_default_prompt_name_is_answer_for_callers_that_do_not_pass_one(m: Metrics) -> None:
    obs_metrics.request_finished("/v1/hubs/{hub_id}/query", "answered", None, "2.2.0")
    assert ("answered", "answer", "2.2.0") in _answer_series(m)
