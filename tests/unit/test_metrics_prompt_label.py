"""P6-F6 (D-144): prompt metrics are keyed by ``name@version``, never by the version alone."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from kb.observability import metrics as obs_metrics
from kb.observability.metrics import Metrics

ROUTE = "/v1/hubs/{hub_id}/query"


@pytest.fixture
def m() -> Iterator[Metrics]:
    """Install a fresh metrics object: the helpers record on the installed one (``_safe``)."""
    metrics = Metrics(
        routes={ROUTE},
        models=set(),
        prompts={"answer@2.2.0", "guard_grounding@2.2.0"},
    )
    obs_metrics.install(metrics)
    yield metrics
    obs_metrics.install(None)


def _series(m: Metrics, family_name: str, sample: str) -> dict[tuple[str, ...], float]:
    out: dict[tuple[str, ...], float] = {}
    for family in m.registry.collect():
        if family.name != family_name:
            continue
        for s in family.samples:
            if s.name == sample:
                key = tuple(v for k, v in sorted(s.labels.items()) if k != "le")
                out[key] = s.value
    return out


def test_the_same_version_under_two_prompt_names_is_two_series(m: Metrics) -> None:
    obs_metrics.request_finished(ROUTE, "answered", None, "2.2.0", prompt_name="answer")
    obs_metrics.request_finished(ROUTE, "answered", None, "2.2.0", prompt_name="guard_grounding")

    series = _series(m, "kb_answers", "kb_answers_total")
    assert series[("answered", "answer@2.2.0")] == 1.0
    assert series[("answered", "guard_grounding@2.2.0")] == 1.0


def test_the_label_is_a_single_prompt_label_with_no_bare_version_label(m: Metrics) -> None:
    obs_metrics.request_finished(ROUTE, "answered", None, "2.2.0")
    for family in m.registry.collect():
        for s in family.samples:
            assert "prompt_version" not in s.labels


def test_an_unknown_prompt_name_or_version_is_bounded_to_other(m: Metrics) -> None:
    obs_metrics.request_finished(ROUTE, "answered", None, "2.2.0", prompt_name="user-typed-name")
    obs_metrics.request_finished(ROUTE, "answered", None, "9.9.9", prompt_name="answer")
    obs_metrics.request_finished(ROUTE, "answered", None, None, prompt_name="answer")
    assert list(_series(m, "kb_answers", "kb_answers_total")) == [("answered", "other")]


def test_the_default_prompt_name_is_answer_for_callers_that_do_not_pass_one(m: Metrics) -> None:
    obs_metrics.request_finished(ROUTE, "answered", None, "2.2.0")
    assert ("answered", "answer@2.2.0") in _series(m, "kb_answers", "kb_answers_total")


def test_online_faithfulness_is_keyed_by_name_and_version(m: Metrics) -> None:
    obs_metrics.online_eval_result("2.2.0", "ok", 0.5, prompt_name="answer")
    obs_metrics.online_eval_result("2.2.0", "ok", 0.9, prompt_name="guard_grounding")
    counts = _series(m, "kb_online_faithfulness", "kb_online_faithfulness_count")
    assert counts == {("answer@2.2.0",): 1.0, ("guard_grounding@2.2.0",): 1.0}
