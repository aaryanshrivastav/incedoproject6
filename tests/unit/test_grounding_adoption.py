"""The NLI grounding check is the production default (audit phase 5, F10; D-113)."""

import sys
import types
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from kb.config import Settings
from kb.domain.answers import AnswerResult
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.generation.citations import resolve_citations
from kb.guardrails.grounding import GroundingChecker
from kb.guardrails.grounding_nli import NLIGroundingChecker
from kb.guardrails.output_guard import OutputGuard
from kb.guardrails.pii import FakeRedactor
from kb.llm.factory import ConfigError, build_nli_scorer
from kb.llm.fakes import FakeNLI
from kb.llm.nli import NLIScorerError, SentenceTransformersNLI
from kb.rag.factory import build_guards

_BASE: dict[str, Any] = {
    "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
    "REDIS_URL": "redis://localhost:6379/0",
    "JWT_SECRET": "x" * 40,
    "EMBEDDING_DIM": 768,
    "LLM_PROVIDER": "fake",
}


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{**_BASE, **overrides})  # type: ignore[call-arg]


# --- settings ---------------------------------------------------------------------------------


def test_the_default_grounding_check_is_the_base_nli_model_at_one_half(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROUNDING_NLI_MODEL", raising=False)  # conftest pins the fake
    s = _settings()
    assert s.GROUNDING_CHECK == "nli"
    assert s.GROUNDING_NLI_MODEL == "cross-encoder/nli-deberta-v3-base"
    assert s.GROUNDING_NLI_THRESHOLD == 0.5


@pytest.mark.parametrize("check", ["nli", "llm"])
def test_production_accepts_either_grounding_check(check: str) -> None:
    assert _settings(APP_ENV="production", GROUNDING_CHECK=check).GROUNDING_CHECK == check


def test_production_still_refuses_to_start_with_grounding_off() -> None:
    with pytest.raises(ValidationError, match="'nli' or 'llm'"):
        _settings(APP_ENV="production", GROUNDING_CHECK="off")


@pytest.mark.parametrize(
    "overrides",
    [
        {"GROUNDING_CHECK": "maybe"},
        {"GROUNDING_NLI_THRESHOLD": 1.5},
        {"GROUNDING_NLI_THRESHOLD": -0.1},
    ],
)
def test_invalid_grounding_settings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(**overrides)


# --- factory ----------------------------------------------------------------------------------


def test_the_fake_model_name_builds_the_word_overlap_double() -> None:
    assert isinstance(build_nli_scorer(_settings(GROUNDING_NLI_MODEL="fake")), FakeNLI)


def test_a_real_model_name_builds_the_cross_encoder_without_loading_it() -> None:
    scorer = build_nli_scorer(_settings(GROUNDING_NLI_MODEL="cross-encoder/nli-deberta-v3-base"))
    assert isinstance(scorer, SentenceTransformersNLI)
    assert scorer._model is None  # loaded on first use, not at app start


def test_an_empty_model_name_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        build_nli_scorer(_settings(GROUNDING_NLI_MODEL="  "))


@pytest.mark.parametrize(
    ("check", "kind"),
    [("nli", NLIGroundingChecker), ("llm", GroundingChecker), ("off", type(None))],
)
def test_build_guards_wires_the_configured_grounding_check(check: str, kind: type) -> None:
    _, output_guard = build_guards(_settings(GROUNDING_CHECK=check, GROUNDING_NLI_MODEL="fake"))
    assert isinstance(output_guard._grounding, kind)


# --- lazy loading -----------------------------------------------------------------------------


class _Config:
    def __init__(self, id2label: dict[int, str]) -> None:
        self.id2label = id2label


class _CrossEncoder:
    loads = 0
    id2label: dict[int, str] = {0: "contradiction", 1: "entailment", 2: "neutral"}

    def __init__(self, name: str, max_length: int) -> None:
        type(self).loads += 1
        self.model = types.SimpleNamespace(config=_Config(type(self).id2label))

    def predict(self, pairs: Sequence[tuple[str, str]], **_: object) -> list[list[float]]:
        return [[0.0, 10.0, 0.0] for _ in pairs]


def _install(monkeypatch: pytest.MonkeyPatch, encoder: type) -> None:
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = encoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_the_model_loads_once_on_first_use_and_reads_the_entailment_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CrossEncoder.loads = 0
    _install(monkeypatch, _CrossEncoder)
    scorer = SentenceTransformersNLI("m")
    assert _CrossEncoder.loads == 0
    scores = scorer.entailment([("p", "h"), ("p2", "h2")])
    scorer.entailment([("p", "h")])
    assert _CrossEncoder.loads == 1
    assert all(s > 0.99 for s in scores) and len(scores) == 2


def test_a_model_without_an_entailment_label_fails_to_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoEntailment(_CrossEncoder):
        id2label = {0: "positive", 1: "negative"}

    _install(monkeypatch, _NoEntailment)
    with pytest.raises(NLIScorerError):
        SentenceTransformersNLI("m").entailment([("p", "h")])


def test_a_load_failure_is_an_nli_error_without_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Broken:
        def __init__(self, *_: object, **__: object) -> None:
            raise OSError("secret/path/on/disk")

    _install(monkeypatch, _Broken)
    with pytest.raises(NLIScorerError) as info:
        SentenceTransformersNLI("m").load()
    assert "secret" not in str(info.value)


# --- end to end through the output guard ------------------------------------------------------


@pytest.mark.asyncio
async def test_the_output_guard_with_the_nli_check_removes_an_invented_sentence() -> None:
    item = ContextItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Leave policy",
        source_uri="leave.pdf",
        ordinal=0,
        text="Employees get twenty days of paid leave per year.",
        content_hash="h",
        final_score=0.9,
    )
    bundle = ContextBundle(items=[item])
    cid = item.chunk_id
    answer = (
        f"Employees get twenty days of paid leave per year. [[chunk:{cid}]] "
        "The chief executive receives a private jet allowance."
    )
    guard = OutputGuard(
        redactor=FakeRedactor(),
        always_redact=frozenset(),
        grounding=NLIGroundingChecker(FakeNLI(), threshold=0.5, timeout_seconds=5),
        min_supported=0.5,
    )
    result = AnswerResult(
        answer=answer,
        citations=resolve_citations([cid], bundle),
        prompt_version="2.2.0",
        model="fake",
    )
    out = await guard.check(result, bundle, "Answer from the context only.")
    assert not out.refusal
    assert "twenty days" in out.answer and "jet" not in out.answer
