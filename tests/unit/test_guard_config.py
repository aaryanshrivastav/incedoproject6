"""Guard settings: defaults, validation and the production start-up refusal."""

from typing import Any

import pytest
from pydantic import ValidationError

from kb.config import Settings

_BASE: dict[str, Any] = {
    "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
    "REDIS_URL": "redis://localhost:6379/0",
    "JWT_SECRET": "x" * 40,
    "EMBEDDING_DIM": 768,
}


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{**_BASE, **overrides})  # type: ignore[call-arg]


def test_guard_defaults_match_the_documented_values() -> None:
    s = _settings()
    assert s.GUARD_ENABLED is True and s.GUARD_FAIL_MODE == "closed"
    assert s.GUARD_LLM_TIMEOUT_SECONDS == 8
    assert s.PII_SCORE_THRESHOLD == 0.4 and s.PII_SPACY_MODEL == "en_core_web_sm"
    assert (s.INJECTION_BLOCK_THRESHOLD, s.INJECTION_REVIEW_THRESHOLD) == (80, 40)
    assert s.TOPIC_BLOCK_THRESHOLD == 70
    assert s.INJECTION_CLASSIFIER == "none" and s.INJECTION_GRAY_POLICY == "allow"
    assert (
        s.PII_ENTITIES_INPUT == "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IBAN_CODE,IP_ADDRESS,US_SSN"
    )


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_to_start_with_the_guard_off(env: str) -> None:
    with pytest.raises(ValidationError, match="GUARD_ENABLED"):
        _settings(APP_ENV=env, GUARD_ENABLED=False)


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_to_start_with_an_open_fail_mode(env: str) -> None:
    with pytest.raises(ValidationError, match="GUARD_FAIL_MODE"):
        _settings(APP_ENV=env, GUARD_FAIL_MODE="open")


def test_production_starts_with_the_guard_on_and_closed() -> None:
    assert _settings(APP_ENV="production").GUARD_ENABLED is True


@pytest.mark.parametrize("env", ["local", "test"])
def test_local_and_test_may_turn_the_guard_off_or_open(env: str) -> None:
    assert (
        _settings(APP_ENV=env, GUARD_ENABLED=False, GUARD_FAIL_MODE="open").GUARD_FAIL_MODE
        == "open"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"GUARD_FAIL_MODE": "maybe"},
        {"INJECTION_CLASSIFIER": "regex"},
        {"INJECTION_GRAY_POLICY": "ask"},
        {"INJECTION_BLOCK_THRESHOLD": 0},
        {"INJECTION_BLOCK_THRESHOLD": 101},
        {"PII_SCORE_THRESHOLD": 1.5},
        {"GUARD_LLM_TIMEOUT_SECONDS": 0},
    ],
)
def test_invalid_guard_settings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(**overrides)
