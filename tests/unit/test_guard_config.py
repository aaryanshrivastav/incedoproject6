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
    assert s.INJECTION_CLASSIFIER == "none" and s.INJECTION_GRAY_POLICY == "block"
    assert s.PII_ENTITIES_INPUT == (  # regional IDs added by D-116, passports by D-128
        "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IBAN_CODE,IP_ADDRESS,US_SSN,IN_AADHAAR,IN_PAN,"
        "UK_NINO,US_PASSPORT,IN_PASSPORT"
    )


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_to_start_with_the_guard_off(env: str) -> None:
    with pytest.raises(ValidationError, match="GUARD_ENABLED"):
        _settings(APP_ENV=env, GUARD_ENABLED=False)


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_to_start_with_an_open_fail_mode(env: str) -> None:
    with pytest.raises(ValidationError, match="GUARD_FAIL_MODE"):
        _settings(APP_ENV=env, GUARD_FAIL_MODE="open")


@pytest.mark.parametrize("env", ["production", "staging"])
@pytest.mark.parametrize("level", ["DEBUG", " debug "])
def test_a_non_local_environment_refuses_to_start_with_debug_logging(env: str, level: str) -> None:
    """DEBUG logs are outside I4's INFO+ rule and may carry raw text (audit phase 5, F13)."""
    with pytest.raises(ValidationError, match="LOG_LEVEL"):
        _settings(APP_ENV=env, LOG_LEVEL=level)


@pytest.mark.parametrize("env", ["local", "test"])
def test_local_and_test_may_log_at_debug(env: str) -> None:
    assert _settings(APP_ENV=env, LOG_LEVEL="DEBUG").LOG_LEVEL == "DEBUG"


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_provisional_streaming(env: str) -> None:
    """Provisional mode streams unchecked model text: prompt, canary, PII (audit phase 5, F7)."""
    with pytest.raises(ValidationError, match="STREAM_MODE"):
        _settings(APP_ENV=env, STREAM_MODE="provisional")


@pytest.mark.parametrize("env", ["local", "test"])
def test_local_and_test_may_stream_provisionally(env: str) -> None:
    assert _settings(APP_ENV=env, STREAM_MODE="provisional").STREAM_MODE == "provisional"


def test_production_streams_validated_by_default() -> None:
    assert _settings(APP_ENV="production").STREAM_MODE == "validated"


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_non_local_environment_refuses_to_allow_the_gray_zone_unclassified(env: str) -> None:
    """Gray-zone input must be blocked or classified outside local/test (audit phase 5, F1/F5)."""
    with pytest.raises(ValidationError, match="INJECTION_GRAY_POLICY"):
        _settings(APP_ENV=env, INJECTION_GRAY_POLICY="allow")


def test_production_may_allow_the_gray_zone_when_a_classifier_decides_it() -> None:
    s = _settings(APP_ENV="production", INJECTION_GRAY_POLICY="allow", INJECTION_CLASSIFIER="llm")
    assert s.INJECTION_GRAY_POLICY == "allow"


@pytest.mark.parametrize("env", ["local", "test"])
def test_local_and_test_may_allow_the_gray_zone(env: str) -> None:
    assert _settings(APP_ENV=env, INJECTION_GRAY_POLICY="allow").INJECTION_GRAY_POLICY == "allow"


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


@pytest.mark.parametrize("env", ["production", "local", "test"])
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"INJECTION_REVIEW_THRESHOLD": 90, "INJECTION_BLOCK_THRESHOLD": 80},
            "INJECTION_REVIEW_THRESHOLD",
        ),
        (
            {"CONTEXT_INJECTION_FLAG_THRESHOLD": 60, "CONTEXT_INJECTION_DROP_THRESHOLD": 30},
            "CONTEXT_INJECTION_FLAG_THRESHOLD",
        ),
    ],
)
def test_inverted_guard_thresholds_are_refused_in_every_environment(
    env: str, overrides: dict[str, Any], message: str
) -> None:
    """Audit F17: review above block, or flag above drop, used to start."""
    with pytest.raises(ValidationError, match=message):
        _settings(APP_ENV=env, **overrides)


def test_equal_review_and_block_thresholds_are_allowed() -> None:
    s = _settings(INJECTION_REVIEW_THRESHOLD=80, CONTEXT_INJECTION_FLAG_THRESHOLD=80)
    assert s.INJECTION_REVIEW_THRESHOLD == s.INJECTION_BLOCK_THRESHOLD == 80
