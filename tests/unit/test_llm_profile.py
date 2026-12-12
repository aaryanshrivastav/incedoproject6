"""The LLM profile switch (D-170): local keys for development, OpenRouter keys for the demo.

Settings are built with ``_env_file=None`` so a developer's ``.env`` cannot change the result;
the environment-variable test sets the keys with monkeypatch, which is how a real ``.env`` reaches
the app.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from kb.config import Settings

_SECRET = "a-very-strong-test-secret-for-unit-tests-0123456789"
_PROFILE_KEYS = (
    "LLM_BACKEND",
    "LOCAL_LLM_PROVIDER",
    "LOCAL_LLM_MODEL",
    "OPENROUTER_LLM_MODEL",
    "LLM_PROVIDER",
    "LLM_MODEL",
)


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _SECRET,
        "EMBEDDING_DIM": 768,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def _no_profile_keys_from_the_developer_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _PROFILE_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_the_local_profile_is_the_default() -> None:
    s = _settings()
    assert s.LLM_BACKEND == "local"
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("ollama", "llama3.2:3b")


def test_the_local_profile_reads_its_keys_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen2.5:3b")
    s = _settings()
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("ollama", "qwen2.5:3b")


def test_the_openrouter_profile_uses_the_openrouter_model() -> None:
    s = _settings(LLM_BACKEND="openrouter", OPENROUTER_LLM_MODEL="vendor/name:free")
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("openrouter", "vendor/name:free")


def test_the_openrouter_profile_ignores_the_local_keys() -> None:
    s = _settings(
        LLM_BACKEND="openrouter",
        OPENROUTER_LLM_MODEL="vendor/name:free",
        LOCAL_LLM_MODEL="qwen2.5:3b",
    )
    assert s.LLM_MODEL == "vendor/name:free"


def test_the_local_profile_ignores_the_openrouter_model() -> None:
    s = _settings(OPENROUTER_LLM_MODEL="vendor/name:free")
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("ollama", "llama3.2:3b")


def test_the_openrouter_profile_refuses_to_start_without_a_model() -> None:
    with pytest.raises(ValidationError, match="OPENROUTER_LLM_MODEL is required"):
        _settings(LLM_BACKEND="openrouter", OPENROUTER_LLM_MODEL="  ")


def test_a_blank_provider_and_model_mean_the_profile_applies() -> None:
    # .env.example ships LLM_PROVIDER= and LLM_MODEL= blank; that must not override the profile.
    s = _settings(
        LLM_BACKEND="openrouter",
        OPENROUTER_LLM_MODEL="vendor/name:free",
        LLM_PROVIDER="",
        LLM_MODEL="  ",
    )
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("openrouter", "vendor/name:free")


def test_an_explicit_provider_and_model_override_the_profile() -> None:
    s = _settings(
        LLM_BACKEND="openrouter",
        OPENROUTER_LLM_MODEL="vendor/name:free",
        LLM_PROVIDER="fake",
        LLM_MODEL="fake-model",
    )
    assert (s.LLM_PROVIDER, s.LLM_MODEL) == ("fake", "fake-model")


def test_an_unknown_backend_is_refused() -> None:
    with pytest.raises(ValidationError):
        _settings(LLM_BACKEND="azure")
