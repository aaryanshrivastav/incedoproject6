"""A fresh ``cp .env.example .env`` must load (found by the 7.4 quickstart verification)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kb.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
REQUIRED = {
    "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/db",
    "JWT_SECRET": "test-secret-key-minimum-32-chars",
    "REDIS_URL": "redis://localhost:6379/0",
}


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    names = [
        line.split("=", 1)[0]
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and "=" in line
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_the_shipped_env_example_loads_with_only_the_required_values_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    settings = Settings(_env_file=str(ENV_EXAMPLE), **REQUIRED)  # type: ignore[call-arg]
    assert settings.APP_ENV == "local"


def test_blank_optional_numbers_mean_unset_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    settings = Settings(  # type: ignore[call-arg]
        **REQUIRED, RETRIEVAL_HNSW_EF_SEARCH="", REFUSAL_MIN_SCORE="", EMBEDDING_DIM=768
    )
    assert settings.RETRIEVAL_HNSW_EF_SEARCH is None
    assert settings.REFUSAL_MIN_SCORE is None


def test_a_set_hnsw_width_still_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    settings = Settings(**REQUIRED, RETRIEVAL_HNSW_EF_SEARCH="80", EMBEDDING_DIM=768)  # type: ignore[call-arg]
    assert settings.RETRIEVAL_HNSW_EF_SEARCH == 80
