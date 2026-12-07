"""``kb models download`` plans and fetches only the models the configuration loads (7.4)."""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from kb.cli import app
from kb.config import Settings, get_settings
from kb.llm.prefetch import planned_models, prefetch


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/db",
        "JWT_SECRET": "test-secret-key-minimum-32-chars",
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "RERANKER_PROVIDER": "bm25",
        "GROUNDING_CHECK": "off",
    }
    return Settings(**{**base, **kw})


def test_fake_and_bm25_providers_plan_no_downloads() -> None:
    assert planned_models(_settings()) == []


def test_a_sentence_transformers_embedder_and_an_nli_model_are_planned() -> None:
    specs = planned_models(
        _settings(
            EMBEDDING_PROVIDER="sentence-transformers",
            EMBEDDING_MODEL="BAAI/bge-base-en-v1.5",
            GROUNDING_CHECK="nli",
            GROUNDING_NLI_MODEL="cross-encoder/nli-deberta-v3-base",
        )
    )
    assert [(s.role, s.name) for s in specs] == [
        ("embedder", "BAAI/bge-base-en-v1.5"),
        ("grounding-nli", "cross-encoder/nli-deberta-v3-base"),
    ]


def test_a_fake_nli_model_is_never_downloaded() -> None:
    assert planned_models(_settings(GROUNDING_CHECK="nli", GROUNDING_NLI_MODEL="fake")) == []


def test_a_cross_encoder_reranker_is_planned_only_for_that_provider() -> None:
    settings = _settings(
        RERANKER_PROVIDER="sentence-transformers",
        RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    assert [s.role for s in planned_models(settings)] == ["reranker"]


def test_prefetch_calls_the_downloader_once_per_planned_model_and_propagates_errors() -> None:
    settings = _settings(EMBEDDING_PROVIDER="sentence-transformers", EMBEDDING_MODEL="org/model")
    seen: list[str] = []

    def fetch(name: str) -> str:
        seen.append(name)
        return f"/cache/{name}"

    assert [(s.name, p) for s, p in prefetch(settings, fetch)] == [
        ("org/model", "/cache/org/model")
    ]
    assert seen == ["org/model"]

    def boom(name: str) -> str:
        raise OSError("offline")

    with pytest.raises(OSError, match="offline"):
        prefetch(settings, boom)


def test_the_command_lists_models_on_a_dry_run_and_reports_when_there_are_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    get_settings.cache_clear()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("GROUNDING_CHECK", "off")
    monkeypatch.setenv("RERANKER_PROVIDER", "bm25")
    none = runner.invoke(app, ["models", "download", "--dry-run"])
    assert none.exit_code == 0
    assert "nothing to download" in none.output

    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("EMBEDDING_MODEL", "org/model")
    get_settings.cache_clear()
    listed = runner.invoke(app, ["models", "download", "--dry-run"])
    assert listed.exit_code == 0
    assert "would download embedder: org/model" in listed.output
    get_settings.cache_clear()  # do not leak these settings into other tests
