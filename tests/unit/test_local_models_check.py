"""An installation without sentence-transformers refuses local-model settings at start-up (D-178).

The Railway free image is built with LOCAL_MODELS=false and has no PyTorch. A setting that needs
the local models must fail when the app is built, not on the first upload or question.
``find_spec`` is patched to report the package missing.
"""

from importlib.machinery import ModuleSpec
from typing import Any

import pytest

from kb.config import Settings
from kb.llm import factory
from kb.llm.bm25_reranker import BM25Reranker
from kb.llm.factory import ConfigError, build_embedder, build_nli_scorer, build_reranker
from kb.llm.fakes import FakeEmbedder, FakeNLI
from kb.llm.gemini import GeminiEmbedder


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "test-secret-key-minimum-32-chars-long",
        "APP_ENV": "test",
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "sentence-transformers",
        "EMBEDDING_MODEL": "BAAI/bge-base-en-v1.5",
        "RERANKER_PROVIDER": "sentence-transformers",
        "GROUNDING_NLI_MODEL": "cross-encoder/nli-deberta-v3-base",
    }
    return Settings(_env_file=None, **{**base, **overrides})  # type: ignore[call-arg]


@pytest.fixture
def no_local_models(monkeypatch: pytest.MonkeyPatch) -> None:
    real = factory.importlib.util.find_spec

    def find_spec(name: str, *args: Any, **kwargs: Any) -> ModuleSpec | None:
        if name == "sentence_transformers":
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(factory.importlib.util, "find_spec", find_spec)


@pytest.mark.usefixtures("no_local_models")
def test_a_local_embedder_is_refused_when_the_local_models_are_missing() -> None:
    with pytest.raises(ConfigError, match="EMBEDDING_PROVIDER=sentence-transformers.*LOCAL_MODELS"):
        build_embedder(_settings())


@pytest.mark.usefixtures("no_local_models")
def test_a_local_reranker_is_refused_when_the_local_models_are_missing() -> None:
    with pytest.raises(ConfigError, match="RERANKER_PROVIDER=sentence-transformers"):
        build_reranker(_settings())


@pytest.mark.usefixtures("no_local_models")
def test_nli_grounding_is_refused_when_the_local_models_are_missing() -> None:
    with pytest.raises(ConfigError, match="GROUNDING_CHECK=nli"):
        build_nli_scorer(_settings())


@pytest.mark.usefixtures("no_local_models")
def test_the_hosted_profile_builds_without_the_local_models() -> None:
    hosted = _settings(
        EMBEDDING_PROVIDER="gemini",
        EMBEDDING_MODEL="gemini-embedding-001",
        EMBEDDING_QUERY_PREFIX="",
        GEMINI_API_KEY="gm-test-not-a-real-key-0123456789",
        RERANKER_PROVIDER="bm25",
        GROUNDING_NLI_MODEL="fake",
    )

    assert isinstance(build_embedder(hosted), GeminiEmbedder)
    assert isinstance(build_reranker(hosted), BM25Reranker)
    assert isinstance(build_nli_scorer(hosted), FakeNLI)
    assert isinstance(build_embedder(_settings(EMBEDDING_PROVIDER="fake")), FakeEmbedder)


def test_a_loaded_module_without_a_spec_counts_as_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module already in sys.modules with no ``__spec__`` makes find_spec raise ValueError."""

    def find_spec(name: str, *args: Any, **kwargs: Any) -> ModuleSpec | None:
        raise ValueError(f"{name}.__spec__ is None")

    monkeypatch.setattr(factory.importlib.util, "find_spec", find_spec)

    factory._require_local_models("EMBEDDING_PROVIDER=sentence-transformers")  # no error
