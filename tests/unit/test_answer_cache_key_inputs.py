"""Inputs that change an answer must change the answer-cache key (phase 7 audit F7, F8)."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from kb.cache.answers import AnswerCache
from kb.cache.embeddings import normalize_query
from kb.config import Settings
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.rag.factory import build_answer_cache


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "test-secret-key-minimum-32-chars-long",
        "EMBEDDING_DIM": 768,
        "APP_ENV": "test",
    }
    return Settings(**{**base, **overrides})  # type: ignore[arg-type]


def _ctx_hash(settings: Settings, generator: Generator) -> str:
    cache: AnswerCache = build_answer_cache(
        settings,
        MagicMock(),
        MagicMock(),
        generator=generator,
        llm_client=LLMClient(FakeLLM()),
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        retrieval_cfg=RetrievalConfig(),
        rerank_cfg=RerankConfig(),
        context_cfg=ContextConfig(),
        min_score=None,
        min_similarity=None,
    )
    return cache._ctx.generation_hash


def _generator() -> Generator:
    return Generator(LLMClient(FakeLLM()))


@pytest.mark.parametrize(
    "override",
    [{"OLLAMA_MAX_TOKENS": 512}, {"OLLAMA_NUM_CTX": 4096}, {"OPENROUTER_MAX_TOKENS": 512}],
)
def test_a_generation_limit_changes_the_answer_cache_key(override: dict[str, int]) -> None:
    assert _ctx_hash(_settings(), _generator()) != _ctx_hash(_settings(**override), _generator())


def test_the_same_generation_setup_gives_the_same_hash() -> None:
    assert _ctx_hash(_settings(), _generator()) == _ctx_hash(_settings(), _generator())


def test_a_changed_retry_prompt_changes_the_answer_cache_key() -> None:
    generator = _generator()
    before = _ctx_hash(_settings(), generator)
    meta = generator._json_retry_meta
    generator._json_retry_meta = meta.model_copy(update={"version": "9.9.9"})
    assert _ctx_hash(_settings(), generator) != before
    generator._json_retry_meta = meta
    generator._uncited_retry_meta = generator._uncited_retry_meta.model_copy(
        update={"sha256": "0" * 64}
    )
    assert _ctx_hash(_settings(), generator) != before


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Is the allowance 10² dollars?", "Is the allowance 102 dollars?"),
        ("Does the policy apply in the US?", "Does the policy apply in the us?"),
        ("ＵＳ rules", "US rules"),  # fullwidth letters are not folded into ASCII
    ],
)
def test_questions_that_differ_in_case_or_compatibility_characters_do_not_share_a_key(
    a: str, b: str
) -> None:
    assert normalize_query(a) != normalize_query(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("How many  days?", "How many days?"),
        ("How many\tdays?\n", "How many days?"),
        ("  How many days?  ", "How many days?"),
        ("café?", "café?"),  # precomposed and combining forms are the same text
    ],
)
def test_whitespace_and_composition_differences_still_share_a_key(a: str, b: str) -> None:
    assert normalize_query(a) == normalize_query(b)
