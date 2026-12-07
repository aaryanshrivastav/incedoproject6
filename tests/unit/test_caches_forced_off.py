"""Evaluation, red-team and prompt-compare runs never use a cache (D-152, D-153).

A cached vector or answer would hide the very change those runs exist to measure, so the caches
are off by construction (only the API app builds them) and by setting (``without_caches``).
"""

import ast
from pathlib import Path
from typing import Any

import pytest

from kb.config import Settings
from kb.evaluation import execute
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.rag.factory import build_rag_service
from kb.redteam.harness import redteam_settings

SRC = Path(__file__).resolve().parents[2] / "src" / "kb"


def settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "unit-test-secret-key-minimum-32-chars-long",
        "EMBEDDING_DIM": 768,
        "APP_ENV": "test",
    }
    base.update(kw)
    return Settings(_env_file=None, **base)


def test_without_caches_turns_both_off() -> None:
    s = settings(ANSWER_CACHE_ENABLED=True, EMBED_CACHE_ENABLED=True).without_caches()
    assert s.ANSWER_CACHE_ENABLED is False and s.EMBED_CACHE_ENABLED is False


def test_the_red_team_suite_runs_with_caches_off_even_if_the_environment_enables_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "true")
    monkeypatch.setenv("EMBED_CACHE_ENABLED", "true")
    s = redteam_settings("postgresql+psycopg://kb:kb@localhost:5433/kb", "redis://localhost:6379/0")
    assert s.ANSWER_CACHE_ENABLED is False and s.EMBED_CACHE_ENABLED is False


def test_a_service_built_without_redis_has_no_answer_cache_even_when_enabled() -> None:
    service = build_rag_service(
        settings(ANSWER_CACHE_ENABLED=True),
        session_factory=object(),  # type: ignore[arg-type]
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm_client=LLMClient(FakeLLM()),
        with_guards=False,
    )
    assert service.answer_cache is None


def test_a_service_built_with_redis_and_the_flag_has_one() -> None:
    service = build_rag_service(
        settings(ANSWER_CACHE_ENABLED=True),
        session_factory=object(),  # type: ignore[arg-type]
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm_client=LLMClient(FakeLLM()),
        with_guards=False,
        redis_client=object(),
    )
    assert service.answer_cache is not None


def test_only_the_api_app_builds_a_cache() -> None:
    """No other module constructs a cache or hands Redis to the RAG factory."""
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in ("api/app.py", "rag/factory.py") or rel.startswith("cache/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            keywords = {k.arg for k in node.keywords}
            if name in ("EmbeddingCache", "AnswerCache", "build_answer_cache"):
                offenders.append(f"{rel}: {name}")
            if name == "build_rag_service" and "redis_client" in keywords:
                offenders.append(f"{rel}: build_rag_service(redis_client=...)")
            if name == "instrument_embedder" and "cache" in keywords:
                offenders.append(f"{rel}: instrument_embedder(cache=...)")
    assert offenders == []


class _Stop(Exception):
    pass


async def test_the_golden_evaluation_builds_its_pipeline_with_caches_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Settings] = []

    def spy(cfg: Settings, **_kw: Any) -> Any:
        seen.append(cfg)
        raise _Stop

    monkeypatch.setattr(execute, "build_rag_service", spy)

    with pytest.raises(_Stop):
        await execute.execute_eval(
            settings(ANSWER_CACHE_ENABLED=True, EMBED_CACHE_ENABLED=True),
            golden=tmp_path / "g.jsonl",
            out=tmp_path / "out",
            llm=FakeLLM(),
            embedder=FakeEmbedder(dimension=768),
            reranker=FakeReranker(),
            no_judge=True,
        )

    assert seen[0].ANSWER_CACHE_ENABLED is False and seen[0].EMBED_CACHE_ENABLED is False


def test_prompt_compare_loads_its_settings_with_caches_off() -> None:
    source = (SRC / "prompts_cli.py").read_text(encoding="utf-8")
    assert "get_settings().without_caches()" in source
