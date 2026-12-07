"""6.2: prompt file hashes feed the eval config hash; online-eval report helpers."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.evaluation.runner import compute_eval_config_hash
from kb.generation.prompts import parse_prompt_file
from kb.online_eval_cli import parse_since, summarize


def _hash(prompt_hashes: dict[str, str]) -> str:
    return compute_eval_config_hash(
        retrieval_cfg=RetrievalConfig(),
        rerank_cfg=RerankConfig(),
        context_cfg=ContextConfig(),
        refusal_min_score=0.0,
        on_uncited="retry",
        answer_prompt=("answer", "2.2.0"),
        models={"llm": "m", "embedder": "e", "reranker": "r", "judge": "j"},
        judge_prompt_versions={"judge_faithfulness": "1.0.0"},
        golden_hash="g",
        prompt_hashes=prompt_hashes,
    )


def test_eval_config_hash_changes_when_a_prompt_file_changes() -> None:
    base = {"answer": "a" * 64, "rewrite": "b" * 64}
    assert _hash(base) == _hash(dict(base))
    assert _hash(base) != _hash({**base, "answer": "c" * 64})


def test_prompt_hash_follows_the_file_on_disk(tmp_path: Path) -> None:
    path = tmp_path / "demo.v1.0.0.md"
    lines = ["---", "name: demo", "version: 1.0.0", "purpose: t", "variables: []"]
    lines += ["changelog: 1.0.0: x", "---", "", "{}"]
    head = "\n".join(lines)
    path.write_text(head.format("A") + "\n", encoding="utf-8")
    before = parse_prompt_file(path).meta.sha256
    path.write_text(head.format("B") + "\n", encoding="utf-8")
    assert parse_prompt_file(path).meta.sha256 != before


def test_parse_since() -> None:
    now = datetime(2026, 12, 7, tzinfo=UTC)
    assert parse_since("24h", now) == now - timedelta(hours=24)
    assert parse_since("7d", now) == now - timedelta(days=7)
    assert parse_since("30m", now) == now - timedelta(minutes=30)
    with pytest.raises(ValueError):
        parse_since("yesterday")


def test_summary_groups_by_prompt_and_lists_lowest_ids_only() -> None:
    rows: list[tuple[str, str, str | None, float | None, str]] = [
        (f"r{i}", "answer", "2.2.0", i / 20, "ok") for i in range(15)
    ] + [
        ("f1", "answer", "2.2.0", None, "judge_failure"),
        ("n1", "answer", "2.3.0", 1.0, "ok"),
    ]
    by_prompt = {g["group"]: g for g in summarize(rows, by_prompt=True)}
    g = by_prompt["answer@2.2.0"]
    assert g["n"] == 15 and g["judge_failure_rate"] == pytest.approx(1 / 16)
    lowest = g["lowest"]
    assert isinstance(lowest, list) and len(lowest) == 10
    assert [rid for rid, _ in lowest][:3] == ["r0", "r1", "r2"]
    assert by_prompt["answer@2.3.0"]["mean"] == 1.0
    overall = summarize(rows, by_prompt=False)
    assert len(overall) == 1 and overall[0]["group"] == "all"


def test_two_prompts_sharing_a_version_string_are_reported_separately() -> None:
    """P6-F6: ``--by-prompt`` keys by name@version, so equal version strings do not merge."""
    rows: list[tuple[str, str, str | None, float | None, str]] = [
        ("a1", "answer", "1.0.0", 0.9, "ok"),
        ("a2", "answer", "1.0.0", 0.7, "ok"),
        ("g1", "answer_multi", "1.0.0", 0.2, "ok"),
    ]
    groups = {g["group"]: g for g in summarize(rows, by_prompt=True)}
    assert set(groups) == {"answer@1.0.0", "answer_multi@1.0.0"}
    assert groups["answer@1.0.0"]["n"] == 2
    assert groups["answer_multi@1.0.0"]["mean"] == pytest.approx(0.2)
