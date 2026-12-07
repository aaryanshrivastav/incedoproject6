"""6.2 (E6.4): promotion and rollback refusals and success."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kb.evaluation.golden import golden_file_hash
from kb.evaluation.prompt_compare import (
    REQUIRED_CONDITIONS,
    CompareReport,
    Condition,
    MetricComparison,
    SideInfo,
    write_compare_report,
)
from kb.evaluation.prompt_promotion import (
    PromotionError,
    check_promotion,
    promote,
    rollback,
)
from kb.generation.prompts import PromptRegistry


def _prompt(root: Path, version: str, body: str) -> None:
    (root / f"demo.v{version}.md").write_text(
        f"---\nname: demo\nversion: {version}\npurpose: t\nvariables: []\n"
        f"changelog: {version}: x\n---\n\n{body}\n",
        encoding="utf-8",
    )


# The first real golden item: promotion hashes the file with the golden loader.
_REPO_GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "golden" / "golden.jsonl"
GOLDEN_ITEM = _REPO_GOLDEN.read_text(encoding="utf-8").splitlines()[0] + "\n"


@pytest.fixture(autouse=True)
def canonical_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Promotion compares the report against eval/golden/golden.jsonl under the cwd."""
    golden = tmp_path / "eval" / "golden" / "golden.jsonl"
    golden.parent.mkdir(parents=True)
    golden.write_text(GOLDEN_ITEM, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return golden


@pytest.fixture
def registry(tmp_path: Path) -> PromptRegistry:
    root = tmp_path / "prompts"
    root.mkdir()
    _prompt(root, "1.0.0", "Base.")
    _prompt(root, "1.0.1", "Candidate.")
    reg = PromptRegistry(root)
    reg.write_registry({"schema": 1, "prompts": {}})
    reg.write_lock({})
    reg.release("demo", "1.0.0")
    reg.activate("demo", "1.0.0", action="bootstrap", report=None, operator="t")
    return reg


def _write_report(
    reg: PromptRegistry,
    tmp_path: Path,
    *,
    a: str = "1.0.0",
    b: str = "1.0.1",
    promotable: bool = True,
    when: datetime | None = None,
    name: str = "demo",
    golden_hash: str | None = None,
    n_items: int = 1,
    conditions: list[Condition] | None = None,
    metrics: list[MetricComparison] | None = None,
) -> Path:
    if conditions is None:
        conditions = [Condition(name=c, passed=promotable, detail="") for c in REQUIRED_CONDITIONS]
    if metrics is None:
        metrics = [
            MetricComparison(
                metric="faithfulness",
                direction="higher",
                a=0.9,
                b=0.9,
                delta=0.0,
                gated=True,
                status="PASS",
            )
        ]
    report = CompareReport(
        timestamp=(when or datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        git_commit="abc",
        prompt_name=name,
        a=SideInfo(version=a, sha256=reg.get("demo", a).meta.sha256),
        b=SideInfo(version=b, sha256=reg.get("demo", b).meta.sha256),
        golden_hash=golden_hash or golden_file_hash(Path("eval/golden/golden.jsonl")),
        golden_path="eval/golden/golden.jsonl",
        repeats=1,
        seed=1,
        n_items=n_items,
        metrics=metrics,
        conditions=conditions,
        promotable=promotable,
    )
    return write_compare_report(report, tmp_path / "report")


def test_promote_without_a_report_is_refused(registry: PromptRegistry) -> None:
    with pytest.raises(PromotionError, match="report is required"):
        promote(registry, "demo", "1.0.1", None, "op")
    assert registry.active("demo") == "1.0.0"


def test_promote_with_an_unreadable_report_is_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    with pytest.raises(PromotionError, match="Cannot read"):
        promote(registry, "demo", "1.0.1", tmp_path / "nothing", "op")


def test_promote_with_a_report_for_other_versions_is_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    _prompt(registry.root, "1.0.2", "Another.")
    out = _write_report(registry, tmp_path, b="1.0.2")
    with pytest.raises(PromotionError, match="1.0.0 -> 1.0.2"):
        promote(registry, "demo", "1.0.1", out, "op")


def test_promote_with_a_report_for_another_prompt_is_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path, name="other")
    with pytest.raises(PromotionError, match="not 'demo'"):
        promote(registry, "demo", "1.0.1", out, "op")


def test_promote_with_a_non_promotable_report_is_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path, promotable=False)
    with pytest.raises(PromotionError, match="not promotable"):
        promote(registry, "demo", "1.0.1", out, "op")
    assert registry.active("demo") == "1.0.0"


def test_promote_with_a_stale_report_is_refused(registry: PromptRegistry, tmp_path: Path) -> None:
    out = _write_report(registry, tmp_path, when=datetime(2020, 1, 1, tzinfo=UTC))
    with pytest.raises(PromotionError, match="older than the candidate"):
        promote(registry, "demo", "1.0.1", out, "op")


def test_promote_after_the_candidate_was_edited_is_refused(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path)
    path = registry.root / "demo.v1.0.1.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    future = time.time() - 3600  # keep the file older than the report: only the hash differs
    os.utime(path, (future, future))
    with pytest.raises(PromotionError, match="hash mismatch"):
        promote(registry, "demo", "1.0.1", out, "op")


def test_promoting_the_active_version_is_refused(registry: PromptRegistry, tmp_path: Path) -> None:
    out = _write_report(registry, tmp_path)
    with pytest.raises(PromotionError, match="already the active"):
        promote(registry, "demo", "1.0.0", out, "op")


def test_promote_success_activates_locks_and_records_history(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path)
    check_promotion(registry, "demo", "1.0.1", out)
    entry = promote(registry, "demo", "1.0.1", out, "alice")
    assert entry["action"] == "promote" and entry["from"] == "1.0.0" and entry["to"] == "1.0.1"
    fresh = PromptRegistry(registry.root)
    assert fresh.active("demo") == "1.0.1"
    assert "demo.v1.0.1.md" in fresh.lock()
    last = fresh.history("demo")[-1]
    assert last["operator"] == "alice" and last["report"]
    assert fresh.validate() == []


def test_rollback_reactivates_the_previous_version_and_records_it(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    promote(registry, "demo", "1.0.1", _write_report(registry, tmp_path), "alice")
    entry = rollback(registry, "demo", "bob")
    assert entry["action"] == "rollback" and entry["to"] == "1.0.0"
    assert registry.active("demo") == "1.0.0"
    assert [h["action"] for h in registry.history("demo")] == ["bootstrap", "promote", "rollback"]


def test_rollback_with_nothing_earlier_is_refused(registry: PromptRegistry) -> None:
    with pytest.raises(PromotionError, match="no earlier promoted version"):
        rollback(registry, "demo", "bob")


def test_rollback_refuses_when_the_earlier_file_was_edited(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    promote(registry, "demo", "1.0.1", _write_report(registry, tmp_path), "alice")
    old = registry.root / "demo.v1.0.0.md"
    old.write_text(old.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    with pytest.raises(PromotionError, match="Cannot roll back"):
        rollback(registry, "demo", "bob")


# --- audit phase 6, F2: promotion checks the report instead of trusting it -----------------


def test_promote_refuses_a_report_from_another_golden_set(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path, golden_hash="0" * 64)
    with pytest.raises(PromotionError, match="golden set"):
        promote(registry, "demo", "1.0.1", out, "op")
    assert registry.active("demo") == "1.0.0"


def test_promote_refuses_a_report_without_items_or_metrics(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    out = _write_report(registry, tmp_path, n_items=0, metrics=[])
    with pytest.raises(PromotionError, match="no evaluated items"):
        promote(registry, "demo", "1.0.1", out, "op")
    assert registry.active("demo") == "1.0.0"


def test_promote_refuses_a_hand_written_report_missing_required_conditions(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    forged = [Condition(name="hand_written", passed=True, detail="forged")]
    out = _write_report(registry, tmp_path, conditions=forged)
    with pytest.raises(PromotionError, match="missing required conditions"):
        promote(registry, "demo", "1.0.1", out, "op")
    assert registry.active("demo") == "1.0.0"


def test_promote_does_not_trust_a_stored_verdict_over_a_failing_gated_metric(
    registry: PromptRegistry, tmp_path: Path
) -> None:
    regressed = [
        MetricComparison(
            metric="faithfulness",
            direction="higher",
            a=0.9,
            b=0.5,
            delta=-0.4,
            gated=True,
            status="FAIL",
        )
    ]
    out = _write_report(registry, tmp_path, metrics=regressed)  # promotable=True stored
    with pytest.raises(PromotionError, match="faithfulness"):
        promote(registry, "demo", "1.0.1", out, "op")
    assert registry.active("demo") == "1.0.0"


def test_validate_flags_an_active_version_set_by_hand(registry: PromptRegistry) -> None:
    registry.release("demo", "1.0.1")
    data = registry._registry()
    data["prompts"]["demo"]["active"] = "1.0.1"  # edited without kb prompts promote
    registry.write_registry(data)
    assert any("does not match its history" in p for p in registry.validate())


def test_validate_flags_a_promotion_recorded_without_a_report(registry: PromptRegistry) -> None:
    registry.release("demo", "1.0.1")
    registry.activate("demo", "1.0.1", action="promote", report=None, operator="t")
    assert any("without a comparison report" in p for p in registry.validate())
