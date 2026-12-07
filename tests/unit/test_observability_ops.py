"""6.1: the dashboard and alert definitions only use metrics the code exposes (E6.4, E6.5)."""

import json
import re
from pathlib import Path

import yaml

from kb.observability.metrics import Metrics

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "ops" / "prometheus" / "rules.yml"
DASHBOARD = ROOT / "ops" / "grafana" / "kb-dashboard.json"
RUNBOOK = ROOT / "docs" / "RUNBOOK-observability.md"
_FUNCS = {
    "sum",
    "rate",
    "increase",
    "histogram_quantile",
    "clamp_min",
    "by",
    "and",
    "or",
    "le",
    "avg",
}


def _exposed() -> set[str]:
    m = Metrics(routes=set(), models=set(), prompt_versions=set())
    names: set[str] = set()
    for family in m.registry.collect():
        base = family.name
        names.add(base)
        for suffix in ("_total", "_bucket", "_sum", "_count"):
            names.add(base + suffix)
    return names


def _metric_names(expr: str) -> set[str]:
    return set(re.findall(r"\b(kb_[a-z0-9_]+|kb:[a-z0-9_:]+)", expr))


def _rules() -> list[dict[str, object]]:
    doc = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    return [r for g in doc["groups"] for r in g["rules"]]


def test_alert_rules_have_required_fields_and_unique_names() -> None:
    alerts = [r for r in _rules() if "alert" in r]
    assert len(alerts) >= 7
    names = [str(r["alert"]) for r in alerts]
    assert len(names) == len(set(names))
    for r in alerts:
        assert r.get("expr") and "for" in r
        assert r["labels"]["severity"] in {"warning", "critical"}  # type: ignore[index]
        ann = r["annotations"]  # type: ignore[index]
        assert ann["summary"] and ann["runbook"]


def test_every_alert_has_a_runbook_section() -> None:
    text = RUNBOOK.read_text(encoding="utf-8").lower()
    for r in _rules():
        if "alert" in r:
            assert f"## {str(r['alert']).lower()}" in text, r["alert"]


def test_rules_and_dashboard_use_only_metrics_the_code_exposes() -> None:
    exposed = _exposed()
    recorded = {str(r["record"]) for r in _rules() if "record" in r}
    used: set[str] = set()
    for r in _rules():
        used |= _metric_names(str(r["expr"]))
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    for panel in dash["panels"]:
        for t in panel["targets"]:
            used |= _metric_names(t["expr"])
    unknown = {n for n in used if n not in exposed and n not in recorded}
    assert unknown == set()


def test_dashboard_panels_have_titles_and_the_provisioned_datasource() -> None:
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    assert dash["uid"] == "kb-overview" and len(dash["panels"]) >= 10
    for panel in dash["panels"]:
        assert panel["title"] and panel["targets"]
        assert panel["datasource"]["uid"] == "kb-prometheus"


def test_cost_per_answer_is_recorded_and_shown_on_the_dashboard() -> None:
    """F7 (audit phase 6): cost per answer divides priced cost by all answers; a panel shows it."""
    rule = next(r for r in _rules() if r.get("record") == "kb:llm_cost_usd_per_answer:1h")
    expr = str(rule["expr"])
    assert "kb_llm_cost_usd_total" in expr and "kb_answers_total" in expr
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    assert "kb:llm_cost_usd_per_answer:1h" in exprs
