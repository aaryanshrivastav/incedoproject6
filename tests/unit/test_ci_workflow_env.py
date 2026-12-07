"""The unit job has no services but Settings still needs these variables (7.1)."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
REQUIRED = ("DATABASE_URL", "REDIS_URL", "JWT_SECRET", "EMBEDDING_DIM", "DEFAULT_ORG_ID")


def test_the_unit_job_sets_every_setting_that_has_no_default() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    env = jobs["unit"]["env"]
    missing = [name for name in REQUIRED if not str(env.get(name, "")).strip()]
    assert not missing, f"the unit job env lacks {missing}: Settings refuses to load without them"
