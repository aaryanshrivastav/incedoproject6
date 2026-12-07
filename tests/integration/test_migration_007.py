"""P6-F6 (D-144): migration 007 backfills ``prompt_name`` and downgrades cleanly."""

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from kb.config import get_settings

_INSERT_OLD = (
    "INSERT INTO online_eval_scores (request_id, hub_id, metric, status, prompt_version) "
    "VALUES ('req-old', gen_random_uuid(), 'faithfulness', 'ok', '2.2.0')"
)


def _columns(engine) -> set[str]:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'online_eval_scores'"
            )
        )
        return {r[0] for r in rows}


@pytest.mark.integration
def test_007_backfills_existing_rows_with_answer_and_downgrades_cleanly() -> None:
    cfg = Config("alembic.ini")
    engine = create_engine(get_settings().DATABASE_URL)
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "006_online_eval_scores")
        assert "prompt_name" not in _columns(engine)

        with engine.begin() as conn:
            conn.execute(text("TRUNCATE online_eval_scores"))
            conn.execute(text(_INSERT_OLD))

        command.upgrade(cfg, "head")
        assert "prompt_name" in _columns(engine)
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT prompt_name FROM online_eval_scores WHERE request_id = 'req-old'")
            ).scalar_one()
            nullable = conn.execute(
                text(
                    "SELECT is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'online_eval_scores' AND column_name = 'prompt_name'"
                )
            ).scalar_one()
        assert row == "answer" and nullable == "NO"

        command.downgrade(cfg, "006_online_eval_scores")
        assert "prompt_name" not in _columns(engine)
        command.upgrade(cfg, "head")
    finally:
        engine.dispose()
