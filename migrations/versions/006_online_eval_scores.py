"""Add ``online_eval_scores``: faithfulness scores of sampled live answers (D-136).

Revision ID: 006_online_eval_scores
Revises: 005_users_and_partial_pages
Create Date: 2026-12-07 12:00:00.000000

The table holds scores only: a request ID, the message and hub IDs, the metric, a score, a status
and the judge and prompt versions. It never holds question, answer or chunk text. RLS is enabled
and the client roles are revoked, like every other table (migration 004).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "006_online_eval_scores"
down_revision: str | None = "005_users_and_partial_pages"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REVOKE_TABLE = """
DO $$
DECLARE
    client_role text;
BEGIN
    FOREACH client_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = client_role) THEN
            EXECUTE format('REVOKE ALL ON TABLE public.online_eval_scores FROM %I', client_role);
        END IF;
    END LOOP;
END
$$;
"""


def upgrade() -> None:
    """Create the table, its indexes, RLS and the client-role revoke."""
    op.create_table(
        "online_eval_scores",
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), primary_key=True),
        sa.Column("request_id", sa.String(length=128), nullable=False),
        sa.Column(
            "message_id",
            sa.Uuid(),
            sa.ForeignKey("messages.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("hub_id", sa.Uuid(), nullable=False),
        sa.Column("metric", sa.String(length=64), nullable=False),
        sa.Column("score", sa.Numeric(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("judge_model", sa.String(length=128), nullable=True),
        sa.Column("judge_prompt_version", sa.String(length=32), nullable=True),
        sa.Column("prompt_version", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('ok', 'judge_failure', 'skipped')", name="ck_online_eval_scores_status"
        ),
        sa.UniqueConstraint("request_id", "metric", name="uq_online_eval_scores_request_metric"),
    )
    op.create_index("ix_online_eval_scores_created_at", "online_eval_scores", ["created_at"])
    op.create_index(
        "ix_online_eval_scores_prompt_version",
        "online_eval_scores",
        ["prompt_version", "created_at"],
    )
    op.execute("ALTER TABLE public.online_eval_scores ENABLE ROW LEVEL SECURITY;")
    op.execute("REVOKE ALL ON TABLE public.online_eval_scores FROM PUBLIC;")
    op.execute(_REVOKE_TABLE)


def downgrade() -> None:
    """Drop the table."""
    op.drop_index("ix_online_eval_scores_prompt_version", table_name="online_eval_scores")
    op.drop_index("ix_online_eval_scores_created_at", table_name="online_eval_scores")
    op.drop_table("online_eval_scores")
