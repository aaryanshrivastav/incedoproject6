"""Key online evaluation scores by prompt name as well as version (P6-F6, D-144).

Revision ID: 007_online_eval_prompt_name
Revises: 006_online_eval_scores
Create Date: 2026-12-07 18:00:00.000000

Two prompts can share a version string, so ``prompt_version`` alone merged them in
``kb online-eval report --by-prompt``. Every row written before this migration came from the
answer prompt, so existing rows are backfilled with ``'answer'``. The column then becomes
NOT NULL: the evaluator always writes it. The downgrade drops the column.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "007_online_eval_prompt_name"
down_revision: str | None = "006_online_eval_scores"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add ``prompt_name``, backfill it with 'answer', then make it required."""
    op.add_column("online_eval_scores", sa.Column("prompt_name", sa.String(64), nullable=True))
    op.execute("UPDATE online_eval_scores SET prompt_name = 'answer' WHERE prompt_name IS NULL")
    op.alter_column("online_eval_scores", "prompt_name", nullable=False)
    op.drop_index("ix_online_eval_scores_prompt_version", table_name="online_eval_scores")
    op.create_index(
        "ix_online_eval_scores_prompt",
        "online_eval_scores",
        ["prompt_name", "prompt_version", "created_at"],
    )


def downgrade() -> None:
    """Drop ``prompt_name`` and restore the version-only index."""
    op.drop_index("ix_online_eval_scores_prompt", table_name="online_eval_scores")
    op.create_index(
        "ix_online_eval_scores_prompt_version",
        "online_eval_scores",
        ["prompt_version", "created_at"],
    )
    op.drop_column("online_eval_scores", "prompt_name")
