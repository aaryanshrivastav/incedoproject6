"""Add conversation title/updated_at, message meta, feedback user_id, and indexes.

Revision ID: 003_query_conversations_feedback
Revises: 002_secure_alembic_version
Create Date: 2026-11-30 14:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "003_query_conversations_feedback"
down_revision: str | None = "002_secure_alembic_version"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply Phase 4.3 schema additions for conversations, messages, and feedback."""
    op.add_column("conversations", sa.Column("title", sa.Text(), nullable=True))
    op.add_column(
        "conversations",
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_conversations_hub_user_updated",
        "conversations",
        ["hub_id", "user_id", sa.text("updated_at DESC")],
    )

    op.add_column(
        "messages",
        sa.Column(
            "meta",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_messages_conversation_created",
        "messages",
        ["conversation_id", "created_at"],
    )

    op.add_column("feedback", sa.Column("user_id", sa.String(length=255), nullable=False))
    op.create_unique_constraint(
        "uq_feedback_message_user",
        "feedback",
        ["message_id", "user_id"],
    )


def downgrade() -> None:
    """Revert Phase 4.3 schema additions."""
    op.drop_constraint("uq_feedback_message_user", "feedback", type_="unique")
    op.drop_column("feedback", "user_id")

    op.drop_index("ix_messages_conversation_created", table_name="messages")
    op.drop_column("messages", "meta")

    op.drop_index("ix_conversations_hub_user_updated", table_name="conversations")
    op.drop_column("conversations", "updated_at")
    op.drop_column("conversations", "title")
