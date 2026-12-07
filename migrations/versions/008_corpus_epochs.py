"""Per-org corpus epoch for cache correctness, and upload size for quotas (D-152, D-154).

Revision ID: 008_corpus_epochs
Revises: 007_online_eval_prompt_name
Create Date: 2026-12-08 09:00:00.000000

``corpus_epochs`` holds one counter per org. It is bumped inside the same transaction as every
change that can alter what a user may see or read, and the answer cache key carries it, so a
cached answer from before the change can never be served. A missing row means epoch 0. The table
gets row level security and the client-role revoke like every other application table (004).

``documents.size_bytes`` records the uploaded file size so the per-org upload quota can be
enforced from the database. It is nullable: rows written earlier count as 0.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "008_corpus_epochs"
down_revision: str | None = "007_online_eval_prompt_name"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REVOKE_TABLE = """
DO $$
DECLARE
    client_role text;
BEGIN
    FOREACH client_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = client_role) THEN
            EXECUTE format('REVOKE ALL ON TABLE public.corpus_epochs FROM %I', client_role);
        END IF;
    END LOOP;
END
$$;
"""


def upgrade() -> None:
    """Create the table, enable RLS and revoke client-role access."""
    op.create_table(
        "corpus_epochs",
        sa.Column("org_id", sa.Uuid(), primary_key=True),
        sa.Column("epoch", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.add_column("documents", sa.Column("size_bytes", sa.BigInteger(), nullable=True))
    op.execute("ALTER TABLE public.corpus_epochs ENABLE ROW LEVEL SECURITY;")
    op.execute("REVOKE ALL ON TABLE public.corpus_epochs FROM PUBLIC;")
    op.execute(_REVOKE_TABLE)


def downgrade() -> None:
    """Drop the table and the size column."""
    op.drop_column("documents", "size_bytes")
    op.drop_table("corpus_epochs")
