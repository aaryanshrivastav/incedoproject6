"""Add the users bookkeeping table, partial-ingest page counts and safer default privileges.

Revision ID: 005_users_and_partial_pages
Revises: 004_enable_rls_public_tables
Create Date: 2026-12-04 09:00:00.000000

* ``users`` records who has signed in and whether they are an anonymous guest, so the guest
  purge deletes only orgs that really belong to guests (audit H1). It is bookkeeping only:
  identity, org and tags still come from the JWT (I1). No email is stored. RLS is enabled and
  the client roles are revoked, like every other table (migration 004).
* ``documents.pages_total`` / ``pages_ingested`` record a partial PDF ingest (audit M6).
  Both are nullable; NULL means unknown, so existing rows need no backfill.
* Default privileges: Supabase grants ``anon`` and ``authenticated`` access to every new table
  by default. This revokes that for the migrating role's future tables in ``public`` so a
  forgotten per-table REVOKE can no longer expose data (audit L8). Role-guarded, so it also
  runs on a plain Postgres.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "005_users_and_partial_pages"
down_revision: str | None = "004_enable_rls_public_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REVOKE_DEFAULTS = """
DO $$
DECLARE
    client_role text;
BEGIN
    FOREACH client_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = client_role) THEN
            EXECUTE format(
                'ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM %I',
                client_role
            );
        END IF;
    END LOOP;
END
$$;
"""

_REVOKE_TABLE = """
DO $$
DECLARE
    client_role text;
BEGIN
    FOREACH client_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = client_role) THEN
            EXECUTE format('REVOKE ALL ON TABLE public.users FROM %I', client_role);
        END IF;
    END LOOP;
END
$$;
"""


def upgrade() -> None:
    """Create ``users``, add the page-count columns and revoke default client privileges."""
    op.execute(_REVOKE_DEFAULTS)

    op.create_table(
        "users",
        sa.Column("user_id", sa.String(length=255), primary_key=True),
        sa.Column("org_id", sa.Uuid(), nullable=False),
        sa.Column("is_guest", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_sign_in_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_users_org_id", "users", ["org_id"])
    op.execute("ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;")
    op.execute("REVOKE ALL ON TABLE public.users FROM PUBLIC;")
    op.execute(_REVOKE_TABLE)

    op.add_column("documents", sa.Column("pages_total", sa.Integer(), nullable=True))
    op.add_column("documents", sa.Column("pages_ingested", sa.Integer(), nullable=True))


def downgrade() -> None:
    """Drop what upgrade added. Default privileges are not re-granted (the old state leaked)."""
    op.drop_column("documents", "pages_ingested")
    op.drop_column("documents", "pages_total")
    op.drop_index("ix_users_org_id", table_name="users")
    op.drop_table("users")
