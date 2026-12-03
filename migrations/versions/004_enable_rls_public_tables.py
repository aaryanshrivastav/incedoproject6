"""Enable row level security on every application table and revoke client-role access.

Revision ID: 004_enable_rls_public_tables
Revises: 003_query_conversations_feedback
Create Date: 2026-12-03 09:00:00.000000

Supabase exposes the ``public`` schema through its Data API, and its default privileges grant
the ``anon`` and ``authenticated`` roles full access to new tables. Without row level security
anyone holding the public anon key could read or delete every chunk and conversation,
bypassing JWT, hub and ACL checks (audit C1).

This migration does what 002 did for ``alembic_version`` on the seven application tables:
it enables RLS (with no policies, so client roles see nothing) and revokes their privileges.
The application connects as the table owner, which is not subject to RLS, so it is unaffected.
RLS is deliberately not FORCEd, because that would lock out the owner too.

The revoke is skipped for roles that do not exist (a plain Postgres has no ``anon``), so the
migration also runs on the local test database and in CI.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "004_enable_rls_public_tables"
down_revision: str | None = "003_query_conversations_feedback"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = (
    "hubs",
    "documents",
    "hub_documents",
    "chunks",
    "conversations",
    "messages",
    "feedback",
)

# Roles Supabase gives to API clients. REVOKE names them, so only those that exist.
_REVOKE_TEMPLATE = """
DO $$
DECLARE
    client_role text;
BEGIN
    FOREACH client_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = client_role) THEN
            EXECUTE format('REVOKE ALL ON TABLE public.%I FROM %I', '{table}', client_role);
        END IF;
    END LOOP;
END
$$;
"""


def upgrade() -> None:
    """Enable RLS on the application tables and revoke anon/authenticated privileges."""
    for table in TABLES:
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"REVOKE ALL ON TABLE public.{table} FROM PUBLIC;")
        op.execute(_REVOKE_TEMPLATE.format(table=table))


def downgrade() -> None:
    """Disable RLS again. Revoked privileges are not restored (the old state was insecure)."""
    for table in TABLES:
        op.execute(f"ALTER TABLE public.{table} DISABLE ROW LEVEL SECURITY;")
