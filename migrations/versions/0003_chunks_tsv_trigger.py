"""auto-populate chunks.tsv via trigger

Migration 0001 created chunks.tsv as a tsvector column with a GIN index, but nothing
ever wrote to it. This migration adds a trigger that fills tsv from chunks.text on
INSERT/UPDATE, and backfills existing rows.

Revision ID: 0003
Revises: 0002
Create Date: 2026-04-28
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("""
        CREATE OR REPLACE FUNCTION chunks_tsv_trigger() RETURNS trigger AS $$
        BEGIN
          NEW.tsv := to_tsvector('russian', COALESCE(NEW.text, ''));
          RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
    """)
    op.execute("""
        CREATE TRIGGER chunks_tsv_update
          BEFORE INSERT OR UPDATE OF text ON chunks
          FOR EACH ROW EXECUTE FUNCTION chunks_tsv_trigger();
    """)
    # Backfill rows already inserted before this migration.
    op.execute("UPDATE chunks SET tsv = to_tsvector('russian', text) WHERE tsv IS NULL")


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS chunks_tsv_update ON chunks")
    op.execute("DROP FUNCTION IF EXISTS chunks_tsv_trigger()")
