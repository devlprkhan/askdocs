"""create chunks and embeddings tables

Revision ID: 58255b148c13
Revises:
Create Date: 2026-12-29 10:44:02.860748

"""
from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = '58255b148c13'
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            owner TEXT NOT NULL DEFAULT 'default',
            doc TEXT NOT NULL,
            position INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            id UNINDEXED,
            owner UNINDEXED,
            text
        )
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            chunk_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            vector BLOB NOT NULL
        )
        """
    )

def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS embeddings")
    op.execute("DROP TABLE IF EXISTS chunks_fts")
    op.execute("DROP TABLE IF EXISTS chunks")
