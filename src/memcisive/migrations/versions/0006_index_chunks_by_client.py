"""Index memory_chunks by (client_id, embedding_model).

Vector search looks only at the calling client's chunks from the current model.
For a client with few chunks in a large table, reading those rows through this
index and comparing them all is exact and fast. For a client with many, the
HNSW index (0004) is faster. With both, PostgreSQL picks per query.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-13
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX memory_chunks_client_model ON memory_chunks (client_id, embedding_model)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX memory_chunks_client_model")
