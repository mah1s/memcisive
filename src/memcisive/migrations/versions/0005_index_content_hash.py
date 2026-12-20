"""Index memories by (client_id, content_hash).

The embedding worker looks up the client's other memories with identical text
to reuse their vectors instead of calling Bedrock again. Reuse never crosses
clients, which the index's leading client_id column matches.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-13
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX memories_client_content_hash ON memories (client_id, content_hash)")


def downgrade() -> None:
    op.execute("DROP INDEX memories_client_content_hash")
