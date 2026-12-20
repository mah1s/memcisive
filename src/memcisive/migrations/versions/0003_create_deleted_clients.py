"""Remember deleted client ids, so they are never reused.

Access tokens identify their client by id only ("sub"), and in stateless mode
they are accepted until they expire without a database lookup. If a deleted
client's id were given to a new client, the old client's unexpired tokens would
work for the new one. Deleted ids are therefore kept here and refused forever
by `memcisive create-client`. Only the id and time are kept, not the client's data.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-13
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE deleted_clients (
            id          text PRIMARY KEY,
            deleted_at  timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE deleted_clients")
