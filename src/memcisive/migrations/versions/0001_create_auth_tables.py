"""Create clients and api_keys tables.

Revision ID: 0001
Revises:
Create Date: 2026-12-12
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE clients (
            id          text PRIMARY KEY,
            scopes      text[] NOT NULL,
            active      boolean NOT NULL DEFAULT true,
            created_at  timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE api_keys (
            id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- also creation order
            key_hash     text NOT NULL UNIQUE,                             -- SHA-256 hex of the key
            client_id    text NOT NULL REFERENCES clients (id) ON DELETE CASCADE,
            created_at   timestamptz NOT NULL DEFAULT now(),
            last_used_at timestamptz,
            revoked_at   timestamptz                                       -- NULL while valid
        )
        """
    )
    op.execute("CREATE INDEX api_keys_client_id ON api_keys (client_id)")


def downgrade() -> None:
    op.execute("DROP TABLE api_keys")
    op.execute("DROP TABLE clients")
