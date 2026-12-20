"""Create client_limits: per-client overrides of rate limits, and monthly quotas.

One optional row per client (`memcisive set-limits`). A missing row or a NULL column
means the default: the server's rate limit (MEMCISIVE_RATE_LIMIT,
MEMCISIVE_CONTEXT_RATE_LIMIT) and no quota. A rate of 0 means no rate limit for this
client. Deleted with the client.

No row-level security: like clients and api_keys, it is read by the API server
for any caller and written only by the CLI.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-19
"""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE client_limits (
            client_id                    text PRIMARY KEY REFERENCES clients (id) ON DELETE CASCADE,
            requests_per_minute          integer CHECK (requests_per_minute >= 0),
            context_requests_per_minute  integer CHECK (context_requests_per_minute >= 0),
            max_memories                 bigint CHECK (max_memories > 0),
            embed_tokens_per_month       bigint CHECK (embed_tokens_per_month > 0),
            condense_tokens_per_month    bigint CHECK (condense_tokens_per_month > 0),
            updated_at                   timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE client_limits")
