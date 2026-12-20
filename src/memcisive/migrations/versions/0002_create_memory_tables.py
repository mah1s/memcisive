"""Create memories and memory_chunks tables, isolated per client by row-level security.

Memories are immutable (no editing): a change is a delete plus a new memory, so
chunks (and, later, embeddings) never go stale. Deletes are permanent.

Row-level security (RLS): every row is visible only while the transaction has
set memcisive.client_id to the row's client, with

    SELECT set_config('memcisive.client_id', '<client id>', true)   -- true: this transaction only

Without it, queries see no rows and inserts fail. FORCE applies the policy to
the table owner (memcisive's role) too. Superusers and BYPASSRLS roles skip RLS,
which is why memcisive refuses them outside development (db.check_role).

Note for later migrations that must touch all clients' rows (backfills): run
ALTER TABLE ... NO FORCE ROW LEVEL SECURITY first and FORCE again at the end,
inside the same migration (one transaction).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-13
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

# The client the current transaction acts for; '' (the value after a
# transaction-local set_config ends) and unset both mean "no client".
_CURRENT_CLIENT = "NULLIF(current_setting('memcisive.client_id', true), '')"


def _isolate_by_client(table: str) -> None:
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY {table}_client_isolation ON {table}
            USING (client_id = {_CURRENT_CLIENT})
            WITH CHECK (client_id = {_CURRENT_CLIENT})
        """
    )


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE memories (
            id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            client_id        text NOT NULL REFERENCES clients (id) ON DELETE CASCADE,
            content          text NOT NULL
                             CHECK (char_length(content) BETWEEN 1 AND 100000),
            metadata         jsonb NOT NULL DEFAULT '{}'
                             CHECK (jsonb_typeof(metadata) = 'object'),
            -- SHA-256 of the UTF-8 content. Lets the embedding pipeline (Phase 3) reuse
            -- vectors for identical text. Computed by MemoryStore: Postgres can't
            -- generate it, since text-to-bytes functions aren't immutable.
            content_hash     bytea NOT NULL CHECK (length(content_hash) = 32),
            -- Embedding progress: pending until the worker (Phase 3) embeds the chunks.
            status           text NOT NULL DEFAULT 'pending'
                             CHECK (status IN ('pending', 'ready', 'failed')),
            -- Client-supplied Idempotency-Key header, so retried creates aren't duplicated.
            idempotency_key  text CHECK (char_length(idempotency_key) BETWEEN 1 AND 255),
            created_at       timestamptz NOT NULL DEFAULT now(),
            updated_at       timestamptz NOT NULL DEFAULT now(),  -- status changes only
            -- Target of memory_chunks' foreign key, which keeps chunk.client_id
            -- equal to its memory's client_id.
            UNIQUE (id, client_id)
        )
        """
    )
    # Listing a client's memories newest first; id breaks ties for stable paging.
    # Also serves the clients -> memories cascade.
    op.execute(
        "CREATE INDEX memories_client_created ON memories (client_id, created_at DESC, id DESC)"
    )
    # Metadata filters are JSON containment (metadata @> '{"source": "chat"}');
    # jsonb_path_ops supports exactly that, with a smaller index than the default.
    op.execute("CREATE INDEX memories_metadata ON memories USING gin (metadata jsonb_path_ops)")
    # Idempotency keys are unique per client; two clients may use the same key.
    op.execute(
        "CREATE UNIQUE INDEX memories_client_idempotency_key ON memories "
        "(client_id, idempotency_key) WHERE idempotency_key IS NOT NULL"
    )

    op.execute(
        """
        CREATE TABLE memory_chunks (
            memory_id    uuid NOT NULL,
            chunk_index  integer NOT NULL CHECK (chunk_index >= 0),
            -- Copied from the memory so searches filter by client without a join.
            client_id    text NOT NULL,
            content      text NOT NULL CHECK (content <> ''),
            -- Keyword search, for English memories: 'english' stems words
            -- (memories -> memori, matching memory) and drops stop words (the, is).
            -- Queries must use the same configuration: to_tsquery('english', ...).
            search_tsv   tsvector NOT NULL
                         GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            PRIMARY KEY (memory_id, chunk_index),
            FOREIGN KEY (memory_id, client_id)
                REFERENCES memories (id, client_id) ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE INDEX memory_chunks_search ON memory_chunks USING gin (search_tsv)")

    _isolate_by_client("memories")
    _isolate_by_client("memory_chunks")


def downgrade() -> None:
    op.execute("DROP TABLE memory_chunks")
    op.execute("DROP TABLE memories")
