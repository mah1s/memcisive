"""Add chunk embeddings, the embedding job queue and per-client usage.

- memory_chunks.embedding: Amazon Titan Text Embeddings V2 vectors, 1024
  dimensions, normalized. Stored as halfvec (16-bit floats): half the size of
  vector, with no measurable loss in search quality. embedding_model records
  which model made each vector, so a model change can find what to re-embed.
- embedding_jobs: one row per memory waiting to be embedded. Workers claim
  jobs with FOR UPDATE SKIP LOCKED. It holds ids and error text only, no
  memory content, so it has no row-level security: workers must see every
  client's jobs, then act as the job's client to read the memory itself.
- client_usage: Bedrock calls and tokens per client, per UTC day, operation and
  model. Isolated per client like memories.

pgvector must already be installed in the database by a superuser (memcisive's
role can't create it; see docs/guide.md: Database roles).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-13
"""

from alembic import op
from sqlalchemy import text

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_CURRENT_CLIENT = "NULLIF(current_setting('memcisive.client_id', true), '')"


def _require_pgvector() -> None:
    installed = op.get_bind().execute(
        text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
    ).scalar()
    if not installed:
        raise RuntimeError(
            "The pgvector extension is not installed in this database. A superuser must "
            "run: CREATE EXTENSION vector;  (see docs/guide.md: Database roles)"
        )


def upgrade() -> None:
    _require_pgvector()

    op.execute(
        """
        ALTER TABLE memory_chunks
            ADD COLUMN embedding        halfvec(1024),
            ADD COLUMN embedding_model  text,
            ADD CONSTRAINT memory_chunks_embedding_has_model
                CHECK ((embedding IS NULL) = (embedding_model IS NULL))
        """
    )
    # Approximate nearest-neighbour search by cosine distance (Phase 4).
    op.execute(
        "CREATE INDEX memory_chunks_embedding ON memory_chunks "
        "USING hnsw (embedding halfvec_cosine_ops)"
    )

    op.execute(
        """
        CREATE TABLE embedding_jobs (
            memory_id   uuid PRIMARY KEY,
            client_id   text NOT NULL,
            attempts    integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            -- When the job may next be claimed. Claiming moves it forward by the
            -- lease time, so a crashed worker's job becomes due again by itself.
            -- 'infinity' marks a job that failed for good (kept for its error).
            run_after   timestamptz NOT NULL DEFAULT now(),
            last_error  text CHECK (char_length(last_error) <= 1000),
            created_at  timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (memory_id, client_id)
                REFERENCES memories (id, client_id) ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE INDEX embedding_jobs_due ON embedding_jobs (run_after)")

    op.execute(
        """
        CREATE TABLE client_usage (
            client_id      text NOT NULL REFERENCES clients (id) ON DELETE CASCADE,
            day            date NOT NULL,  -- UTC
            operation      text NOT NULL CHECK (operation ~ '^[a-z_]{1,32}$'),
            model          text NOT NULL CHECK (char_length(model) BETWEEN 1 AND 200),
            requests       bigint NOT NULL DEFAULT 0 CHECK (requests >= 0),
            input_tokens   bigint NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
            output_tokens  bigint NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
            PRIMARY KEY (client_id, day, operation, model)
        )
        """
    )
    op.execute("ALTER TABLE client_usage ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE client_usage FORCE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY client_usage_client_isolation ON client_usage
            USING (client_id = {_CURRENT_CLIENT})
            WITH CHECK (client_id = {_CURRENT_CLIENT})
        """
    )

    # Memories stored before this migration still need embedding. Jobs have no
    # row-level security, but memories do: read them with FORCE lifted, as the
    # 0002 notes describe, inside this migration's transaction.
    op.execute("ALTER TABLE memories NO FORCE ROW LEVEL SECURITY")
    op.execute(
        "INSERT INTO embedding_jobs (memory_id, client_id, run_after) "
        "SELECT id, client_id, created_at FROM memories WHERE status = 'pending'"
    )
    op.execute("ALTER TABLE memories FORCE ROW LEVEL SECURITY")


def downgrade() -> None:
    op.execute("DROP TABLE client_usage")
    op.execute("DROP TABLE embedding_jobs")
    op.execute("DROP INDEX memory_chunks_embedding")
    op.execute(
        "ALTER TABLE memory_chunks DROP CONSTRAINT memory_chunks_embedding_has_model, "
        "DROP COLUMN embedding_model, DROP COLUMN embedding"
    )
