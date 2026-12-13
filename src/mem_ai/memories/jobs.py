"""EmbeddingJobs: the queue of memories waiting to be embedded (SQL only).

The queue table, embedding_jobs, has no row-level security (it holds ids and
error text only), so claiming sees every client's jobs. Everything that touches
a memory, its chunks or usage runs as the job's client, like MemoryStore, so
row-level security still applies to those.

Claiming is a lease: it moves run_after forward by LEASE and counts an attempt,
then commits at once, so no transaction stays open while Bedrock is called. A
worker that crashes simply lets the lease run out; the job becomes due again.
Each claim increments `attempts`, which doubles as a fencing token: results are
only written if the job still has the attempt number the worker claimed, so a
worker whose lease ran out (and whose job someone else took) changes nothing.
"""

import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from psycopg import Connection, errors
from psycopg_pool import ConnectionPool

from mem_ai.embeddings import Embedding

LEASE = timedelta(minutes=15)
MAX_ATTEMPTS = 5
# Retry delays after attempts 1-4: about 30 s, 2 min, 8 min, 32 min (capped at 1 h).
FIRST_RETRY_DELAY = timedelta(seconds=30)
MAX_RETRY_DELAY = timedelta(hours=1)
MAX_ERROR_LENGTH = 1000


@dataclass(frozen=True)
class Job:
    memory_id: UUID
    client_id: str
    attempt: int  # this claim's attempt number (fencing token)


@dataclass(frozen=True)
class Chunk:
    index: int
    content: str


@dataclass(frozen=True)
class Usage:
    model: str
    requests: int
    input_tokens: int


def retry_delay(attempt: int) -> timedelta:
    """Delay before retrying after failed attempt number `attempt` (1-based), with ±20% jitter."""
    base = min(FIRST_RETRY_DELAY * 4 ** (attempt - 1), MAX_RETRY_DELAY)
    return base * random.uniform(0.8, 1.2)


class EmbeddingJobs:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @contextmanager
    def _as_client(self, client_id: str) -> Iterator[Connection]:
        with self._pool.connection() as conn:
            conn.execute("SELECT set_config('memai.client_id', %s, true)", (client_id,))
            yield conn

    # ---- claiming -------------------------------------------------------

    def claim(self, limit: int) -> list[Job]:
        """Lease up to `limit` due jobs, oldest first. Jobs other workers hold are skipped."""
        if limit < 1:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                UPDATE embedding_jobs
                SET attempts = attempts + 1, run_after = now() + %s
                WHERE memory_id IN (
                    SELECT memory_id FROM embedding_jobs
                    WHERE run_after <= now()
                    ORDER BY run_after
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                )
                RETURNING memory_id, client_id, attempts
                """,
                (LEASE, limit),
            ).fetchall()
        return [Job(*row) for row in rows]

    def seconds_until_next_due(self) -> float | None:
        """Seconds until the earliest waiting job is due (0 if one is due now); None if none."""
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT extract(epoch FROM min(run_after) - now()) FROM embedding_jobs "
                "WHERE run_after < 'infinity'"
            ).fetchone()
        return None if row[0] is None else max(0.0, float(row[0]))

    def chunks(self, job: Job) -> list[Chunk]:
        """The memory's chunks, in order; empty if the memory has been deleted."""
        with self._as_client(job.client_id) as conn:
            rows = conn.execute(
                "SELECT chunk_index, content FROM memory_chunks "
                "WHERE client_id = %s AND memory_id = %s ORDER BY chunk_index",
                (job.client_id, job.memory_id),
            ).fetchall()
        return [Chunk(*row) for row in rows]

    # ---- finishing ------------------------------------------------------
    # Each runs as the job's client in one transaction and also records the
    # usage of the Bedrock calls made, which were billed whatever the outcome.

    def complete(
        self, job: Job, model: str, embeddings: Sequence[tuple[Chunk, Embedding]]
    ) -> bool:
        """Store the vectors and mark the memory ready. False if the lease was lost."""

        def write(conn: Connection) -> bool:
            if not self._take_job(conn, job):
                return False  # another worker owns the job now; it will store its own result
            conn.cursor().executemany(
                "UPDATE memory_chunks SET embedding = %s::halfvec, embedding_model = %s "
                "WHERE client_id = %s AND memory_id = %s AND chunk_index = %s",
                [
                    (_halfvec(e.vector), model, job.client_id, job.memory_id, chunk.index)
                    for chunk, e in embeddings
                ],
            )
            conn.execute(
                "UPDATE memories SET status = 'ready', updated_at = now() "
                "WHERE client_id = %s AND id = %s",
                (job.client_id, job.memory_id),
            )
            return True

        return self._finish(job, usage_of(model, embeddings), write)

    def retry_later(
        self, job: Job, error: str, delay: timedelta, usage: Usage | None = None,
        count_attempt: bool = True,
    ) -> bool:
        """Make the job due again after `delay`. count_attempt=False gives the attempt back
        (for failures that aren't the memory's fault, such as an expired API key)."""

        def write(conn: Connection) -> bool:
            return conn.execute(
                "UPDATE embedding_jobs SET run_after = now() + %s, last_error = %s, "
                "attempts = attempts - %s WHERE memory_id = %s AND attempts = %s",
                (delay, _truncate(error), 0 if count_attempt else 1, job.memory_id, job.attempt),
            ).rowcount == 1

        return self._finish(job, usage, write)

    def fail(self, job: Job, error: str, usage: Usage | None = None) -> bool:
        """Give up: mark the memory failed. The job is kept (never due) with its error."""

        def write(conn: Connection) -> bool:
            kept = conn.execute(
                "UPDATE embedding_jobs SET run_after = 'infinity', last_error = %s "
                "WHERE memory_id = %s AND attempts = %s",
                (_truncate(error), job.memory_id, job.attempt),
            ).rowcount == 1
            if kept:
                conn.execute(
                    "UPDATE memories SET status = 'failed', updated_at = now() "
                    "WHERE client_id = %s AND id = %s",
                    (job.client_id, job.memory_id),
                )
            return kept

        return self._finish(job, usage, write)

    def _finish(self, job: Job, usage: Usage | None, write) -> bool:
        try:
            with self._as_client(job.client_id) as conn:
                done = write(conn)
                if usage and usage.requests:
                    _record_usage(conn, job.client_id, "embed", usage)
                return done
        except errors.ForeignKeyViolation:
            return False  # the client was deleted meanwhile, with its memories and usage

    @staticmethod
    def _take_job(conn: Connection, job: Job) -> bool:
        """Delete the job if this worker still holds it (locks it until commit)."""
        return conn.execute(
            "DELETE FROM embedding_jobs WHERE memory_id = %s AND attempts = %s",
            (job.memory_id, job.attempt),
        ).rowcount == 1


def _record_usage(conn: Connection, client_id: str, operation: str, usage: Usage) -> None:
    conn.execute(
        """
        INSERT INTO client_usage (client_id, day, operation, model, requests, input_tokens)
        VALUES (%s, (now() AT TIME ZONE 'utc')::date, %s, %s, %s, %s)
        ON CONFLICT (client_id, day, operation, model) DO UPDATE SET
            requests = client_usage.requests + EXCLUDED.requests,
            input_tokens = client_usage.input_tokens + EXCLUDED.input_tokens
        """,
        (client_id, operation, usage.model, usage.requests, usage.input_tokens),
    )


def usage_of(model: str, embeddings: Sequence[tuple[Chunk, Embedding]]) -> Usage:
    return Usage(model, len(embeddings), sum(e.input_tokens for _, e in embeddings))


def _halfvec(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def _truncate(error: str) -> str:
    return error[:MAX_ERROR_LENGTH]
