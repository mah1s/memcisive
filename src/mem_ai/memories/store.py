"""MemoryStore: reads and writes memories for the API.

(The embedding worker's writes, vectors and status, are in jobs.py.)

Every method takes the client it acts for and runs in one transaction that
first sets memai.client_id, so PostgreSQL's row-level security (migration
0002) limits it to that client's rows. The WHERE client_id = ... conditions
below are the first line of defence; row-level security is the backstop if
one is ever missed.
"""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg import Connection, errors
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from mem_ai.db import get_pool
from mem_ai.memories.chunking import chunk_text
from mem_ai.memories.models import Memory

_COLUMNS = "id, client_id, content, metadata, status, created_at"

# NOTIFY channel that tells `memai worker` new embedding jobs are waiting.
EMBEDDING_JOBS_CHANNEL = "memai_embedding_jobs"


class IdempotencyConflict(Exception):
    """The idempotency key was already used for a different memory."""


class UnknownClient(Exception):
    """The client no longer exists (deleted while one of its tokens is still valid)."""


@dataclass(frozen=True)
class CreateResult:
    memory: Memory
    created: bool  # False: an earlier request with the same idempotency key created it


@dataclass(frozen=True)
class Position:
    """Where a page of the newest-first list ends; the next page starts after it."""

    created_at: datetime
    id: UUID


@dataclass(frozen=True)
class Page:
    memories: list[Memory]
    next: Position | None  # None: this is the last page


def content_hash(content: str) -> bytes:
    return hashlib.sha256(content.encode()).digest()


class MemoryStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @contextmanager
    def _as_client(self, client_id: str) -> Iterator[Connection]:
        """A connection in a transaction that acts for client_id only.

        Commits when the block succeeds and rolls back if it raises. The setting
        is transaction-local, so it never leaks to the pooled connection's next user.
        """
        with self._pool.connection() as conn:
            conn.execute("SELECT set_config('memai.client_id', %s, true)", (client_id,))
            yield conn

    @staticmethod
    def _memories(conn: Connection):
        return conn.cursor(row_factory=class_row(Memory))

    # ---- writing --------------------------------------------------------

    def create(
        self,
        client_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> CreateResult:
        """Store a memory and its chunks, atomically.

        With an idempotency_key, repeating the same request returns the memory the
        first one created (created=False); reusing the key for different content or
        metadata raises IdempotencyConflict. Keys are scoped to the client.
        """
        metadata = metadata or {}
        chunks = chunk_text(content)
        if not chunks:
            raise ValueError("content must not be blank")

        with self._as_client(client_id) as conn:
            try:
                memory = self._memories(conn).execute(
                    f"""
                    INSERT INTO memories
                        (client_id, content, metadata, content_hash, idempotency_key)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (client_id, idempotency_key) WHERE idempotency_key IS NOT NULL
                    DO NOTHING
                    RETURNING {_COLUMNS}
                    """,
                    (client_id, content, Jsonb(metadata), content_hash(content), idempotency_key),
                ).fetchone()
            except errors.ForeignKeyViolation:
                raise UnknownClient(client_id) from None

            if memory is None:  # the key was used before (possibly by a concurrent request)
                existing = self._memories(conn).execute(
                    f"SELECT {_COLUMNS} FROM memories "
                    "WHERE client_id = %s AND idempotency_key = %s",
                    (client_id, idempotency_key),
                ).fetchone()
                if existing is None:  # deleted since; the key may not be reused
                    raise IdempotencyConflict(
                        "This idempotency key was used for a memory that has been deleted."
                    )
                if existing.content != content or existing.metadata != metadata:
                    raise IdempotencyConflict(
                        "This idempotency key was already used for a different memory."
                    )
                return CreateResult(existing, created=False)

            conn.cursor().executemany(
                "INSERT INTO memory_chunks (memory_id, chunk_index, client_id, content) "
                "VALUES (%s, %s, %s, %s)",
                [(memory.id, i, client_id, chunk) for i, chunk in enumerate(chunks)],
            )
            # Queue the chunks for embedding and wake a waiting worker. Both take
            # effect only if this transaction commits.
            conn.execute(
                "INSERT INTO embedding_jobs (memory_id, client_id) VALUES (%s, %s)",
                (memory.id, client_id),
            )
            conn.execute("SELECT pg_notify(%s, '')", (EMBEDDING_JOBS_CHANNEL,))
        return CreateResult(memory, created=True)

    def delete(self, client_id: str, memory_id: UUID) -> bool:
        """Permanently delete a memory and its chunks. False if the client has no such memory."""
        with self._as_client(client_id) as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE client_id = %s AND id = %s", (client_id, memory_id)
            )
            return cur.rowcount == 1

    # ---- reading --------------------------------------------------------

    def get(self, client_id: str, memory_id: UUID) -> Memory | None:
        """The client's memory with this id, or None (also for other clients' memories)."""
        with self._as_client(client_id) as conn:
            return self._memories(conn).execute(
                f"SELECT {_COLUMNS} FROM memories WHERE client_id = %s AND id = %s",
                (client_id, memory_id),
            ).fetchone()

    def list(
        self,
        client_id: str,
        limit: int,
        after: Position | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Page:
        """The client's memories, newest first, `limit` at a time.

        Paging is by position (keyset), not offset: pages stay consistent while
        memories are added or deleted, and late pages are as fast as early ones.
        `metadata` keeps only memories whose metadata contains it (JSON containment):
        {"source": "chat"} matches {"source": "chat", "session": "abc"}.
        """
        conditions = ["client_id = %s"]
        params: list[Any] = [client_id]
        if after is not None:
            conditions.append("(created_at, id) < (%s, %s)")
            params += [after.created_at, after.id]
        if metadata:
            conditions.append("metadata @> %s")
            params.append(Jsonb(metadata))

        with self._as_client(client_id) as conn:
            rows = self._memories(conn).execute(
                f"SELECT {_COLUMNS} FROM memories WHERE {' AND '.join(conditions)} "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                [*params, limit + 1],  # one extra row tells whether there is a next page
            ).fetchall()

        memories = rows[:limit]
        has_more = len(rows) > limit
        last = memories[-1] if memories else None
        return Page(memories, Position(last.created_at, last.id) if has_more and last else None)

    def chunks(self, client_id: str, memory_id: UUID) -> list[str]:
        """The memory's chunks, in order (for tests and diagnostics)."""
        with self._as_client(client_id) as conn:
            rows = conn.execute(
                "SELECT content FROM memory_chunks WHERE client_id = %s AND memory_id = %s "
                "ORDER BY chunk_index",
                (client_id, memory_id),
            ).fetchall()
        return [row[0] for row in rows]


def get_memory_store() -> MemoryStore:
    """Return a store backed by the configured database's connection pool."""
    return MemoryStore(get_pool())
