"""Migration 0004: chunk embeddings, the embedding job queue and per-client usage.

SQL runs as memcisive's normal (non-superuser) role, so row-level security applies.
"""

import psycopg
import pytest
from alembic import command
from psycopg import errors

from conftest import replace_url
from memcisive import db
from memcisive.memories.store import EMBEDDING_JOBS_CHANNEL, get_memory_store

MODEL = "amazon.titan-embed-text-v2:0"


def as_client(conn: psycopg.Connection, client_id: str) -> None:
    conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))


def vector(*values: float) -> str:
    """A 1024-dimension vector literal starting with the given values."""
    padded = [*values, *[0.0] * (1024 - len(values))]
    return "[" + ",".join(str(v) for v in padded) + "]"


def jobs(conn) -> list[tuple]:
    return conn.execute(
        "SELECT memory_id, client_id, attempts FROM embedding_jobs ORDER BY created_at"
    ).fetchall()


@pytest.fixture
def memories(migrated_database, store):
    store.create("alice")
    store.create("bob")
    return get_memory_store()


@pytest.fixture
def conn(migrated_database):
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        yield conn


# ---- job queue ----------------------------------------------------------------------


def test_creating_a_memory_queues_one_embedding_job(memories, conn):
    memory = memories.create("alice", "the user likes tea").memory
    assert jobs(conn) == [(memory.id, "alice", 0)]


def test_idempotent_replay_queues_no_second_job(memories, conn):
    first = memories.create("alice", "x", idempotency_key="k").memory
    memories.create("alice", "x", idempotency_key="k")
    assert jobs(conn) == [(first.id, "alice", 0)]


def test_failed_create_queues_nothing(memories, conn):
    memories.create("alice", "x", idempotency_key="k")
    with pytest.raises(Exception):
        memories.create("alice", "different", idempotency_key="k")
    assert len(jobs(conn)) == 1


def test_workers_see_every_clients_jobs_without_acting_as_a_client(memories, conn):
    memories.create("alice", "a")
    memories.create("bob", "b")
    # No memcisive.client_id set: memories are hidden, jobs are not.
    assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0
    assert sorted(row[1] for row in jobs(conn)) == ["alice", "bob"]


def test_jobs_hold_no_memory_content(conn):
    columns = {
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'embedding_jobs'"
        )
    }
    assert columns == {"memory_id", "client_id", "attempts", "run_after", "last_error",
                       "created_at"}


def test_deleting_a_memory_or_client_deletes_its_jobs(memories, conn, store):
    kept = memories.create("alice", "keep").memory
    gone = memories.create("alice", "delete me").memory
    memories.create("bob", "bob's")

    memories.delete("alice", gone.id)
    assert [row[0] for row in jobs(conn) if row[1] == "alice"] == [kept.id]

    store.delete("bob")
    assert [row[1] for row in jobs(conn)] == ["alice"]


def test_job_must_belong_to_its_memorys_client(memories, conn):
    memory = memories.create("alice", "a").memory
    conn.execute("DELETE FROM embedding_jobs")
    with pytest.raises(errors.ForeignKeyViolation):
        conn.execute(
            "INSERT INTO embedding_jobs (memory_id, client_id) VALUES (%s, 'bob')", (memory.id,)
        )


def test_create_notifies_waiting_workers_on_commit(memories, migrated_database):
    with psycopg.connect(migrated_database, autocommit=True) as listener:
        listener.execute(f"LISTEN {EMBEDDING_JOBS_CHANNEL}")
        memories.create("alice", "wake up")
        received = list(listener.notifies(timeout=5, stop_after=1))
    assert [n.channel for n in received] == [EMBEDDING_JOBS_CHANNEL]


# ---- embeddings ---------------------------------------------------------------------


def set_embedding(conn, client_id, memory_id, embedding, model=MODEL):
    with conn.transaction():
        as_client(conn, client_id)
        return conn.execute(
            "UPDATE memory_chunks SET embedding = %s, embedding_model = %s "
            "WHERE memory_id = %s",
            (embedding, model, memory_id),
        ).rowcount


def test_chunks_store_1024_dimension_embeddings(memories, conn):
    near = memories.create("alice", "tea").memory
    far = memories.create("alice", "football").memory
    assert set_embedding(conn, "alice", near.id, vector(1.0, 0.1)) == 1
    assert set_embedding(conn, "alice", far.id, vector(0.0, 1.0)) == 1

    with conn.transaction():
        as_client(conn, "alice")
        conn.execute("SET LOCAL enable_seqscan = off")  # make the planner use HNSW,
        conn.execute("SET LOCAL enable_sort = off")  # not another index plus a sort
        rows = conn.execute(
            "SELECT memory_id FROM memory_chunks WHERE client_id = 'alice' "
            "ORDER BY embedding <=> %s::halfvec LIMIT 2",
            (vector(1.0, 0.0),),
        ).fetchall()
        plan = "\n".join(
            row[0]
            for row in conn.execute(
                "EXPLAIN SELECT memory_id FROM memory_chunks "
                "ORDER BY embedding <=> %s::halfvec LIMIT 2",
                (vector(1.0, 0.0),),
            )
        )
    assert [row[0] for row in rows] == [near.id, far.id]
    assert "memory_chunks_embedding" in plan


def test_embedding_needs_its_model_and_the_right_size(memories, conn):
    memory = memories.create("alice", "tea").memory
    with pytest.raises(errors.CheckViolation):
        set_embedding(conn, "alice", memory.id, vector(1.0), model=None)
    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            as_client(conn, "alice")
            conn.execute("UPDATE memory_chunks SET embedding_model = %s", (MODEL,))
    with pytest.raises(errors.DataException):  # wrong dimension count
        set_embedding(conn, "alice", memory.id, "[1,2,3]")


def test_other_clients_cannot_set_embeddings(memories, conn):
    memory = memories.create("alice", "tea").memory
    assert set_embedding(conn, "bob", memory.id, vector(1.0)) == 0


# ---- usage --------------------------------------------------------------------------


def record_usage(conn, client_id, tokens, day="2026-12-13"):
    with conn.transaction():
        as_client(conn, client_id)
        conn.execute(
            """
            INSERT INTO client_usage (client_id, day, operation, model, requests, input_tokens)
            VALUES (%s, %s, 'embed', %s, 1, %s)
            ON CONFLICT (client_id, day, operation, model) DO UPDATE SET
                requests = client_usage.requests + EXCLUDED.requests,
                input_tokens = client_usage.input_tokens + EXCLUDED.input_tokens
            """,
            (client_id, day, MODEL, tokens),
        )


def usage(conn, client_id):
    with conn.transaction():
        as_client(conn, client_id)
        return conn.execute(
            "SELECT client_id, day::text, requests, input_tokens FROM client_usage"
        ).fetchall()


def test_usage_adds_up_per_client_and_day(memories, conn):
    record_usage(conn, "alice", 10)
    record_usage(conn, "alice", 5)
    record_usage(conn, "alice", 7, day="2026-12-14")
    record_usage(conn, "bob", 3)

    assert usage(conn, "alice") == [
        ("alice", "2026-12-13", 2, 15),
        ("alice", "2026-12-14", 1, 7),
    ]
    assert usage(conn, "bob") == [("bob", "2026-12-13", 1, 3)]
    assert conn.execute("SELECT count(*) FROM client_usage").fetchone()[0] == 0  # no client


def test_usage_cannot_be_written_for_another_client(memories, conn):
    with pytest.raises(errors.InsufficientPrivilege):
        with conn.transaction():
            as_client(conn, "bob")
            conn.execute(
                "INSERT INTO client_usage (client_id, day, operation, model) "
                "VALUES ('alice', current_date, 'embed', %s)",
                (MODEL,),
            )


def test_deleting_a_client_deletes_its_usage(memories, conn, store):
    record_usage(conn, "alice", 10)
    store.delete("alice")
    assert usage(conn, "alice") == []


@pytest.mark.parametrize(
    "operation, model, tokens",
    [("Embed", MODEL, 1), ("embed", "", 1), ("embed", MODEL, -1)],
)
def test_invalid_usage_rows_are_rejected(memories, conn, operation, model, tokens):
    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            as_client(conn, "alice")
            conn.execute(
                "INSERT INTO client_usage (client_id, day, operation, model, input_tokens) "
                "VALUES ('alice', current_date, %s, %s, %s)",
                (operation, model, tokens),
            )


# ---- migration ----------------------------------------------------------------------


def test_upgrade_queues_memories_stored_before_it(empty_database, store):
    command.upgrade(db._alembic_config(), "0003")
    db.grant_runtime_access()  # as `db upgrade` does after migrating
    store.create("alice")
    with psycopg.connect(empty_database) as conn:
        as_client(conn, "alice")
        conn.execute(
            "INSERT INTO memories (client_id, content, content_hash, status) VALUES "
            "('alice', 'waiting', sha256('waiting'), 'pending'), "
            "('alice', 'done', sha256('done'), 'ready')"
        )

    db.upgrade()
    with psycopg.connect(empty_database) as conn:
        with conn.transaction():
            as_client(conn, "alice")
            waiting = conn.execute(
                "SELECT m.content FROM embedding_jobs j JOIN memories m ON m.id = j.memory_id"
            ).fetchall()
        # The backfill put FORCE back: memories are hidden again without a client.
        assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0
    assert waiting == [("waiting",)]

    command.downgrade(db._alembic_config(), "0003")
    db.upgrade()
    assert db.current_revision() == db.head_revision()


def test_upgrade_without_pgvector_explains_what_to_do(empty_database, admin_database_url):
    with psycopg.connect(replace_url(admin_database_url, dbname="memcisive_empty"),
                         autocommit=True) as conn:
        conn.execute("DROP EXTENSION vector")
    command.upgrade(db._alembic_config(), "0003")
    db.grant_runtime_access()  # as `db upgrade` does after migrating
    with pytest.raises(RuntimeError, match="CREATE EXTENSION vector"):
        db.upgrade()
    assert db.current_revision() == "0003"
