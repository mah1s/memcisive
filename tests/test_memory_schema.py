"""Migration 0002: memories and memory_chunks, isolated per client by row-level security.

These tests use SQL directly, connected as memcisive's normal (non-superuser) role,
so row-level security applies exactly as in production.
"""

import hashlib

import psycopg
import pytest
from alembic import command
from psycopg import errors
from psycopg.types.json import Jsonb

from memcisive import db


def sha256(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


def as_client(conn: psycopg.Connection, client_id: str) -> None:
    """Act for one client until the end of the current transaction."""
    conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))


def add(conn, client_id: str, content: str = "hello", metadata=None, key=None) -> str:
    """Insert a memory with one chunk, as client_id, in the current transaction."""
    as_client(conn, client_id)
    memory_id = conn.execute(
        "INSERT INTO memories (client_id, content_hash, content, metadata, idempotency_key) "
        "VALUES (%s, %s, %s, %s, %s) RETURNING id",
        (client_id, sha256(content), content, Jsonb(metadata or {}), key),
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO memory_chunks (memory_id, chunk_index, client_id, content) "
        "VALUES (%s, 0, %s, %s)",
        (memory_id, client_id, content),
    )
    return memory_id


def insert_row(conn, client_id: str, **columns) -> None:
    """Insert one memories row as given: a valid row unless columns override it."""
    row = {"client_id": client_id, "content": "x", "content_hash": sha256("x"), **columns}
    placeholders = ", ".join(["%s"] * len(row))
    conn.execute(
        f"INSERT INTO memories ({', '.join(row)}) VALUES ({placeholders})", list(row.values())
    )


def count(conn, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


@pytest.fixture
def conn(migrated_database, store):
    store.create("alice")
    store.create("bob")
    with psycopg.connect(migrated_database) as conn:
        yield conn


# ---- row-level security ----------------------------------------------------------


def test_each_client_sees_only_its_own_rows(conn):
    with conn.transaction():
        add(conn, "alice", "alice's memory")
    with conn.transaction():
        add(conn, "bob", "bob's memory")

    for client_id in ("alice", "bob"):
        with conn.transaction():
            as_client(conn, client_id)
            rows = conn.execute("SELECT client_id FROM memories").fetchall()
            chunks = conn.execute("SELECT client_id FROM memory_chunks").fetchall()
            assert rows == chunks == [(client_id,)]


def test_without_a_client_nothing_is_visible(conn):
    with conn.transaction():
        add(conn, "alice")
    # The setting was transaction-local: a new transaction acts for nobody.
    assert count(conn, "memories") == 0
    assert count(conn, "memory_chunks") == 0
    conn.execute("SELECT set_config('memcisive.client_id', '', false)")
    assert count(conn, "memories") == 0


def test_without_a_client_inserts_fail(conn):
    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        insert_row(conn, "alice")


def test_a_client_cannot_write_rows_for_another(conn):
    with conn.transaction():
        bob_memory = add(conn, "bob")

    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        with conn.transaction():
            as_client(conn, "alice")
            insert_row(conn, "bob")

    with conn.transaction():
        as_client(conn, "alice")
        # Bob's rows are invisible to Alice, so these change nothing.
        assert conn.execute("DELETE FROM memories WHERE id = %s", (bob_memory,)).rowcount == 0
        assert conn.execute(
            "UPDATE memories SET status = 'ready' WHERE id = %s", (bob_memory,)
        ).rowcount == 0
        # Moving her own memory to Bob is rejected too.
        alice_memory = add(conn, "alice")
    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        with conn.transaction():
            as_client(conn, "alice")
            conn.execute(
                "UPDATE memories SET client_id = 'bob' WHERE id = %s", (alice_memory,)
            )


def test_chunk_client_must_match_its_memory(conn):
    with conn.transaction():
        alice_memory = add(conn, "alice")
    # Even acting as bob (so RLS allows a bob row), the chunk can't point at alice's memory.
    with pytest.raises(errors.ForeignKeyViolation):
        with conn.transaction():
            as_client(conn, "bob")
            conn.execute(
                "INSERT INTO memory_chunks (memory_id, chunk_index, client_id, content) "
                "VALUES (%s, 1, 'bob', 'x')",
                (alice_memory,),
            )


# ---- deletes ----------------------------------------------------------------------


def test_deleting_a_memory_deletes_its_chunks(conn):
    with conn.transaction():
        memory_id = add(conn, "alice")
        add(conn, "alice", "another")
        assert conn.execute("DELETE FROM memories WHERE id = %s", (memory_id,)).rowcount == 1
        assert count(conn, "memories") == count(conn, "memory_chunks") == 1


def test_deleting_a_client_deletes_its_memories(conn, store):
    with conn.transaction():
        add(conn, "alice")
    with conn.transaction():
        add(conn, "bob")
    # The cascade from clients (no RLS) reaches memories regardless of memcisive.client_id.
    conn.execute("DELETE FROM clients WHERE id = 'alice'")
    conn.commit()
    with conn.transaction():
        as_client(conn, "alice")
        assert count(conn, "memories") == count(conn, "memory_chunks") == 0
    with conn.transaction():
        as_client(conn, "bob")
        assert count(conn, "memories") == count(conn, "memory_chunks") == 1


# ---- columns and constraints --------------------------------------------------------


def test_defaults_and_content_hash(conn):
    with conn.transaction():
        memory_id = add(conn, "alice", "Hello Memory world")
        status, metadata, content_hash, created, updated = conn.execute(
            "SELECT status, metadata, content_hash, created_at, updated_at FROM memories "
            "WHERE id = %s",
            (memory_id,),
        ).fetchone()
        assert status == "pending" and metadata == {}
        assert created.tzinfo is not None and created == updated
        assert content_hash == sha256("Hello Memory world")


@pytest.mark.parametrize(
    "query, matches",
    [
        ("memory", True),
        ("memories", True),  # same stem
        ("remembered", True),  # remember
        ("running", True),  # run
        ("the", False),  # stop word: not indexed
        ("bicycle", False),
    ],
)
def test_keyword_search_uses_english_stemming(conn, query, matches):
    with conn.transaction():
        add(conn, "alice", "The agent remembered our memories while it was run daily.")
        found = conn.execute(
            "SELECT count(*) FROM memory_chunks "
            "WHERE search_tsv @@ websearch_to_tsquery('english', %s)",
            (query,),
        ).fetchone()[0]
        assert found == (1 if matches else 0)


@pytest.mark.parametrize(
    "override",
    [
        {"content": ""},
        {"content": "x" * 100_001},
        {"metadata": Jsonb([1, 2])},
        {"status": "done"},
        {"idempotency_key": ""},
        {"content_hash": b"\x00"},
    ],
    ids=["empty-content", "content-too-long", "metadata-not-object", "bad-status", "empty-key",
         "hash-not-32-bytes"],
)
def test_invalid_rows_are_rejected(conn, override):
    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            as_client(conn, "alice")
            insert_row(conn, "alice", **override)


def test_idempotency_keys_are_unique_per_client(conn):
    with conn.transaction():
        add(conn, "alice", key="k1")
        add(conn, "alice")  # no key: any number allowed
        add(conn, "alice")
    with conn.transaction():
        add(conn, "bob", key="k1")  # same key, other client: fine
    with pytest.raises(errors.UniqueViolation):
        with conn.transaction():
            add(conn, "alice", key="k1")


def test_metadata_containment_filter(conn):
    with conn.transaction():
        add(conn, "alice", "a", {"source": "chat", "tags": ["x", "y"]})
        add(conn, "alice", "b", {"source": "email"})
        rows = conn.execute(
            "SELECT content FROM memories WHERE metadata @> %s", (Jsonb({"source": "chat"}),)
        ).fetchall()
        assert rows == [("a",)]
        rows = conn.execute(
            "SELECT content FROM memories WHERE metadata @> %s", (Jsonb({"tags": ["y"]}),)
        ).fetchall()
        assert rows == [("a",)]


# ---- migration ----------------------------------------------------------------------


def test_upgrade_from_0001_keeps_clients(empty_database, store):
    command.upgrade(db._alembic_config(), "0001")
    db.grant_runtime_access()  # as `db upgrade` does after migrating
    # A client created by the 0001-era code (today's create() needs later tables).
    with psycopg.connect(empty_database) as conn:
        conn.execute("INSERT INTO clients (id, scopes) VALUES ('existing', '{memory:read}')")
    db.upgrade()
    assert db.current_revision() == db.head_revision()
    assert [c.id for c in store.all()] == ["existing"]

    command.downgrade(db._alembic_config(), "0001")  # later migrations can be rolled back
    assert [c.id for c in store.all()] == ["existing"]
    db.upgrade()
