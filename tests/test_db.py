"""PostgreSQL storage: migrations, key storage, concurrency and outages."""

from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from conftest import add_memory, bearer, get_token
from fastapi.testclient import TestClient

from mem_ai import db
from mem_ai.auth.clients import hash_key
from mem_ai.main import check_startup, create_app


def _other_database_url(url: str, name: str) -> str:
    return url.rsplit("/", 1)[0] + f"/{name}"


@pytest.fixture
def empty_database(migrated_database, monkeypatch):
    """A brand-new, never-migrated database on the same server."""
    name = "memai_empty"
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {name}")
    url = _other_database_url(migrated_database, name)
    monkeypatch.setenv("MEMAI_DATABASE_URL", url)
    yield url
    db.close_pools()
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


# ---- migrations -------------------------------------------------------------------


def test_test_database_is_at_head():
    assert db.current_revision() == db.head_revision()
    db.check_schema()


def test_unmigrated_database_is_detected_and_upgradable(empty_database, store):
    assert db.current_revision() is None
    with pytest.raises(RuntimeError, match="never migrated"):
        db.check_schema()
    with pytest.raises(RuntimeError, match="memai db upgrade"):
        check_startup()

    db.upgrade()
    db.check_schema()
    store.create("agent")
    db.upgrade()  # running it again is a no-op
    assert [c.id for c in store.all()] == ["agent"]


def test_database_url_validation(monkeypatch):
    monkeypatch.delenv("MEMAI_DATABASE_URL")
    with pytest.raises(RuntimeError, match="MEMAI_DATABASE_URL is not set"):
        db.get_pool()
    monkeypatch.setenv("MEMAI_DATABASE_URL", "mysql://nope")
    with pytest.raises(RuntimeError, match="must start with postgresql://"):
        db.get_pool()


def test_database_url_from_file(migrated_database, monkeypatch, tmp_path, store):
    path = tmp_path / "db-url"
    path.write_text(migrated_database + "\n")
    monkeypatch.delenv("MEMAI_DATABASE_URL")
    monkeypatch.setenv("MEMAI_DATABASE_URL_FILE", str(path))
    store.create("agent")
    assert store.get("agent").id == "agent"


@pytest.mark.parametrize("value", ["0", "101", "many"])
def test_invalid_pool_size(monkeypatch, value):
    monkeypatch.setenv("MEMAI_DB_POOL_SIZE", value)
    with pytest.raises(RuntimeError, match="MEMAI_DB_POOL_SIZE"):
        db.get_pool()


# ---- what is stored -------------------------------------------------------------------


def test_only_key_hashes_are_stored(store, migrated_database):
    key = store.create("agent")
    with psycopg.connect(migrated_database) as conn:
        rows = conn.execute("SELECT key_hash FROM api_keys").fetchall()
        dump = str(conn.execute("SELECT * FROM api_keys").fetchall())
    assert rows == [(hash_key(key),)]
    assert key not in dump


def test_client_fields_round_trip(store):
    store.create("agent", scopes=["memory:read"])
    client = store.get("agent")
    assert client.scopes == ["memory:read"]
    assert client.active is True
    assert client.created_at and client.created_at.endswith("+00:00")


def test_last_used_is_throttled(store, migrated_database):
    key = store.create("agent")
    store.authenticate(key)
    with psycopg.connect(migrated_database) as conn:
        first = conn.execute("SELECT last_used_at FROM api_keys").fetchone()[0]
    store.authenticate(key)  # within 60s: not written again
    with psycopg.connect(migrated_database) as conn:
        assert conn.execute("SELECT last_used_at FROM api_keys").fetchone()[0] == first


def test_deleting_a_client_deletes_its_keys(store, migrated_database):
    store.create("agent")
    store.rotate_key("agent")
    with psycopg.connect(migrated_database) as conn:
        conn.execute("DELETE FROM clients WHERE id = 'agent'")
        assert conn.execute("SELECT count(*) FROM api_keys").fetchone()[0] == 0


# ---- concurrency (several servers / CLI runs at once) ---------------------------------


def test_parallel_creates_all_succeed(store):
    with ThreadPoolExecutor(max_workers=8) as pool:
        keys = list(pool.map(lambda i: store.create(f"agent-{i}"), range(20)))
    assert len({*keys}) == 20
    assert len(store.all()) == 20


def test_parallel_duplicate_create_succeeds_exactly_once(store):
    def attempt(_):
        try:
            store.create("same-id")
            return "created"
        except ValueError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))
    assert results.count("created") == 1
    assert results.count("duplicate") == 7


def test_parallel_rotation_and_revocation_leave_exactly_one_valid_key(store):
    store.create("agent")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: store.rotate_key("agent"), range(10)))
        list(pool.map(lambda _: store.revoke_old_keys("agent"), range(5)))
    assert store.key_summary("agent")[0] == 1


# ---- database outages ------------------------------------------------------------------


@pytest.fixture
def unreachable_database(monkeypatch):
    # Port 1 on localhost: connection refused immediately.
    monkeypatch.setenv("MEMAI_DATABASE_URL", "postgresql://memai:memai@127.0.0.1:1/memai")
    monkeypatch.setattr(db, "POOL_TIMEOUT_SECONDS", 1)


def test_ready_reports_database_state(client, unreachable_database):
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["error"] == "service_unavailable"
    assert client.get("/health").status_code == 200  # liveness doesn't depend on the database


def test_ready_ok_when_database_is_up(client):
    assert client.get("/ready").json() == {"status": "ready"}


def test_requests_get_503_when_database_is_down(store, unreachable_database):
    client = TestClient(create_app())
    r = client.post("/v1/auth/token", headers=bearer("memai_whatever"))
    assert r.status_code == 503
    assert r.json()["error"] == "service_unavailable"
    assert r.headers["retry-after"] == "5"


def test_tokens_keep_working_while_database_is_down(client, store, monkeypatch):
    """Stateless mode: verifying a token needs no database."""
    token = get_token(client, store.create("agent"))
    monkeypatch.setenv("MEMAI_DATABASE_URL", "postgresql://memai:memai@127.0.0.1:1/memai")
    assert add_memory(client, token).status_code == 201
