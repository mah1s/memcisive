"""PostgreSQL storage: migrations, key storage, concurrency and outages."""

import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from conftest import add_memory, bearer, get_token
from fastapi.testclient import TestClient

from memcisive import db
from memcisive.auth.clients import hash_key
from memcisive.main import check_startup, create_app


# ---- migrations -------------------------------------------------------------------


def test_test_database_is_at_head():
    assert db.current_revision() == db.head_revision()
    db.check_schema()


def test_unmigrated_database_is_detected_and_upgradable(empty_database, store):
    assert db.current_revision() is None
    with pytest.raises(RuntimeError, match="never migrated"):
        db.check_schema()
    with pytest.raises(RuntimeError, match="memcisive db upgrade"):
        check_startup()

    db.upgrade()
    db.check_schema()
    store.create("agent")
    db.upgrade()  # running it again is a no-op
    assert [c.id for c in store.all()] == ["agent"]


# ---- database role ----------------------------------------------------------------


def test_memcisive_connects_as_a_normal_role(monkeypatch, store):
    role = db.current_role()
    assert not role.superuser and not role.bypass_rls
    assert db.role_problem(role) is None
    monkeypatch.setenv("MEMCISIVE_ENV", "production")
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "api-server-key")  # search needs it in production
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", "anthropic-key")  # and condensing
    store.create("agent")
    check_startup()  # no error


@pytest.mark.parametrize("env", ["production", "staging"])
def test_superuser_is_refused_outside_development(admin_database_url, monkeypatch, env):
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", admin_database_url)
    monkeypatch.setenv("MEMCISIVE_ENV", env)
    with pytest.raises(RuntimeError, match="which is a superuser"):
        check_startup()


def test_superuser_only_warns_in_development(admin_database_url, monkeypatch, caplog, store):
    store.create("agent")
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", admin_database_url)
    check_startup()  # MEMCISIVE_ENV=development: starts anyway
    assert "which is a superuser" in caplog.text
    assert "MEMCISIVE_ENV=development" in caplog.text


def test_bypass_rls_role_is_a_problem():
    problem = db.role_problem(db.RoleInfo("app", superuser=False, bypass_rls=True))
    assert problem and "bypass row-level security" in problem


def test_database_url_validation(monkeypatch):
    monkeypatch.delenv("MEMCISIVE_DATABASE_URL")
    with pytest.raises(RuntimeError, match="MEMCISIVE_DATABASE_URL is not set"):
        db.get_pool()
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", "mysql://nope")
    with pytest.raises(RuntimeError, match="must start with postgresql://"):
        db.get_pool()


def test_database_url_from_file(migrated_database, monkeypatch, tmp_path, store):
    path = tmp_path / "db-url"
    path.write_text(migrated_database + "\n")
    monkeypatch.delenv("MEMCISIVE_DATABASE_URL")
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL_FILE", str(path))
    store.create("agent")
    assert store.get("agent").id == "agent"


@pytest.mark.parametrize("value", ["0", "101", "many"])
def test_invalid_pool_size(monkeypatch, value):
    monkeypatch.setenv("MEMCISIVE_DB_POOL_SIZE", value)
    with pytest.raises(RuntimeError, match="MEMCISIVE_DB_POOL_SIZE"):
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


def test_deleted_client_ids_are_never_reused(store, migrated_database):
    store.create("agent")
    store.delete("agent")
    with pytest.raises(ValueError, match="can't be reused"):
        store.create("agent")
    assert store.all() == []
    with psycopg.connect(migrated_database) as conn:
        assert conn.execute("SELECT id FROM deleted_clients").fetchall() == [("agent",)]
    store.create("agent-2")  # other ids are unaffected


# ---- concurrency (several servers / CLI runs at once) ---------------------------------


def test_create_during_a_delete_of_the_same_id_is_refused(store, migrated_database):
    """A create that races a delete waits for it, then sees the id is retired."""
    store.create("agent")
    with psycopg.connect(migrated_database) as deleting:
        # A delete in progress: same statements as ClientStore.delete, not yet committed.
        deleting.execute("INSERT INTO deleted_clients (id) VALUES ('agent')")
        deleting.execute("DELETE FROM clients WHERE id = 'agent'")
        with ThreadPoolExecutor(max_workers=1) as pool:
            creating = pool.submit(store.create, "agent")  # blocks on the uncommitted delete
            time.sleep(0.5)
            assert not creating.done()
            deleting.commit()
            with pytest.raises(ValueError, match="can't be reused"):
                creating.result(timeout=10)
    assert store.all() == []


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
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", "postgresql://memcisive:memcisive@127.0.0.1:1/memcisive")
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
    r = client.post("/v1/auth/token", headers=bearer("memcisive_whatever"))
    assert r.status_code == 503
    assert r.json()["error"] == "service_unavailable"
    assert r.headers["retry-after"] == "5"


def test_tokens_are_verified_while_database_is_down(client, store, monkeypatch):
    """Stateless mode: verifying a token needs no database, only storing the memory does."""
    token = get_token(client, store.create("agent"))
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", "postgresql://memcisive:memcisive@127.0.0.1:1/memcisive")
    monkeypatch.setattr(db, "POOL_TIMEOUT_SECONDS", 1)
    # A bad token is still rejected as such (401, not 503)...
    assert add_memory(client, token + "x").status_code == 401
    # ...and a good one gets past authentication, then 503 because storage is down.
    r = add_memory(client, token)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
