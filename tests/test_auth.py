import json
import sqlite3
import stat

import pytest
from fastapi.testclient import TestClient

from mem_ai.auth import ClientStore, get_client_store
from mem_ai.auth.clients import hash_key
from mem_ai.main import create_app, serve


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "auth.db"
    monkeypatch.setenv("MEMAI_AUTH_DB", str(path))
    monkeypatch.setenv("MEMAI_ENV", "development")
    return path


@pytest.fixture
def store(db_path):
    return get_client_store()


@pytest.fixture
def client(store):
    return TestClient(create_app())


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def post(client, key: str):
    return client.post("/addmemory", json={}, headers=auth(key))


# ---- HTTP behaviour --------------------------------------------------------


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_missing_header_is_401(client):
    r = client.post("/addmemory", json={"a": 1})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_wrong_scheme_is_401(client, store):
    key = store.create("agent")
    r = client.post("/addmemory", json={"a": 1}, headers={"Authorization": f"Basic {key}"})
    assert r.status_code == 401


def test_unknown_key_is_401(client, store):
    store.create("agent")
    assert post(client, "memai_not-a-real-key").status_code == 401


def test_each_client_is_identified(client, store, capsys):
    key_a = store.create("agent-a")
    key_b = store.create("agent-b")

    assert client.post("/addmemory", json={"m": 1}, headers=auth(key_a)).status_code == 200
    assert json.loads(capsys.readouterr().out) == {"client_id": "agent-a", "memory": {"m": 1}}

    assert client.post("/addmemory", json={"m": 2}, headers=auth(key_b)).status_code == 200
    assert json.loads(capsys.readouterr().out) == {"client_id": "agent-b", "memory": {"m": 2}}


def test_disabled_client_is_401_others_unaffected(client, store):
    key_a = store.create("agent-a")
    key_b = store.create("agent-b")
    store.set_active("agent-a", False)
    assert post(client, key_a).status_code == 401
    assert post(client, key_b).status_code == 200
    store.set_active("agent-a", True)
    assert post(client, key_a).status_code == 200


def test_missing_scope_is_403(client, store):
    key = store.create("reader", scopes=["memory:read"])
    assert post(client, key).status_code == 403


def test_rotation_keeps_old_key_until_revoked(client, store):
    old = store.create("agent")
    new = store.rotate_key("agent")
    assert post(client, old).status_code == 200
    assert post(client, new).status_code == 200

    assert store.revoke_old_keys("agent") == 1
    assert post(client, old).status_code == 401
    assert post(client, new).status_code == 200
    assert store.revoke_old_keys("agent") == 0  # newest key is never revoked


def test_changes_from_another_process_apply_immediately(client, store, db_path):
    store.create("existing")
    # A separate store instance stands in for the CLI running in another process.
    key = ClientStore(db_path).create("added-later")
    assert post(client, key).status_code == 200


def test_docs_served_in_development(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_docs_hidden_in_production(db_path, monkeypatch):
    monkeypatch.setenv("MEMAI_ENV", "production")
    client = TestClient(create_app())
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_serve_fails_without_active_clients(store):
    with pytest.raises(RuntimeError, match="No active clients"):
        serve()
    store.create("agent")
    store.set_active("agent", False)
    with pytest.raises(RuntimeError, match="No active clients"):
        serve()


# ---- Storage ---------------------------------------------------------------


def test_db_stores_only_hashes_and_is_private(store, db_path):
    key = store.create("agent")
    assert key.encode() not in db_path.read_bytes()
    with sqlite3.connect(db_path) as conn:
        stored = conn.execute("SELECT key_hash FROM api_keys").fetchone()[0]
    assert stored == hash_key(key)
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600


def test_schema_version_is_set(store, db_path):
    store.all()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_newer_schema_is_refused(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema version 99"):
        ClientStore(db_path).all()


def test_last_used_is_recorded(client, store):
    key = store.create("agent")
    assert store.key_summary("agent") == (1, None)
    post(client, key)
    n, last_used = store.key_summary("agent")
    assert n == 1 and last_used is not None


def test_duplicate_and_invalid_input_rejected(store):
    store.create("agent")
    with pytest.raises(ValueError, match="already exists"):
        store.create("agent")
    with pytest.raises(ValueError, match="Client id"):
        store.create("bad id!")
    with pytest.raises(ValueError, match="Invalid scope"):
        store.create("other", scopes=["has space"])
    with pytest.raises(ValueError, match="No client"):
        store.rotate_key("nobody")

