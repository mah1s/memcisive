"""API keys, the token exchange, and calling the API with tokens."""

import json
import sqlite3
import stat

import jwt
import pytest
from conftest import add_memory, bearer, get_token
from fastapi.testclient import TestClient

from mem_ai.auth import ClientStore
from mem_ai.auth.clients import hash_key
from mem_ai.main import create_app, serve

# ---- public endpoints ---------------------------------------------------------


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_docs_served_in_development(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_docs_hidden_in_production(monkeypatch):
    monkeypatch.setenv("MEMAI_ENV", "production")
    client = TestClient(create_app())
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# ---- POST /auth/token -----------------------------------------------------------


def test_token_exchange(client, store):
    key = store.create("agent")
    r = client.post("/v1/auth/token", headers=bearer(key))
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "Bearer"
    assert body["expires_in"] == 900  # default: 15 minutes
    assert body["scope"] == "memory:read memory:write"
    assert r.headers["cache-control"] == "no-store"

    claims = jwt.decode(body["access_token"], options={"verify_signature": False})
    assert claims["sub"] == "agent"
    assert claims["iss"] == "memai" and claims["aud"] == "memai-api"
    assert claims["exp"] - claims["iat"] == 900
    assert claims["kh"] == hash_key(key)[:16]
    assert key not in body["access_token"]


def test_token_ttl_is_configurable(client, store, monkeypatch):
    monkeypatch.setenv("MEMAI_TOKEN_TTL", "120")
    key = store.create("agent")
    assert client.post("/v1/auth/token", headers=bearer(key)).json()["expires_in"] == 120


def test_token_endpoint_rejects_bad_keys(client, store):
    store.create("agent")
    assert client.post("/v1/auth/token").status_code == 401
    assert client.post("/v1/auth/token", headers=bearer("memai_not-a-key")).status_code == 401
    assert client.post("/v1/auth/token", headers=bearer("not-even-a-key")).status_code == 401


def test_token_endpoint_does_not_accept_tokens(client, store):
    token = get_token(client, store.create("agent"))
    assert client.post("/v1/auth/token", headers=bearer(token)).status_code == 401


def test_disabled_client_or_revoked_key_gets_no_token(client, store):
    old = store.create("agent")
    new = store.rotate_key("agent")
    store.revoke_old_keys("agent")
    assert client.post("/v1/auth/token", headers=bearer(old)).status_code == 401
    assert client.post("/v1/auth/token", headers=bearer(new)).status_code == 200

    store.set_active("agent", False)
    assert client.post("/v1/auth/token", headers=bearer(new)).status_code == 401


def test_scope_can_be_narrowed_not_widened(client, store):
    key = store.create("agent")
    read_only = get_token(client, key, scope="memory:read")
    assert add_memory(client, read_only).status_code == 403

    r = client.post("/v1/auth/token", headers=bearer(key), json={"scope": "memory:read admin"})
    assert r.status_code == 400
    body = r.json()
    assert body["error"] == "invalid_scope"
    assert body["details"] == {"unavailable_scopes": ["admin"]}

    reader_key = store.create("reader", scopes=["memory:read"])
    r = client.post("/v1/auth/token", headers=bearer(reader_key), json={"scope": "memory:write"})
    assert r.status_code == 400


# ---- calling the API with tokens -------------------------------------------------


def test_token_grants_access_and_identifies_client(client, store, capsys):
    token = get_token(client, store.create("agent-a"))
    r = add_memory(client, token, {"content": "likes tea", "metadata": {"source": "chat"}})
    assert r.status_code == 201
    memory = r.json()
    assert memory["client_id"] == "agent-a"
    assert memory["content"] == "likes tea"
    assert memory["metadata"] == {"source": "chat"}
    assert memory["id"] and memory["created_at"]
    assert json.loads(capsys.readouterr().out) == memory  # printed to stdout as well


def test_api_key_is_rejected_on_api_endpoints(client, store):
    key = store.create("agent")
    r = add_memory(client, key)
    assert r.status_code == 401
    assert r.json()["error"] == "invalid_token"
    assert "/v1/auth/token" in r.json()["error_description"]


def test_missing_or_non_bearer_credentials_are_401(client):
    r = client.post("/v1/addmemory", json={})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    r = client.post("/v1/addmemory", json={}, headers={"Authorization": "Basic abc"})
    assert r.status_code == 401


def test_client_without_write_scope_is_403(client, store):
    token = get_token(client, store.create("reader", scopes=["memory:read"]))
    r = add_memory(client, token)
    assert r.status_code == 403
    assert 'error="insufficient_scope"' in r.headers["www-authenticate"]


# ---- revocation: stateless (default) vs strict --------------------------------------


def test_stateless_mode_tokens_survive_revocation_until_expiry(client, store):
    key = store.create("agent")
    token = get_token(client, key)
    store.set_active("agent", False)
    assert add_memory(client, token).status_code == 201  # by design, until it expires


def test_strict_mode_rejects_tokens_of_disabled_clients(client, store, monkeypatch):
    monkeypatch.setenv("MEMAI_TOKEN_STRICT", "true")
    token = get_token(client, store.create("agent"))
    assert add_memory(client, token).status_code == 201
    store.set_active("agent", False)
    assert add_memory(client, token).status_code == 401
    store.set_active("agent", True)
    assert add_memory(client, token).status_code == 201


def test_strict_mode_rejects_tokens_of_revoked_keys(client, store, monkeypatch):
    monkeypatch.setenv("MEMAI_TOKEN_STRICT", "true")
    old_token = get_token(client, store.create("agent"))
    new_token = get_token(client, store.rotate_key("agent"))
    store.revoke_old_keys("agent")
    assert add_memory(client, old_token).status_code == 401
    assert add_memory(client, new_token).status_code == 201


def test_changes_from_another_process_apply_immediately(client, store, db_path):
    store.create("existing")
    # A separate store instance stands in for the CLI running in another process.
    key = ClientStore(db_path).create("added-later")
    assert add_memory(client, get_token(client, key)).status_code == 201


# ---- startup ---------------------------------------------------------------------


def test_serve_fails_without_active_clients(store):
    with pytest.raises(RuntimeError, match="No active clients"):
        serve()
    store.create("agent")
    store.set_active("agent", False)
    with pytest.raises(RuntimeError, match="No active clients"):
        serve()


def test_serve_fails_without_signing_key(store, monkeypatch):
    store.create("agent")
    monkeypatch.delenv("MEMAI_SIGNING_KEY")
    with pytest.raises(RuntimeError, match="No signing key configured"):
        serve()


# ---- storage ---------------------------------------------------------------------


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
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_database_from_auth0_version_is_cleaned_up(db_path):
    from mem_ai.auth import clients as clients_module

    # A version-2 database as written by the removed Auth0 integration.
    with sqlite3.connect(db_path) as conn:
        clients_module._run_script(conn, clients_module._SCHEMA_V1)
        conn.execute("CREATE TABLE denied_jwt_clients (id TEXT PRIMARY KEY)")
        conn.execute(
            "INSERT INTO clients VALUES ('old', 'memory:write', 1, '2026-12-01T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO api_keys (key_hash, client_id, created_at) VALUES (?, 'old', ?)",
            (hash_key("memai_old"), "2026-12-01T00:00:00+00:00"),
        )
        conn.execute("PRAGMA user_version = 2")
    store = ClientStore(db_path)
    assert store.authenticate("memai_old").id == "old"  # existing keys survive
    with sqlite3.connect(db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "denied_jwt_clients" not in tables


def test_newer_schema_is_refused(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema version 99"):
        ClientStore(db_path).all()


def test_last_used_is_recorded_on_token_exchange(client, store):
    key = store.create("agent")
    assert store.key_summary("agent") == (1, None)
    get_token(client, key)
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
