"""API keys, the token exchange, and calling the API with tokens."""

import json
import logging

import jwt
import pytest
from conftest import add_memory, bearer, get_token
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from memcisive.auth import ClientStore
from memcisive.auth.clients import hash_key
from memcisive.main import check_startup, create_app, serve

# ---- public endpoints ---------------------------------------------------------


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_docs_served_in_development(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_docs_hidden_in_production(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_ENV", "production")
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
    assert claims["iss"] == "memcisive" and claims["aud"] == "memcisive-api"
    assert claims["exp"] - claims["iat"] == 900
    assert claims["kh"] == hash_key(key)[:16]
    assert key not in body["access_token"]


def test_token_ttl_is_configurable(client, store, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_TOKEN_TTL", "120")
    key = store.create("agent")
    assert client.post("/v1/auth/token", headers=bearer(key)).json()["expires_in"] == 120


def test_token_endpoint_rejects_bad_keys(client, store):
    store.create("agent")
    assert client.post("/v1/auth/token").status_code == 401
    assert client.post("/v1/auth/token", headers=bearer("memcisive_not-a-key")).status_code == 401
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


def test_token_grants_access_and_identifies_client(client, store):
    token = get_token(client, store.create("agent-a"))
    r = add_memory(client, token, {"content": "likes tea", "metadata": {"source": "chat"}})
    assert r.status_code == 201
    memory = r.json()
    assert memory["client_id"] == "agent-a"
    assert memory["content"] == "likes tea"
    assert memory["metadata"] == {"source": "chat"}
    assert memory["id"] and memory["created_at"]


def test_api_key_is_rejected_on_api_endpoints(client, store):
    key = store.create("agent")
    r = add_memory(client, key)
    assert r.status_code == 401
    assert r.json()["error"] == "invalid_token"
    assert "/v1/auth/token" in r.json()["error_description"]


def test_missing_or_non_bearer_credentials_are_401(client):
    r = client.post("/v1/memories", json={})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    r = client.post("/v1/memories", json={}, headers={"Authorization": "Basic abc"})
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
    monkeypatch.setenv("MEMCISIVE_TOKEN_STRICT", "true")
    token = get_token(client, store.create("agent"))
    assert add_memory(client, token).status_code == 201
    store.set_active("agent", False)
    assert add_memory(client, token).status_code == 401
    store.set_active("agent", True)
    assert add_memory(client, token).status_code == 201


def test_strict_mode_rejects_tokens_of_revoked_keys(client, store, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_TOKEN_STRICT", "true")
    old_token = get_token(client, store.create("agent"))
    new_token = get_token(client, store.rotate_key("agent"))
    store.revoke_old_keys("agent")
    assert add_memory(client, old_token).status_code == 401
    assert add_memory(client, new_token).status_code == 201


def test_changes_from_another_server_apply_immediately(client, store, migrated_database):
    store.create("existing")
    # A separate store with its own connection pool stands in for the CLI, or
    # another memcisive server, sharing the same database.
    with ConnectionPool(migrated_database, min_size=1, max_size=1) as other_pool:
        key = ClientStore(other_pool).create("added-later")
    assert add_memory(client, get_token(client, key)).status_code == 201


# ---- startup ---------------------------------------------------------------------


def test_startup_warns_without_active_clients(store, caplog):
    with caplog.at_level(logging.WARNING, logger="memcisive.main"):
        check_startup()  # no error
    assert "No active clients yet" in caplog.text

    store.create("agent")
    store.set_active("agent", False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="memcisive.main"):
        check_startup()
    assert "No active clients yet" in caplog.text

    store.set_active("agent", True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="memcisive.main"):
        check_startup()
    assert "No active clients" not in caplog.text


def test_serve_fails_without_signing_key(store, monkeypatch):
    store.create("agent")
    monkeypatch.delenv("MEMCISIVE_SIGNING_KEY")
    with pytest.raises(RuntimeError, match="No signing key configured"):
        serve()


# ---- storage ---------------------------------------------------------------------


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
