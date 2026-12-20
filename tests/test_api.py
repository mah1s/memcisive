"""API contract: /v1 versioning, the error format, and request/response models."""

import pytest
from conftest import add_memory, bearer, get_token
from fastapi.testclient import TestClient

from memcisive.main import create_app
from memcisive.memories.models import MAX_CONTENT_LENGTH


@pytest.fixture
def token(client, store):
    return get_token(client, store.create("agent"))


def assert_error(response, status: int, code: str):
    assert response.status_code == status
    body = response.json()
    assert body["error"] == code
    assert isinstance(body["error_description"], str) and body["error_description"]
    assert "detail" not in body  # FastAPI's default format is never used
    return body


# ---- versioning -----------------------------------------------------------------


def test_unversioned_api_paths_are_gone(client, store, token):
    for old_path in ("/addmemory", "/v1/addmemory", "/memories"):
        r = client.post(old_path, json={"content": "x"}, headers=bearer(token))
        assert_error(r, 404, "not_found")
    assert_error(client.post("/auth/token", headers=bearer(store.create("other"))), 404, "not_found")


def test_infrastructure_paths_stay_unversioned(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/.well-known/jwks.json").status_code == 200
    assert client.get("/v1/health").status_code == 404


# ---- error format -----------------------------------------------------------------


def test_unknown_path_and_wrong_method(client):
    assert_error(client.get("/v1/nope"), 404, "not_found")
    assert_error(client.get("/v1/auth/token"), 405, "method_not_allowed")


def test_bad_api_key_is_invalid_client(client):
    r = client.post("/v1/auth/token", headers=bearer("memcisive_wrong"))
    assert_error(r, 401, "invalid_client")
    assert r.headers["www-authenticate"] == 'Bearer error="invalid_client"'


def test_missing_api_key_challenge_has_no_error_code(client):
    r = client.post("/v1/auth/token")
    assert_error(r, 401, "invalid_client")
    assert r.headers["www-authenticate"] == "Bearer"


def test_bad_token_is_invalid_token(client):
    r = add_memory(client, "not.a.token")
    assert_error(r, 401, "invalid_token")
    assert r.headers["www-authenticate"] == 'Bearer error="invalid_token"'


def test_missing_scope_is_insufficient_scope(client, store):
    reader = get_token(client, store.create("reader", scopes=["memory:read"]))
    body = assert_error(add_memory(client, reader), 403, "insufficient_scope")
    assert body["details"] == {"required_scope": "memory:write"}


def test_unexpected_server_error_hides_internals(store, monkeypatch):
    key = store.create("agent")
    monkeypatch.delenv("MEMCISIVE_SIGNING_KEY")  # misconfigured server
    client = TestClient(create_app(), raise_server_exceptions=False)
    body = assert_error(client.post("/v1/auth/token", headers=bearer(key)), 500, "server_error")
    assert "signing key" not in body["error_description"].lower()


# ---- request validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "payload, field",
    [
        ({}, "content"),  # missing
        ({"content": ""}, "content"),  # empty
        ({"content": "x" * (MAX_CONTENT_LENGTH + 1)}, "content"),  # too long
        ({"content": 42}, "content"),  # wrong type
        ({"content": "x", "metadata": ["not", "an", "object"]}, "metadata"),
        ({"content": "x", "contnet": "typo"}, "contnet"),  # unknown field
    ],
    ids=["missing", "empty", "too-long", "wrong-type", "metadata-type", "unknown-field"],
)
def test_invalid_memory_is_422(client, token, payload, field):
    r = client.post("/v1/memories", json=payload, headers=bearer(token))
    body = assert_error(r, 422, "invalid_request")
    assert any(d["loc"][-1] == field for d in body["details"])
    for detail in body["details"]:
        assert set(detail) == {"loc", "msg", "type"}  # submitted input is never echoed


def test_malformed_json_is_422(client, token):
    r = client.post(
        "/v1/memories",
        content=b"{not json",
        headers={**bearer(token), "Content-Type": "application/json"},
    )
    assert_error(r, 422, "invalid_request")


def test_auth_is_checked_before_validation(client):
    # Unauthenticated callers learn nothing about the request schema.
    assert_error(client.post("/v1/memories", json={"bad": "body"}), 401, "invalid_token")


def test_token_request_rejects_unknown_fields(client, store):
    r = client.post("/v1/auth/token", headers=bearer(store.create("agent")), json={"scopes": "x"})
    assert_error(r, 422, "invalid_request")


def test_memory_metadata_defaults_to_empty(client, token):
    r = add_memory(client, token, {"content": "hello"})
    assert r.status_code == 201
    assert r.json()["metadata"] == {}


# ---- OpenAPI ----------------------------------------------------------------------


def test_openapi_documents_versioned_paths_and_models(client):
    spec = client.get("/openapi.json").json()
    assert set(spec["paths"]) == {
        "/health", "/ready", "/.well-known/jwks.json", "/v1/auth/token", "/v1/memories",
        "/v1/memories/{memory_id}", "/v1/memories/search", "/v1/memories/context",
    }
    assert set(spec["paths"]["/v1/memories/search"]) == {"post"}
    assert set(spec["paths"]["/v1/memories/context"]) == {"post"}
    assert set(spec["paths"]["/v1/memories"]) == {"get", "post"}
    assert set(spec["paths"]["/v1/memories/{memory_id}"]) == {"get", "delete"}
    schemas = spec["components"]["schemas"]
    for name in (
        "ErrorResponse", "MemoryCreate", "Memory", "MemoryList",
        "TokenRequest", "TokenResponse", "JWKS", "SearchRequest", "SearchResults", "SearchHit",
        "ContextRequest", "ContextResponse",
    ):
        assert name in schemas

    add_memory_op = spec["paths"]["/v1/memories"]["post"]
    assert set(add_memory_op["responses"]) >= {"201", "401", "403", "422"}
    error_ref = add_memory_op["responses"]["422"]["content"]["application/json"]["schema"]["$ref"]
    assert error_ref.endswith("/ErrorResponse")
