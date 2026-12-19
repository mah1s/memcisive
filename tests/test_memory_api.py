"""The memory endpoints: create, get, list, delete."""

import json
from uuid import uuid4

import pytest
from conftest import add_memory, bearer, get_token


@pytest.fixture
def alice(client, store):
    return get_token(client, store.create("alice"))


@pytest.fixture
def bob(client, store):
    return get_token(client, store.create("bob"))


def create(client, token, content="hello", metadata=None) -> dict:
    body = {"content": content} | ({"metadata": metadata} if metadata is not None else {})
    r = add_memory(client, token, body)
    assert r.status_code == 201, r.text
    return r.json()


def list_page(client, token, **params):
    return client.get("/v1/memories", params=params, headers=bearer(token))


def assert_error(r, status: int, code: str) -> None:
    assert r.status_code == status, r.text
    assert r.json()["error"] == code


# ---- create and get ----------------------------------------------------------------


def test_create_returns_location_of_the_new_memory(client, alice):
    r = add_memory(client, alice, {"content": "likes tea"})
    assert r.status_code == 201
    memory = r.json()
    assert r.headers["location"] == f"/v1/memories/{memory['id']}"

    r = client.get(r.headers["location"], headers=bearer(alice))
    assert r.status_code == 200
    assert r.json() == memory


def test_other_clients_memories_are_not_found(client, alice, bob):
    memory = create(client, alice, "secret")
    path = f"/v1/memories/{memory['id']}"
    # Exactly the same response as for an id that doesn't exist.
    for r in (
        client.get(path, headers=bearer(bob)),
        client.get(f"/v1/memories/{uuid4()}", headers=bearer(bob)),
        client.delete(path, headers=bearer(bob)),
    ):
        assert_error(r, 404, "not_found")
        assert r.json()["error_description"] == "No memory with this id."
    assert client.get(path, headers=bearer(alice)).status_code == 200


def test_malformed_id_is_422(client, alice):
    r = client.get("/v1/memories/not-a-uuid", headers=bearer(alice))
    assert_error(r, 422, "invalid_request")


# ---- delete -----------------------------------------------------------------------------


def test_delete_is_permanent(client, alice):
    memory = create(client, alice)
    path = f"/v1/memories/{memory['id']}"
    r = client.delete(path, headers=bearer(alice))
    assert r.status_code == 204 and r.content == b""
    assert_error(client.get(path, headers=bearer(alice)), 404, "not_found")
    assert_error(client.delete(path, headers=bearer(alice)), 404, "not_found")


# ---- list ---------------------------------------------------------------------------------


def test_list_follows_cursors_newest_first(client, alice, bob):
    ids = [create(client, alice, f"memory {i}")["id"] for i in range(5)]
    create(client, bob, "not alice's")

    seen, cursor = [], None
    while True:
        params = {"limit": 2} | ({"cursor": cursor} if cursor else {})
        r = list_page(client, alice, **params)
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"data", "next_cursor"}
        assert len(body["data"]) <= 2
        seen += [m["id"] for m in body["data"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert seen == ids[::-1]


def test_list_defaults_and_empty(client, alice):
    assert list_page(client, alice).json() == {"data": [], "next_cursor": None}
    for i in range(25):
        create(client, alice, f"m{i}")
    body = list_page(client, alice).json()
    assert len(body["data"]) == 20 and body["next_cursor"]


def test_list_filters_by_metadata(client, alice):
    chat = create(client, alice, "a", {"source": "chat", "session": "s1"})
    create(client, alice, "b", {"source": "email"})
    body = list_page(client, alice, metadata=json.dumps({"source": "chat"})).json()
    assert [m["id"] for m in body["data"]] == [chat["id"]]
    assert list_page(client, alice, metadata='{"source":"sms"}').json()["data"] == []


@pytest.mark.parametrize(
    "params, field",
    [
        ({"limit": 0}, "limit"),
        ({"limit": 101}, "limit"),
        ({"cursor": "garbage!"}, "cursor"),
        ({"cursor": "eyJ0IjogIm5vdC1hLWRhdGUifQ"}, "cursor"),  # {"t": "not-a-date"}
        ({"metadata": "not json"}, "metadata"),
        ({"metadata": '["a list"]'}, "metadata"),
        ({"metadata": json.dumps({"a": [[[[[[[[["deep"]]]]]]]]]})}, "metadata"),
    ],
    ids=["limit-0", "limit-101", "cursor-not-base64", "cursor-bad-content",
         "metadata-not-json", "metadata-not-object", "metadata-too-deep"],
)
def test_invalid_list_parameters_are_422(client, alice, params, field):
    r = list_page(client, alice, **params)
    assert_error(r, 422, "invalid_request")
    assert field in json.dumps(r.json()["details"])


# ---- scopes ---------------------------------------------------------------------------------


def test_scopes_are_enforced(client, store):
    key = store.create("agent")
    writer = get_token(client, key)
    reader = get_token(client, key, scope="memory:read")
    memory = create(client, writer)
    path = f"/v1/memories/{memory['id']}"

    assert client.get(path, headers=bearer(reader)).status_code == 200
    assert list_page(client, reader).status_code == 200
    assert_error(add_memory(client, reader), 403, "insufficient_scope")
    assert_error(client.delete(path, headers=bearer(reader)), 403, "insufficient_scope")

    write_only = get_token(client, key, scope="memory:write")
    assert_error(client.get(path, headers=bearer(write_only)), 403, "insufficient_scope")
    assert_error(list_page(client, write_only), 403, "insufficient_scope")


def test_all_memory_endpoints_need_a_token(client):
    path = f"/v1/memories/{uuid4()}"
    for r in (client.get("/v1/memories"), client.get(path), client.delete(path)):
        assert_error(r, 401, "invalid_token")


# ---- deleted client ---------------------------------------------------------------------------


def test_tokens_of_a_deleted_client_find_nothing(client, store, alice):
    memory = create(client, alice)
    store.delete("alice")
    # Stateless mode: the token is still valid until it expires, but there is nothing left.
    assert list_page(client, alice).json()["data"] == []
    r = client.get(f"/v1/memories/{memory['id']}", headers=bearer(alice))
    assert_error(r, 404, "not_found")
    assert_error(add_memory(client, alice), 401, "invalid_token")


# ---- Idempotency-Key ------------------------------------------------------------------------


def post(client, token, body, key=None):
    headers = bearer(token) | ({"Idempotency-Key": key} if key is not None else {})
    return client.post("/v1/memories", json=body, headers=headers)


def test_retry_with_the_same_key_returns_the_original(client, alice):
    body = {"content": "likes tea", "metadata": {"source": "chat"}}
    first = post(client, alice, body, key="7c1e9a52-retry")
    retry = post(client, alice, body, key="7c1e9a52-retry")
    assert first.status_code == 201 and retry.status_code == 200
    assert retry.json() == first.json()
    assert retry.headers["location"] == first.headers["location"]
    assert len(list_page(client, alice).json()["data"]) == 1


def test_metadata_key_order_doesnt_matter_for_a_retry(client, alice):
    first = post(client, alice, {"content": "x", "metadata": {"a": 1, "b": 2}}, key="k")
    retry = post(client, alice, {"content": "x", "metadata": {"b": 2, "a": 1}}, key="k")
    assert retry.status_code == 200 and retry.json()["id"] == first.json()["id"]


@pytest.mark.parametrize(
    "second",
    [{"content": "something else"}, {"content": "likes tea", "metadata": {"source": "email"}}],
    ids=["different-content", "different-metadata"],
)
def test_same_key_for_a_different_memory_is_409(client, alice, second):
    post(client, alice, {"content": "likes tea", "metadata": {"source": "chat"}}, key="k")
    r = post(client, alice, second, key="k")
    assert_error(r, 409, "idempotency_conflict")
    assert "new Idempotency-Key" in r.json()["error_description"]
    assert len(list_page(client, alice).json()["data"]) == 1


def test_without_a_key_every_request_creates_a_memory(client, alice):
    assert post(client, alice, {"content": "x"}).status_code == 201
    assert post(client, alice, {"content": "x"}).status_code == 201
    assert len(list_page(client, alice).json()["data"]) == 2


def test_keys_are_scoped_to_the_client(client, alice, bob):
    a = post(client, alice, {"content": "x"}, key="shared")
    b = post(client, bob, {"content": "y"}, key="shared")
    assert a.status_code == b.status_code == 201
    assert a.json()["id"] != b.json()["id"]


def test_key_can_be_used_again_after_its_memory_is_deleted(client, alice):
    first = post(client, alice, {"content": "x"}, key="k")
    client.delete(first.headers["location"], headers=bearer(alice))
    again = post(client, alice, {"content": "x"}, key="k")
    assert again.status_code == 201 and again.json()["id"] != first.json()["id"]


@pytest.mark.parametrize(
    "key", ["", "has space", "x" * 256, "tab\tinside"], ids=["empty", "space", "too-long", "tab"]
)
def test_invalid_keys_are_422(client, alice, key):
    r = post(client, alice, {"content": "x"}, key=key)
    assert_error(r, 422, "invalid_request")
    assert "Idempotency-Key" in json.dumps(r.json()["details"])
    assert list_page(client, alice).json()["data"] == []


def test_longest_key_is_accepted(client, alice):
    assert post(client, alice, {"content": "x"}, key="k" * 255).status_code == 201


def test_openapi_documents_idempotency(client):
    op = client.get("/openapi.json").json()["paths"]["/v1/memories"]["post"]
    assert {"200", "201", "409"} <= set(op["responses"])
    assert any(p["name"] == "Idempotency-Key" and p["in"] == "header" for p in op["parameters"])
