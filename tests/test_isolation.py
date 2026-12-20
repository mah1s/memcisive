"""Client isolation across every memory endpoint, and the whole flow end to end.

Isolation has two layers: every MemoryStore query filters by client, and
PostgreSQL row-level security hides other clients' rows even if a filter is
missed. These tests check what a client can observe through the API.
"""

import json

import pytest
from conftest import bearer, get_token

from memcisive import db
from memcisive.memories.store import get_memory_store


@pytest.fixture
def tokens(client, store):
    return {name: get_token(client, store.create(name)) for name in ("alice", "bob")}


def headers(token: str, key: str | None = None) -> dict[str, str]:
    return bearer(token) | ({"Idempotency-Key": key} if key else {})


def test_nothing_of_another_client_is_observable(client, tokens):
    alice, bob = tokens["alice"], tokens["bob"]
    secret = client.post(
        "/v1/memories",
        json={"content": "alice's secret", "metadata": {"tag": "shared-tag"}},
        headers=headers(alice, key="same-key"),
    ).json()
    for i in range(3):
        client.post("/v1/memories", json={"content": f"alice {i}"}, headers=headers(alice))
    path = f"/v1/memories/{secret['id']}"

    # Direct access by id: indistinguishable from a missing memory.
    assert client.get(path, headers=bearer(bob)).status_code == 404
    assert client.delete(path, headers=bearer(bob)).status_code == 404

    # Listing, with or without a filter that matches alice's metadata.
    assert client.get("/v1/memories", headers=bearer(bob)).json()["data"] == []
    r = client.get(
        "/v1/memories", params={"metadata": json.dumps({"tag": "shared-tag"})},
        headers=bearer(bob),
    )
    assert r.json()["data"] == []

    # A cursor from alice's listing only positions bob within bob's own memories.
    alice_cursor = client.get(
        "/v1/memories", params={"limit": 1}, headers=bearer(alice)
    ).json()["next_cursor"]
    r = client.get("/v1/memories", params={"cursor": alice_cursor}, headers=bearer(bob))
    assert r.status_code == 200 and r.json()["data"] == []

    # The same idempotency key creates bob's own memory: no conflict, nothing revealed.
    r = client.post(
        "/v1/memories", json={"content": "bob's"}, headers=headers(bob, key="same-key")
    )
    assert r.status_code == 201 and r.json()["client_id"] == "bob"

    # Search, by keyword (no Bedrock key in tests) and with alice's metadata filter.
    for body in ({"query": "alice's secret"},
                 {"query": "secret", "metadata": {"tag": "shared-tag"}}):
        r = client.post("/v1/memories/search", json=body, headers=bearer(bob))
        assert r.status_code == 200 and r.json()["data"] == []

    # Alice still has everything.
    assert client.get(path, headers=bearer(alice)).json() == secret
    assert len(client.get("/v1/memories", headers=bearer(alice)).json()["data"]) == 4


def test_client_setting_never_leaks_to_the_next_pooled_request(monkeypatch, store):
    """With a one-connection pool, each request reuses the previous request's
    connection. The client setting must not survive the transaction."""
    monkeypatch.setenv("MEMCISIVE_DB_POOL_SIZE", "1")
    store.create("alice")
    memories = get_memory_store()
    memories.create("alice", "a")
    with pytest.raises(ValueError):
        with memories._as_client("alice"):
            raise ValueError("a request that fails half-way")

    with db.get_pool().connection() as conn:
        setting = conn.execute("SELECT current_setting('memcisive.client_id', true)").fetchone()[0]
        assert setting in (None, "")
        assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


def test_full_flow(client, store):
    """API key -> token -> create (with a retry) -> list -> get -> delete."""
    key = store.create("agent")
    token = client.post("/v1/auth/token", headers=bearer(key)).json()["access_token"]

    body = {"content": "The user prefers concise answers.", "metadata": {"source": "chat"}}
    created = client.post("/v1/memories", json=body, headers=headers(token, key="m-1"))
    assert created.status_code == 201
    retried = client.post("/v1/memories", json=body, headers=headers(token, key="m-1"))
    assert retried.status_code == 200 and retried.json() == created.json()
    location = created.headers["location"]

    listed = client.get("/v1/memories", params={"metadata": '{"source":"chat"}'},
                        headers=bearer(token)).json()
    assert listed == {"data": [created.json()], "next_cursor": None}
    assert client.get(location, headers=bearer(token)).json() == created.json()

    assert client.delete(location, headers=bearer(token)).status_code == 204
    assert client.get(location, headers=bearer(token)).status_code == 404
    assert client.get("/v1/memories", headers=bearer(token)).json()["data"] == []
