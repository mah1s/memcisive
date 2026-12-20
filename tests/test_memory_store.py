"""MemoryStore: storing, reading, listing and deleting memories, per client."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from conftest import add_memory, get_token

from memcisive.memories.models import MAX_METADATA_BYTES, MAX_METADATA_DEPTH
from memcisive.memories.store import (
    IdempotencyConflict,
    UnknownClient,
    content_hash,
    get_memory_store,
)


@pytest.fixture
def memories(store):
    store.create("alice")
    store.create("bob")
    return get_memory_store()


# ---- create, get, delete ------------------------------------------------------------


def test_create_stores_memory_and_chunks(memories):
    result = memories.create("alice", "Likes tea.", {"source": "chat"})
    memory = result.memory
    assert result.created
    assert memory.client_id == "alice" and memory.content == "Likes tea."
    assert memory.metadata == {"source": "chat"} and memory.status == "pending"
    assert memory.created_at.tzinfo is not None
    assert memories.get("alice", memory.id) == memory
    assert memories.chunks("alice", memory.id) == ["Likes tea."]
    assert content_hash("Likes tea.") == hashlib.sha256(b"Likes tea.").digest()


def test_long_memory_is_stored_as_several_chunks(memories):
    text = "\n\n".join(f"Paragraph {i}. " + "detail " * 100 for i in range(10))
    memory = memories.create("alice", text).memory
    chunks = memories.chunks("alice", memory.id)
    assert len(chunks) > 1 and memory.content == text


def test_clients_cannot_see_or_delete_each_others_memories(memories):
    memory = memories.create("alice", "secret").memory
    assert memories.get("bob", memory.id) is None
    assert memories.chunks("bob", memory.id) == []
    assert memories.list("bob", limit=10).memories == []
    assert memories.delete("bob", memory.id) is False
    assert memories.get("alice", memory.id) == memory


def test_delete_is_permanent(memories):
    memory = memories.create("alice", "forget me").memory
    assert memories.delete("alice", memory.id) is True
    assert memories.get("alice", memory.id) is None
    assert memories.chunks("alice", memory.id) == []
    assert memories.delete("alice", memory.id) is False
    assert memories.get("alice", uuid4()) is None


def test_unknown_client_is_reported(memories):
    with pytest.raises(UnknownClient):
        memories.create("nobody", "x")


def test_row_level_security_backs_up_the_store(memories):
    """Even a query that forgets `WHERE client_id = ...` sees only the client's rows."""
    memories.create("alice", "a")
    memories.create("bob", "b")
    with memories._as_client("alice") as conn:
        assert conn.execute("SELECT content FROM memories").fetchall() == [("a",)]
        assert conn.execute("SELECT content FROM memory_chunks").fetchall() == [("a",)]


# ---- listing --------------------------------------------------------------------------


def test_list_pages_newest_first_without_gaps_or_duplicates(memories):
    created = [memories.create("alice", f"memory {i}").memory for i in range(7)]
    newest_first = [m.id for m in reversed(created)]

    seen, after = [], None
    page = memories.list("alice", limit=3)
    while True:
        seen += [m.id for m in page.memories]
        if page.next is None:
            break
        after = page.next
        # Memories added between page requests appear on a fresh first page, not mid-way.
        memories.create("alice", "added while paging")
        page = memories.list("alice", limit=3, after=after)
    assert seen == newest_first


def test_last_page_has_no_next(memories):
    memories.create("alice", "one")
    page = memories.list("alice", limit=1)
    assert len(page.memories) == 1 and page.next is None
    assert memories.list("alice", limit=5).next is None


def test_list_filters_by_metadata_containment(memories):
    chat = memories.create("alice", "a", {"source": "chat", "tags": ["x", "y"]}).memory
    memories.create("alice", "b", {"source": "email"})
    memories.create("bob", "c", {"source": "chat"})

    def ids(metadata):
        return [m.id for m in memories.list("alice", limit=10, metadata=metadata).memories]

    assert ids({"source": "chat"}) == [chat.id]
    assert ids({"tags": ["y"]}) == [chat.id]
    assert ids({"source": "sms"}) == []
    assert len(ids({})) == 2  # empty filter: everything


# ---- idempotency ------------------------------------------------------------------------


def test_repeated_request_with_same_key_returns_the_original(memories):
    first = memories.create("alice", "x", {"a": 1}, idempotency_key="k1")
    again = memories.create("alice", "x", {"a": 1}, idempotency_key="k1")
    assert first.created and not again.created
    assert again.memory == first.memory
    assert len(memories.list("alice", limit=10).memories) == 1


@pytest.mark.parametrize("content, metadata", [("different", {"a": 1}), ("x", {"a": 2})])
def test_same_key_for_a_different_memory_is_a_conflict(memories, content, metadata):
    memories.create("alice", "x", {"a": 1}, idempotency_key="k1")
    with pytest.raises(IdempotencyConflict):
        memories.create("alice", content, metadata, idempotency_key="k1")


def test_idempotency_keys_are_per_client(memories):
    a = memories.create("alice", "x", idempotency_key="k1")
    b = memories.create("bob", "x", idempotency_key="k1")
    assert a.created and b.created and a.memory.id != b.memory.id


def test_concurrent_requests_with_same_key_create_one_memory(memories):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: memories.create("alice", "x", idempotency_key="k1"), range(8))
        )
    assert sum(r.created for r in results) == 1
    assert len({r.memory.id for r in results}) == 1
    assert len(memories.list("alice", limit=10).memories) == 1


# ---- the API stores memories ------------------------------------------------------------


def test_post_stores_the_memory(client, store):
    token = get_token(client, store.create("agent"))
    r = add_memory(client, token, {"content": "likes tea", "metadata": {"source": "chat"}})
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "pending"
    stored = get_memory_store().get("agent", body["id"])
    assert stored is not None and stored.content == "likes tea"


@pytest.mark.parametrize(
    "payload",
    [
        {"content": "   \n "},
        {"content": "bad\x00byte"},
        {"content": "x", "metadata": {"blob": "x" * MAX_METADATA_BYTES}},
        {"content": "x", "metadata": {"k": "\x00"}},
        {"content": "x", "metadata": {"a": [[[[[[[[["too deep"]]]]]]]]]}},  # 10 levels
    ],
    ids=["blank", "nul-in-content", "metadata-too-big", "nul-in-metadata", "metadata-too-deep"],
)
def test_invalid_memories_are_rejected(client, store, payload):
    token = get_token(client, store.create("agent"))
    r = add_memory(client, token, payload)
    assert r.status_code == 422, r.text
    assert r.json()["error"] == "invalid_request"
    assert get_memory_store().list("agent", limit=10).memories == []


def test_metadata_at_the_depth_limit_is_accepted(client, store):
    token = get_token(client, store.create("agent"))
    metadata: dict = {}
    level = metadata
    for _ in range(MAX_METADATA_DEPTH - 1):
        level["n"] = {}
        level = level["n"]
    assert add_memory(client, token, {"content": "x", "metadata": metadata}).status_code == 201
