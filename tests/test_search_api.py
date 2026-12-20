"""POST /v1/memories/search."""

import httpx2 as httpx
import psycopg
import pytest

from conftest import add_memory, bearer, get_token
from fakes import ConceptEmbedder, transient
from memcisive import db
from memcisive.embeddings import BedrockEmbedder
from memcisive.memories.query import QueryEmbedder, get_query_embedder
from memcisive.worker import Worker, get_embedding_jobs


@pytest.fixture
def embedder():
    return ConceptEmbedder()


@pytest.fixture
def api(client, embedder):
    """The test client, with search queries embedded by the fake embedder."""
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool()
    )
    return client


@pytest.fixture
def tokens(api, store):
    return {
        name: get_token(api, store.create(name))
        for name in ("alice", "bob")
    }


@pytest.fixture
def embed_all(embedder):
    worker = Worker(get_embedding_jobs(), embedder, concurrency=16)

    def run():
        while worker.run_once():
            pass

    return run


def search(api, token, query, **fields):
    return api.post("/v1/memories/search", json={"query": query, **fields}, headers=bearer(token))


def test_finds_memories_by_meaning(api, tokens, embed_all):
    add_memory(api, tokens["alice"], {"content": "She loves green tea.", "metadata": {"k": 1}})
    add_memory(api, tokens["alice"], {"content": "Plays tennis on Fridays."})
    embed_all()

    r = search(api, tokens["alice"], "Which beverage does she like?")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "semantic"
    first = body["data"][0]
    assert set(first) == {"memory", "score", "match"}
    assert first["memory"]["content"] == "She loves green tea."
    assert first["memory"]["metadata"] == {"k": 1}
    assert first["memory"]["status"] == "ready"
    assert first["match"] == "She loves green tea."
    assert isinstance(first["score"], float)


def test_limit_and_metadata(api, tokens, embed_all):
    for i in range(4):
        add_memory(api, tokens["alice"], {"content": f"Tea note {i}.", "metadata": {"n": i}})
    embed_all()

    assert len(search(api, tokens["alice"], "tea", limit=2).json()["data"]) == 2
    data = search(api, tokens["alice"], "tea", metadata={"n": 3}).json()["data"]
    assert [d["memory"]["content"] for d in data] == ["Tea note 3."]


def test_defaults_to_ten_results(api, tokens, embed_all):
    for i in range(12):
        add_memory(api, tokens["alice"], {"content": f"Tea note {i}."})
    embed_all()
    assert len(search(api, tokens["alice"], "tea").json()["data"]) == 10


def test_only_the_callers_memories(api, tokens, embed_all):
    add_memory(api, tokens["bob"], {"content": "Bob drinks tea all day."})
    embed_all()
    r = search(api, tokens["alice"], "tea")
    assert r.status_code == 200 and r.json()["data"] == []


def test_new_memories_are_found_by_keyword_at_once(api, tokens):
    add_memory(api, tokens["alice"], {"content": "Allergic to peanuts."})  # not embedded yet
    data = search(api, tokens["alice"], "peanuts").json()["data"]
    assert [(d["memory"]["content"], d["memory"]["status"]) for d in data] == [
        ("Allergic to peanuts.", "pending")
    ]


def test_search_is_recorded_as_usage(api, tokens, embed_all, migrated_database):
    search(api, tokens["alice"], "tea please")
    with psycopg.connect(migrated_database) as conn:
        conn.execute("SELECT set_config('memcisive.client_id', 'alice', true)")
        rows = conn.execute("SELECT operation, requests, input_tokens FROM client_usage").fetchall()
    assert rows == [("search", 1, 2)]


# ---- keyword fallback -----------------------------------------------------------------


def test_bedrock_failure_falls_back_to_keywords(api, tokens, embedder, embed_all):
    add_memory(api, tokens["alice"], {"content": "She loves green tea."})
    embed_all()
    embedder.fail_next(transient())

    body = search(api, tokens["alice"], "green tea").json()
    assert body["mode"] == "keyword"
    assert [d["memory"]["content"] for d in body["data"]] == ["She loves green tea."]
    body = search(api, tokens["alice"], "Which beverage?").json()  # Bedrock is back
    assert body["mode"] == "semantic" and body["data"]


def test_real_embedder_timeout_falls_back_to_keywords(client, tokens):
    def slow(request):
        raise httpx.ReadTimeout("slow")

    embedder = BedrockEmbedder("key", "eu-north-1", "amazon.titan-embed-text-v2:0",
                               transport=httpx.MockTransport(slow))
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool()
    )
    add_memory(client, tokens["alice"], {"content": "She loves green tea."})
    body = search(client, tokens["alice"], "green tea").json()
    assert body["mode"] == "keyword" and len(body["data"]) == 1


def test_without_a_bedrock_key_search_is_keyword_only(client, store):
    token = get_token(client, store.create("alice"))  # no override, no key: development
    add_memory(client, token, {"content": "She loves green tea."})
    body = search(client, token, "green tea").json()
    assert body["mode"] == "keyword" and len(body["data"]) == 1


# ---- validation and access ------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": "a\x00b"},
        {"query": "tea", "limit": 0},
        {"query": "tea", "limit": 51},
        {"query": "tea", "metadata": "chat"},
        {"query": "tea", "metadata": {"a": "\x00"}},
        {"query": "tea", "unknown": 1},
    ],
)
def test_invalid_requests(api, tokens, body):
    r = api.post("/v1/memories/search", json=body, headers=bearer(tokens["alice"]))
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_request"


def test_needs_read_scope(api, store):
    token = get_token(api, store.create("writer", ["memory:write"]))
    r = search(api, token, "tea")
    assert r.status_code == 403 and r.json()["error"] == "insufficient_scope"


def test_needs_a_token(api):
    r = api.post("/v1/memories/search", json={"query": "tea"})
    assert r.status_code == 401


# ---- review additions -------------------------------------------------------------


def test_deleted_clients_token_finds_nothing(api, store, embed_all):
    token = get_token(api, store.create("leaving"))
    add_memory(api, token, {"content": "She loves green tea."})
    embed_all()
    store.delete("leaving")  # the token stays valid until it expires (stateless)

    r = search(api, token, "green tea")
    assert r.status_code == 200 and r.json()["data"] == []


def test_longest_query(api, tokens):
    assert search(api, tokens["alice"], "tea " * 250).status_code == 200  # 1,000 characters


def test_keyword_only_search_records_no_usage(client, store, migrated_database):
    token = get_token(client, store.create("alice"))  # no Bedrock key: keyword only
    search(client, token, "tea")
    with psycopg.connect(migrated_database) as conn:
        conn.execute("SELECT set_config('memcisive.client_id', 'alice', true)")
        assert conn.execute("SELECT count(*) FROM client_usage").fetchone()[0] == 0


def test_concurrent_searches_count_every_call(tokens, embedder, migrated_database):
    from concurrent.futures import ThreadPoolExecutor

    query_embedder = QueryEmbedder(embedder, db.get_pool())
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: query_embedder.embed("alice", "tea please"), range(40)))
    with psycopg.connect(migrated_database) as conn:
        conn.execute("SELECT set_config('memcisive.client_id', 'alice', true)")
        rows = conn.execute("SELECT requests, input_tokens FROM client_usage").fetchall()
    assert rows == [(40, 80)]
