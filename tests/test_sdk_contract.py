"""The Python SDK (memcisive-client, sdk/python) against the real server: uvicorn on a
free port, the test database, and fakes for Bedrock and the LLM. Plus a check that
the SDK's models and parameters match the API's OpenAPI schema, so the two can't
drift apart unnoticed."""

import dataclasses
import inspect
import logging
import time
import typing
import uuid

import anyio
import pytest

from conftest import RunningServer
from fakes import ConceptEmbedder, FakeLLM, FakeReranker
from memcisive import db
from memcisive.limits import LimitStore
from memcisive.main import create_app
from memcisive.memories.context import Condenser, get_condenser
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.worker import Worker, get_embedding_jobs
from memcisive_client import (
    AsyncMemcisive,
    AuthenticationError,
    IdempotencyConflictError,
    Memcisive,
    MemcisiveError,
    NotFoundError,
    PermissionDeniedError,
    QuotaExceededError,
    RateLimitError,
    ValidationError,
    _core,
    models,
)
from memcisive_client._async import AsyncMemories
from memcisive_client._sync import Memories


@pytest.fixture(scope="module")
def embedder():
    return ConceptEmbedder()


@pytest.fixture
def running(embedder):
    app = create_app()
    app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(embedder, db.get_pool())
    app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        FakeReranker(), db.get_pool())
    app.dependency_overrides[get_condenser] = lambda: Condenser(FakeLLM(), db.get_pool())
    running = RunningServer(app)
    yield running
    running.stop()


@pytest.fixture
def connect(running, store):
    clients = []

    def connect(client_id="alice", key_scopes=None, **options):
        """A client with a new API key (`key_scopes`: what the key may do; `scopes=`
        narrows what the client requests)."""
        key = store.create(client_id, key_scopes) if client_id not in {
            c.id for c in store.all()} else store.rotate_key(client_id)
        mc = Memcisive(key, base_url=running.url, **options)
        clients.append(mc)
        return mc

    yield connect
    for mc in clients:
        mc.close()


def embed_all(embedder):
    worker = Worker(get_embedding_jobs(), embedder, concurrency=4)
    while worker.run_once():
        pass


# ---- the SDK against the server ---------------------------------------------------------


def test_memories_end_to_end(connect, embedder):
    mc = connect()
    tea = mc.memories.add("The user drinks green tea every morning.", metadata={"source": "chat"})
    assert tea.created and tea.status == "pending" and tea.client_id == "alice"
    again = mc.memories.add("The user drinks green tea every morning.",
                            metadata={"source": "chat"}, idempotency_key="k-1")
    assert again.created and again.id != tea.id  # its own key: a new memory
    repeat = mc.memories.add("The user drinks green tea every morning.",
                             metadata={"source": "chat"}, idempotency_key="k-1")
    assert not repeat.created and repeat.id == again.id
    mc.memories.delete(again.id)
    mc.memories.add("The user goes hiking at weekends.", metadata={"source": "email"})
    mc.memories.add("The user is vegetarian and loves pasta.", metadata={"source": "chat"})

    got = mc.memories.get(tea.id)
    assert got == models.Memory(**{f.name: getattr(tea, f.name)
                                   for f in dataclasses.fields(models.Memory)})

    everything = list(mc.memories.list(page_size=2))
    assert [m.content for m in everything] == [
        "The user is vegetarian and loves pasta.", "The user goes hiking at weekends.",
        "The user drinks green tea every morning."]
    chat = list(mc.memories.list(metadata={"source": "chat"}))
    assert len(chat) == 2
    page = mc.memories.list_page(limit=1)
    assert len(page.data) == 1 and page.next_cursor
    assert mc.memories.list_page(limit=1, cursor=page.next_cursor).data[0] == everything[1]

    embed_all(embedder)
    results = mc.memories.search("What beverages does the user like?", limit=2)
    assert (results.mode, results.reranked) == ("semantic", True)
    assert results.data[0].memory.id == tea.id
    assert results.data[0].memory.status == "ready"
    assert 0 <= results.data[0].score <= 1
    assert not mc.memories.search("tea", rerank=False).reranked

    context = mc.memories.context("What does the user eat? pasta", max_tokens=100)
    assert context.condensed and "pasta" in context.context
    assert context.sources and all(isinstance(s, uuid.UUID) for s in context.sources)

    mc.memories.delete(tea.id)
    with pytest.raises(NotFoundError):
        mc.memories.get(tea.id)


def test_clients_see_only_their_own_memories(connect):
    alice, bob = connect("alice"), connect("bob")
    memory = alice.memories.add("Alice's secret.")
    with pytest.raises(NotFoundError):
        bob.memories.get(memory.id)
    assert list(bob.memories.list()) == []


def test_errors_from_the_server(connect, store):
    mc = connect()
    with pytest.raises(ValidationError) as caught:
        mc.memories.add("   ")
    assert caught.value.details[0]["loc"] == ["body", "content"]
    with pytest.raises(ValidationError):
        mc.memories.get("not-a-uuid")
    with pytest.raises(ValidationError):
        mc.memories.search("x", limit=500)

    mc.memories.add("one", idempotency_key="same")
    with pytest.raises(IdempotencyConflictError):
        mc.memories.add("two", idempotency_key="same")

    reader = connect("reader", key_scopes=["memory:read"])
    reader.memories.list_page()
    with pytest.raises(PermissionDeniedError) as caught:
        reader.memories.add("x")
    assert caught.value.details == {"required_scope": "memory:write"}

    narrowed = connect("alice", scopes=["memory:read"])
    with pytest.raises(PermissionDeniedError):
        narrowed.memories.add("x")


def test_unsendable_header_leaks_nothing(connect):
    """Over the real transport, a line break in a header is refused before sending; the
    error must not quote the header (with the API key, it would leak the key)."""
    mc = connect()
    with pytest.raises(MemcisiveError) as caught:
        mc.memories.add("x", idempotency_key="abc\ndef")
    assert type(caught.value) is MemcisiveError
    assert "abc" not in str(caught.value) and caught.value.__cause__ is None


def test_invalid_api_key(running):
    with Memcisive("memcisive_not-a-real-key", base_url=running.url) as mc:
        with pytest.raises(AuthenticationError) as caught:
            mc.memories.list_page()
    assert caught.value.code == "invalid_client"
    assert caught.value.request_id


def test_refused_token_is_renewed(connect):
    mc = connect()
    mc.memories.list_page()
    mc._tokens._token = "not.a.valid-token"  # as if the signing key had been rotated
    assert mc.memories.list_page().data == ()


def test_quota_and_rate_limit(connect):
    mc = connect(max_retries=0)
    LimitStore(db.get_pool()).set("alice", max_memories=1, requests_per_minute=2)
    mc.memories.add("first")
    with pytest.raises(QuotaExceededError) as caught:
        mc.memories.add("second")
    assert caught.value.details["quota"] == "max_memories"
    assert caught.value.retry_after is None
    with pytest.raises(RateLimitError) as caught:
        mc.memories.list_page()
    assert 1 <= caught.value.retry_after <= 60


def test_request_id_reaches_the_server(connect, caplog):
    mc = connect()
    caplog.set_level(logging.INFO, logger="memcisive.access")
    with pytest.raises(NotFoundError) as caught:
        mc.memories.get(uuid.uuid4())

    def logged():
        return [getattr(r, "request_id", None) for r in caplog.records
                if r.name == "memcisive.access" and getattr(r, "status", None) == 404]

    # The access line is written after the response is sent: wait for it.
    for _ in range(100):
        if logged():
            break
        time.sleep(0.02)
    assert logged() == [caught.value.request_id]


def test_async_client(running, store):
    key = store.create("alice")

    async def main():
        async with AsyncMemcisive(key, base_url=running.url) as mc:
            added = await mc.memories.add("The user likes espresso.")
            assert (await mc.memories.get(added.id)).content == "The user likes espresso."
            assert [m.id async for m in mc.memories.list()] == [added.id]
            assert (await mc.memories.search("espresso")).data[0].memory.id == added.id
            await mc.memories.delete(added.id)
            with pytest.raises(NotFoundError):
                await mc.memories.delete(added.id)

    anyio.run(main)


# ---- the SDK against the OpenAPI schema -------------------------------------------------


@pytest.fixture(scope="module")
def openapi():
    return create_app().openapi()


def schema(openapi, name):
    return openapi["components"]["schemas"][name]


@pytest.mark.parametrize("model, name, not_in_sdk", [
    (models.Memory, "Memory", set()),
    (models.MemoryPage, "MemoryList", set()),
    (models.SearchHit, "SearchHit", set()),
    (models.SearchResults, "SearchResults", set()),
    (models.Context, "ContextResponse", set()),
    (models.Token, "TokenResponse", {"token_type"}),  # always "Bearer"
])
def test_response_models_match_the_api(openapi, model, name, not_in_sdk):
    api = schema(openapi, name)
    sdk_fields = {f.name for f in dataclasses.fields(model)}
    assert sdk_fields == set(api["properties"]) - not_in_sdk
    assert sdk_fields <= set(api["required"])  # the SDK reads every field unconditionally


def literal_values(alias):
    return set(typing.get_args(alias))


def test_enums_match_the_api(openapi):
    assert literal_values(models.MemoryStatus) == set(
        schema(openapi, "Memory")["properties"]["status"]["enum"])
    for name in ("SearchResults", "ContextResponse"):
        assert literal_values(models.SearchMode) == set(
            schema(openapi, name)["properties"]["mode"]["enum"])


def parameters(method, skip=("self", "memory_id")):
    return {p for p in inspect.signature(method).parameters if p not in skip}


@pytest.mark.parametrize("cls", [Memories, AsyncMemories])
def test_every_request_field_has_a_parameter(openapi, cls):
    assert parameters(cls.add) == set(schema(openapi, "MemoryCreate")["properties"]) | {
        "idempotency_key"}
    assert parameters(cls.search) == set(schema(openapi, "SearchRequest")["properties"])
    assert parameters(cls.context) == set(schema(openapi, "ContextRequest")["properties"])
    list_params = {p["name"] for p in openapi["paths"]["/v1/memories"]["get"]["parameters"]}
    assert parameters(cls.list_page) == list_params
    assert set(schema(openapi, "TokenRequest")["properties"]) == {"scope"}  # from scopes=
    header = [p for p in openapi["paths"]["/v1/memories"]["post"]["parameters"]
              if p["in"] == "header"]
    assert [p["name"] for p in header] == ["Idempotency-Key"]


def test_every_call_exists_in_the_api(openapi):
    memory_id = uuid.uuid4()
    calls = [
        _core.token_call(("memory:read",)), _core.add_call("x", {"a": 1}, None),
        _core.get_call(memory_id), _core.delete_call(memory_id),
        _core.list_call(1, "c", {"a": 1}), _core.search_call("q", 1, {"a": 1}, True),
        _core.context_call("q", 100, 1, {"a": 1}, True),
    ]
    for call in calls:
        path = call.path.replace(str(memory_id), "{memory_id}")
        operation = openapi["paths"][path][call.method.lower()]
        if call.body is not None:
            ref = operation["requestBody"]["content"]["application/json"]["schema"]
            ref = ref.get("$ref") or next(r["$ref"] for r in ref["anyOf"] if "$ref" in r)
            properties = schema(openapi, ref.rsplit("/", 1)[1])["properties"]
            assert set(call.body) <= set(properties), call.path
        for name in call.params or {}:
            assert name in {p["name"] for p in operation["parameters"]}
