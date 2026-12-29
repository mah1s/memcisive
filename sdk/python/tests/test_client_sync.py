"""Memcisive (sync) against the fake server: tokens, retries, idempotency, paging."""

import threading
from uuid import UUID

import httpx2
import pytest
from fake_server import (  # noqa: F401 (fixtures)
    API_KEY,
    BASE_URL,
    Fail,
    clock,
    make_client,
    server,
)

from memcisive_client import (
    AddedMemory,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    ConfigurationError,
    IdempotencyConflictError,
    Memcisive,
    NotFoundError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
    UnexpectedResponseError,
    ValidationError,
)

TOKEN_PATH = "/v1/auth/token"
MEMORIES = "/v1/memories"


# ---- tokens ---------------------------------------------------------------------------


def test_api_key_is_exchanged_once_and_the_token_reused(make_client, server):
    mc = make_client()
    mc.memories.add("one")
    mc.memories.add("two")
    mc.memories.search("one")
    token_requests = server.requests_to(TOKEN_PATH)
    assert len(token_requests) == 1
    assert token_requests[0].headers["authorization"] == f"Bearer {API_KEY}"
    assert token_requests[0].content == b""  # all of the key's scopes
    for request in server.requests_to(MEMORIES):
        assert request.headers["authorization"] == "Bearer token-1"


def test_scopes_are_requested(make_client, server):
    make_client(scopes=["memory:read"]).memories.list_page()
    assert server.requests_to(TOKEN_PATH)[0].content == b'{"scope":"memory:read"}'


def test_token_is_renewed_before_it_expires(make_client, server, clock):
    mc = make_client()
    mc.memories.list_page()
    clock.now += 900 - 61
    mc.memories.list_page()
    assert server.tokens_issued == 1
    clock.now += 1
    mc.memories.list_page()
    assert server.tokens_issued == 2
    assert server.requests_to(MEMORIES)[-1].headers["authorization"] == "Bearer token-2"


def test_refused_token_is_renewed_once_and_the_call_repeated(make_client, server, clock):
    mc = make_client()
    mc.memories.list_page()
    server.revoke_tokens()  # e.g. the signing key was rotated
    mc.memories.list_page()
    assert server.tokens_issued == 2
    assert clock.sleeps == []  # not a retry: no wait, and it doesn't use up retries


def test_token_refused_again_raises(make_client, server):
    mc = make_client()
    server.script(MEMORIES, Fail(401, "invalid_token", "Revoked."),
                  Fail(401, "invalid_token", "Revoked."))
    with pytest.raises(AuthenticationError) as caught:
        mc.memories.list_page()
    assert caught.value.code == "invalid_token"
    assert server.tokens_issued == 2
    assert len(server.requests_to(MEMORIES)) == 2


def test_invalid_api_key_raises_without_retrying(server, clock):
    http = httpx2.Client(transport=httpx2.MockTransport(server.handle))
    mc = Memcisive("memcisive_wrong", base_url=BASE_URL, http_client=http)
    mc._sleep = clock.sleep
    with pytest.raises(AuthenticationError) as caught:
        mc.memories.add("x")
    assert caught.value.code == "invalid_client"
    assert len(server.requests) == 1  # one token request, no memory request
    assert clock.sleeps == []


def test_token_request_is_retried_when_unavailable(make_client, server, clock):
    server.script(TOKEN_PATH, Fail(503, headers={"Retry-After": "5"}))
    make_client().memories.list_page()
    assert clock.sleeps == [5.0]
    assert server.tokens_issued == 1


def test_threads_share_one_new_token(make_client, server):
    mc = make_client()
    barrier = threading.Barrier(8)
    failures = []

    def work():
        barrier.wait()
        try:
            mc.memories.list_page()
        except Exception as exc:  # pragma: no cover - reported below
            failures.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failures == []
    assert server.tokens_issued == 1
    assert len(server.requests_to(MEMORIES)) == 8


# ---- retries --------------------------------------------------------------------------


def test_unavailable_server_is_retried_with_backoff(make_client, server, clock):
    mc = make_client()
    server.script(MEMORIES, Fail(503), Fail(502, "bad_gateway"), Fail(504, "gateway_timeout"))
    page = mc.memories.list_page()
    assert page.data == ()
    assert clock.sleeps == [0.5, 1.0, 2.0]


def test_retries_give_up_with_the_last_error(make_client, server, clock):
    mc = make_client(max_retries=2)
    server.script(MEMORIES, *[Fail(503)] * 3)
    with pytest.raises(ServiceUnavailableError):
        mc.memories.list_page()
    assert len(server.requests_to(MEMORIES)) == 3
    assert clock.sleeps == [0.5, 1.0]


def test_no_retries_when_turned_off(make_client, server, clock):
    server.script(MEMORIES, Fail(503))
    with pytest.raises(ServiceUnavailableError):
        make_client(max_retries=0).memories.list_page()
    assert clock.sleeps == []


def test_rate_limit_waits_for_retry_after(make_client, server, clock):
    server.script(MEMORIES, Fail(429, "rate_limited", headers={"Retry-After": "12"}))
    make_client().memories.list_page()
    assert clock.sleeps == [12.0]


def test_long_retry_after_raises_at_once(make_client, server, clock):
    server.script(MEMORIES, Fail(429, "rate_limited", headers={"Retry-After": "300"}))
    with pytest.raises(RateLimitError) as caught:
        make_client().memories.list_page()
    assert caught.value.retry_after == 300.0
    assert clock.sleeps == []


def test_quota_is_never_retried(make_client, server, clock):
    server.script(MEMORIES, Fail(429, "quota_exceeded", "Quota reached.",
                                 headers={"Retry-After": "3"},
                                 details={"quota": "max_memories", "limit": 1, "used": 1}))
    with pytest.raises(QuotaExceededError) as caught:
        make_client().memories.add("x")
    assert caught.value.details["quota"] == "max_memories"
    assert caught.value.retry_after == 3.0
    assert clock.sleeps == []


def test_connection_errors_are_retried_then_raised(make_client, server, clock):
    mc = make_client()
    mc.memories.list_page()  # token first
    server.script(MEMORIES, *[Fail(exc=httpx2.ConnectError)] * 4)
    with pytest.raises(APIConnectionError) as caught:
        mc.memories.list_page()
    assert not isinstance(caught.value, APITimeoutError)
    assert isinstance(caught.value.__cause__, httpx2.ConnectError)
    assert clock.sleeps == [0.5, 1.0, 2.0]


def test_timeouts_raise_api_timeout_error(make_client, server):
    server.script(MEMORIES, *[Fail(exc=httpx2.ReadTimeout)] * 4)
    with pytest.raises(APITimeoutError):
        make_client().memories.list_page()


def test_request_id_is_kept_across_retries_and_reported(make_client, server):
    mc = make_client(max_retries=1)
    server.script(MEMORIES, Fail(503), Fail(503))
    with pytest.raises(ServiceUnavailableError) as caught:
        mc.memories.list_page()
    ids = {r.headers["x-request-id"] for r in server.requests_to(MEMORIES)}
    assert ids == {caught.value.request_id}
    mc.memories.list_page()
    assert server.requests_to(MEMORIES)[-1].headers["x-request-id"] not in ids


def test_errors_are_not_retried(make_client, server, clock):
    server.script(MEMORIES, Fail(422, "invalid_request", "Bad.",
                                 details=[{"loc": ["body", "content"], "msg": "x"}]))
    with pytest.raises(ValidationError) as caught:
        make_client().memories.add("x")
    assert caught.value.details[0]["loc"] == ["body", "content"]
    assert clock.sleeps == []


def test_proxy_page_instead_of_json(make_client, server):
    server.script(MEMORIES, Fail(200, body=b"<html>captive portal</html>"))
    with pytest.raises(UnexpectedResponseError):
        make_client().memories.list_page()


# ---- memories -------------------------------------------------------------------------


def test_add_get_delete(make_client):
    mc = make_client()
    added = mc.memories.add("The user likes tea.", metadata={"source": "chat"})
    assert isinstance(added, AddedMemory) and added.created
    assert (added.content, added.metadata, added.status) == (
        "The user likes tea.", {"source": "chat"}, "pending")
    got = mc.memories.get(added.id)
    assert got.id == added.id and got.created_at == added.created_at
    assert mc.memories.get(str(added.id)) == got
    mc.memories.delete(added.id)
    with pytest.raises(NotFoundError):
        mc.memories.get(added.id)
    with pytest.raises(NotFoundError):
        mc.memories.delete(added.id)


def test_add_retry_reuses_the_idempotency_key(make_client, server):
    server.lose_responses(MEMORIES)  # the first attempt is stored, its response lost
    added = make_client().memories.add("once")
    adds = server.requests_to(MEMORIES)
    assert len(adds) == 2
    assert adds[0].headers["idempotency-key"] == adds[1].headers["idempotency-key"]
    assert not added.created  # the retry got the memory stored by the first attempt
    assert len(server.memories) == 1


def test_each_add_gets_its_own_key(make_client, server):
    mc = make_client()
    mc.memories.add("a")
    mc.memories.add("a")
    keys = {r.headers["idempotency-key"] for r in server.requests_to(MEMORIES)}
    assert len(keys) == 2
    assert len(server.memories) == 2


def test_own_idempotency_key(make_client, server):
    mc = make_client()
    first = mc.memories.add("a", idempotency_key="order-42")
    again = mc.memories.add("a", idempotency_key="order-42")
    assert first.created and not again.created and again.id == first.id
    with pytest.raises(IdempotencyConflictError):
        mc.memories.add("b", idempotency_key="order-42")


def test_list_pages_through_everything(make_client, server):
    server.seed(7)
    mc = make_client()
    contents = [m.content for m in mc.memories.list(page_size=3)]
    assert contents == [f"memory {i}" for i in reversed(range(7))]
    list_requests = [r for r in server.requests_to(MEMORIES) if r.method == "GET"]
    assert [r.url.params.get("cursor") for r in list_requests] == [None, "3", "6"]
    assert all(r.url.params["limit"] == "3" for r in list_requests)


def test_list_is_lazy(make_client, server):
    server.seed(5)
    mc = make_client()
    first = next(iter(mc.memories.list(page_size=2)))
    assert first.content == "memory 4"
    assert len([r for r in server.requests_to(MEMORIES) if r.method == "GET"]) == 1


def test_list_filters_by_metadata(make_client, server):
    server.seed(2, {"source": "chat"})
    server.seed(3, {"source": "email"})
    mc = make_client()
    assert len(list(mc.memories.list(metadata={"source": "chat"}))) == 2
    request = server.requests_to(MEMORIES)[-1]
    assert request.url.params["metadata"] == '{"source":"chat"}'


def test_list_page(make_client, server):
    server.seed(3)
    page = make_client().memories.list_page(limit=2)
    assert len(page.data) == 2 and page.next_cursor == "2"
    last = make_client().memories.list_page(limit=2, cursor=page.next_cursor)
    assert len(last.data) == 1 and last.next_cursor is None


def test_search(make_client, server):
    server.seed(3)
    results = make_client().memories.search("memory", limit=2, rerank=False)
    assert len(results.data) == 2
    assert results.data[0].memory.content == "memory 0"
    assert (results.mode, results.reranked) == ("semantic", False)
    request = server.requests_to("/v1/memories/search")[0]
    assert request.content == b'{"query":"memory","limit":2,"rerank":false}'


def test_context(make_client, server):
    ids = server.seed(2)
    context = make_client().memories.context("what?", max_tokens=100)
    assert context.context == "memory 0 memory 1"
    assert context.sources == tuple(UUID(i) for i in ids)
    assert context.condensed
    request = server.requests_to("/v1/memories/context")[0]
    assert request.content == b'{"query":"what?","max_tokens":100}'


def test_get_cannot_reach_another_path(make_client, server):
    with pytest.raises(NotFoundError):
        make_client().memories.get("../auth/token")
    assert server.requests[-1].url.raw_path == b"/v1/memories/..%2Fauth%2Ftoken"


def test_user_agent(make_client, server):
    from memcisive_client import __version__  # bumped every release; equal to the package's (core test)

    make_client().memories.list_page()
    assert server.requests[-1].headers["user-agent"].startswith(f"memcisive-client/{__version__} python/")


# ---- client -----------------------------------------------------------------------------


def test_environment_settings(monkeypatch, server):
    monkeypatch.setenv("MEMCISIVE_API_KEY", API_KEY)
    monkeypatch.setenv("MEMCISIVE_BASE_URL", BASE_URL + "/")
    with Memcisive(http_client=httpx2.Client(
            transport=httpx2.MockTransport(server.handle))) as mc:
        mc.memories.list_page()
    assert str(server.requests[0].url) == BASE_URL + TOKEN_PATH


def test_missing_settings_raise(monkeypatch):
    monkeypatch.delenv("MEMCISIVE_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        Memcisive(base_url=BASE_URL)


def test_own_http_client_is_closed_and_a_given_one_is_not():
    owned = Memcisive(API_KEY, base_url=BASE_URL)
    with owned:
        pass
    assert owned._http.is_closed
    given = httpx2.Client()
    with Memcisive(API_KEY, base_url=BASE_URL, http_client=given):
        pass
    assert not given.is_closed
    given.close()


def test_repr_hides_the_key():
    mc = Memcisive(API_KEY, base_url=BASE_URL)
    assert API_KEY not in repr(mc) and BASE_URL in repr(mc)
    mc.close()


def test_base_url_prefix_is_kept(server):
    http = httpx2.Client(transport=httpx2.MockTransport(server.handle))
    with Memcisive(API_KEY, base_url="https://proxy.test/memcisive", http_client=http) as mc:
        with pytest.raises(AuthenticationError):  # the fake server doesn't know the prefix
            mc.memories.list_page()
    assert str(server.requests[0].url) == "https://proxy.test/memcisive/v1/auth/token"


def test_unsendable_header_is_not_retried_and_not_echoed(make_client, server, clock):
    from memcisive_client import MemcisiveError

    mc = make_client()
    with pytest.raises(MemcisiveError) as caught:
        mc.memories.add("x", idempotency_key="secret-ish\nvalue")
    error = caught.value
    assert type(error) is MemcisiveError
    assert "secret-ish" not in str(error) and "header value is invalid" in str(error)
    assert error.__cause__ is None and error.__context__ is None  # the chain quotes the header
    assert clock.sleeps == []
    assert server.requests_to(MEMORIES) == []
