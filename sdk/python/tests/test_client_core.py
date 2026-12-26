"""The shared core without transport: settings, calls, replies, errors, retries, tokens."""

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from memcisive_client import _core, errors
from memcisive_client.models import (
    AddedMemory,
    Context,
    Memory,
    MemoryPage,
    SearchResults,
    Token,
)

KEY = "memcisive_abc"


def settings(**overrides):
    args = dict(api_key=KEY, base_url="https://m.example", scopes=None, timeout=30.0,
                connect_timeout=5.0, max_retries=3, environ={})
    args.update(overrides)
    return _core.resolve_settings(**args)


# ---- settings -----------------------------------------------------------------------


def test_settings_from_arguments():
    s = settings(base_url=" https://m.example/prefix/ ", scopes="memory:read")
    assert s.base_url == "https://m.example/prefix"
    assert s.scopes == ("memory:read",)
    assert KEY not in repr(s)


def test_settings_from_environment():
    env = {"MEMCISIVE_API_KEY": KEY, "MEMCISIVE_BASE_URL": "http://localhost:8282"}
    s = settings(api_key=None, base_url=None, environ=env)
    assert (s.api_key, s.base_url) == (KEY, "http://localhost:8282")


def test_arguments_win_over_environment():
    env = {"MEMCISIVE_API_KEY": "memcisive_env", "MEMCISIVE_BASE_URL": "https://env.example"}
    s = settings(environ=env)
    assert (s.api_key, s.base_url) == (KEY, "https://m.example")


@pytest.mark.parametrize("overrides, message", [
    ({"api_key": None}, "No API key"),
    ({"api_key": ""}, "No API key"),
    ({"api_key": "memai_old"}, "must start with 'memcisive_'"),
    ({"api_key": "eyJhbGciOi.token"}, "must start with 'memcisive_'"),
    ({"base_url": None}, "No server address"),
    ({"base_url": "memcisive.example"}, "https:// or http://"),
    ({"base_url": "https://m.example/v1/"}, "must not include /v1"),
    ({"scopes": []}, "scopes must not be empty"),
    ({"timeout": 0}, "positive"),
    ({"connect_timeout": -1}, "positive"),
    ({"max_retries": -1}, "max_retries"),
    ({"max_retries": True}, "max_retries"),
    ({"max_retries": 1.5}, "max_retries"),
])
def test_invalid_settings_fail_early(overrides, message):
    with pytest.raises(errors.ConfigurationError, match=message):
        settings(**overrides)


# ---- calls ----------------------------------------------------------------------------


def test_add_call_sends_only_given_fields_and_a_key():
    call = _core.add_call("hello", None, None)
    assert (call.method, call.path, call.body) == ("POST", "/v1/memories", {"content": "hello"})
    UUID(call.headers["Idempotency-Key"])  # generated
    assert _core.add_call("hello", None, None).headers != call.headers  # one per add
    given = _core.add_call("hi", {"a": 1}, "my-key")
    assert given.body == {"content": "hi", "metadata": {"a": 1}}
    assert given.headers == {"Idempotency-Key": "my-key"}


def test_memory_ids_cannot_change_the_path():
    assert _core.get_call("../auth/token").path == "/v1/memories/..%2Fauth%2Ftoken"
    memory_id = uuid4()
    assert _core.delete_call(memory_id).path == f"/v1/memories/{memory_id}"


def test_list_call_params():
    assert _core.list_call(None, None, None).params is None
    call = _core.list_call(5, "abc", {"source": "chät"})
    assert call.params == {"limit": "5", "cursor": "abc", "metadata": '{"source":"chät"}'}


def test_search_and_context_send_only_given_fields():
    assert _core.search_call("q", None, None, None).body == {"query": "q"}
    assert _core.search_call("q", 3, {"a": 1}, False).body == {
        "query": "q", "limit": 3, "metadata": {"a": 1}, "rerank": False}
    assert _core.context_call("q", None, None, None, None).body == {"query": "q"}
    assert _core.context_call("q", 100, 5, None, True).body == {
        "query": "q", "max_tokens": 100, "limit": 5, "rerank": True}


def test_token_call_uses_the_key_and_requests_scopes():
    assert _core.token_call(None).auth == "key"
    assert _core.token_call(None).body is None
    assert _core.token_call(("memory:read",)).body == {"scope": "memory:read"}


def test_request_headers():
    call = _core.add_call("x", None, "k")
    headers = _core.request_headers(call, "tok", "rid")
    assert headers == {"Idempotency-Key": "k", "Authorization": "Bearer tok",
                       "X-Request-ID": "rid", "Accept": "application/json"}


# ---- replies --------------------------------------------------------------------------

MEMORY = {
    "id": "6f1c2a52-8a6e-4d0a-9d55-1b1fb0f9b1aa", "client_id": "alice", "content": "Hi",
    "metadata": {"a": [1, 2]}, "status": "ready", "created_at": "2026-12-21T10:00:00.123456Z",
    "future_field": "ignored",
}


def reply(status=200, body=None, headers=None, raw=None):
    content = raw if raw is not None else json.dumps(body).encode()
    return _core.Reply(status, headers or {}, content, "rid-1")


def test_replies_parse_into_models():
    added = _core.parse_reply(_core.add_call("Hi", None, None), reply(201, MEMORY))
    assert isinstance(added, AddedMemory) and added.created
    assert added.id == UUID(MEMORY["id"])
    assert added.created_at == datetime(2026, 12, 21, 10, 0, 0, 123456, tzinfo=timezone.utc)
    again = _core.parse_reply(_core.add_call("Hi", None, None), reply(200, MEMORY))
    assert not again.created

    page = _core.parse_reply(_core.list_call(None, None, None),
                             reply(body={"data": [MEMORY], "next_cursor": None}))
    assert page == MemoryPage(data=(Memory.from_dict(MEMORY),), next_cursor=None)

    results = _core.parse_reply(_core.search_call("q", None, None, None), reply(body={
        "data": [{"memory": MEMORY, "score": 1, "match": "Hi"}], "mode": "keyword",
        "reranked": False}))
    assert isinstance(results, SearchResults)
    assert (results.data[0].score, results.mode) == (1.0, "keyword")

    context = _core.parse_reply(_core.context_call("q", None, None, None, None), reply(body={
        "context": "c", "sources": [MEMORY["id"]], "condensed": True, "mode": "semantic",
        "reranked": True}))
    assert context == Context("c", (UUID(MEMORY["id"]),), True, "semantic", True)

    assert _core.parse_reply(_core.delete_call("x"), reply(204, raw=b"")) is None


def test_to_dict_gives_the_api_shape():
    memory = Memory.from_dict(MEMORY)
    expected = {k: v for k, v in MEMORY.items() if k != "future_field"}
    expected["created_at"] = "2026-12-21T10:00:00.123456+00:00"
    assert memory.to_dict() == expected
    context = Context("c", (UUID(MEMORY["id"]),), True, "semantic", False)
    assert context.to_dict()["sources"] == [MEMORY["id"]]
    json.dumps(context.to_dict())


def test_models_are_frozen():
    memory = Memory.from_dict(MEMORY)
    with pytest.raises(AttributeError):
        memory.content = "changed"


def test_token_repr_hides_the_token():
    token = Token("secret-jwt", 900, "memory:read")
    assert "secret-jwt" not in repr(token)


@pytest.mark.parametrize("raw", [b"<html>ok</html>", b'{"unexpected": 1}', b"[]",
                                 b'{"data": [{"id": "not-a-uuid"}], "next_cursor": null}'])
def test_unreadable_success_replies(raw):
    with pytest.raises(errors.UnexpectedResponseError) as caught:
        _core.parse_reply(_core.list_call(None, None, None), reply(raw=raw))
    assert caught.value.request_id == "rid-1"


# ---- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize("status, code, cls", [
    (400, "invalid_scope", errors.BadRequestError),
    (401, "invalid_client", errors.AuthenticationError),
    (401, "invalid_token", errors.AuthenticationError),
    (403, "insufficient_scope", errors.PermissionDeniedError),
    (404, "not_found", errors.NotFoundError),
    (409, "conflict", errors.ConflictError),
    (409, "idempotency_conflict", errors.IdempotencyConflictError),
    (413, "payload_too_large", errors.BadRequestError),
    (422, "invalid_request", errors.ValidationError),
    (429, "rate_limited", errors.RateLimitError),
    (429, "quota_exceeded", errors.QuotaExceededError),
    (500, "server_error", errors.ServerError),
    (502, "bad_gateway", errors.ServerError),
    (503, "service_unavailable", errors.ServiceUnavailableError),
    (418, "teapot", errors.BadRequestError),
])
def test_error_classes(status, code, cls):
    error = _core.error_from_reply(reply(status, {
        "error": code, "error_description": "Because.", "details": {"x": 1}}))
    assert type(error) is cls
    assert (error.status_code, error.code, error.description, error.details,
            error.request_id) == (status, code, "Because.", {"x": 1}, "rid-1")
    assert "Because." in str(error) and "rid-1" in str(error)


def test_quota_is_not_a_rate_limit():
    assert not issubclass(errors.QuotaExceededError, errors.RateLimitError)


@pytest.mark.parametrize("status, raw, cls, code", [
    (502, b"<html>Bad Gateway</html>", errors.ServerError, "bad_gateway"),
    (429, b"", errors.RateLimitError, "rate_limited"),
    (404, b'{"detail": "x"}', errors.NotFoundError, "not_found"),
    (599, b"", errors.ServerError, "error"),
])
def test_errors_not_in_memcisive_format(status, raw, cls, code):
    error = _core.error_from_reply(reply(status, raw=raw))
    assert type(error) is cls
    assert (error.code, error.description) == (code, f"HTTP {status}")


def test_retry_after_is_read():
    error = _core.error_from_reply(reply(429, {"error": "rate_limited", "error_description": "x"},
                                         headers={"retry-after": "7"}))
    assert error.retry_after == 7.0


def test_parse_retry_after():
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    assert _core.parse_retry_after("5", now) == 5.0
    assert _core.parse_retry_after(" 0.5 ", now) == 0.5
    assert _core.parse_retry_after("-3", now) == 0.0
    later = (now + timedelta(seconds=90)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    assert _core.parse_retry_after(later, now) == 90.0
    for value in (None, "", "soon", "nan", "inf"):
        assert _core.parse_retry_after(value, now) is None


# ---- retries --------------------------------------------------------------------------


def status_error(status, code, retry_after=None):
    return _core.error_from_reply(reply(status, {"error": code, "error_description": "x"},
                                        headers={"retry-after": retry_after} if retry_after else {}))


def connection_error():
    return _core.connection_error(OSError("refused"), "rid", timed_out=False)


def wait(error, attempt=0, max_retries=3, random=0.0):
    return _core.retry_wait(error, attempt, max_retries, lambda: random)


@pytest.mark.parametrize("error", [
    status_error(429, "rate_limited"), status_error(502, "bad_gateway"),
    status_error(503, "service_unavailable"), status_error(504, "gateway_timeout"),
    connection_error(), _core.connection_error(TimeoutError(), "rid", timed_out=True),
], ids=["429", "502", "503", "504", "connection", "timeout"])
def test_retried(error):
    assert wait(error) == 0.5


@pytest.mark.parametrize("error", [
    status_error(429, "quota_exceeded"), status_error(429, "quota_exceeded", "30"),
    status_error(500, "server_error"), status_error(400, "invalid_request"),
    status_error(401, "invalid_token"), status_error(403, "insufficient_scope"),
    status_error(404, "not_found"), status_error(409, "idempotency_conflict"),
    status_error(422, "invalid_request"), status_error(413, "payload_too_large"),
    errors.UnexpectedResponseError("x", status_code=200, request_id="r"),
], ids=lambda e: getattr(e, "code", type(e).__name__))
def test_not_retried(error):
    assert wait(error) is None


def test_backoff_doubles_up_to_the_cap_with_jitter():
    error = connection_error()
    assert [wait(error, n, max_retries=10) for n in range(7)] == [0.5, 1, 2, 4, 8, 8, 8]
    assert wait(error, 2, random=1.0) == 2 * 0.75  # jitter only shortens waits


def test_retries_stop_after_max_retries():
    error = connection_error()
    assert wait(error, attempt=2, max_retries=3) is not None
    assert wait(error, attempt=3, max_retries=3) is None
    assert wait(error, attempt=0, max_retries=0) is None


def test_retry_after_is_honoured_up_to_a_minute():
    assert wait(status_error(429, "rate_limited", "20")) == 20.0
    assert wait(status_error(503, "service_unavailable", "60")) == 60.0
    assert wait(status_error(429, "rate_limited", "61")) is None


def test_only_refused_access_tokens_are_refreshed():
    data_call, token_call = _core.get_call("x"), _core.token_call(None)
    assert _core.should_refresh(data_call, status_error(401, "invalid_token"))
    assert not _core.should_refresh(token_call, status_error(401, "invalid_token"))
    assert not _core.should_refresh(data_call, status_error(401, "invalid_client"))
    assert not _core.should_refresh(data_call, status_error(403, "insufficient_scope"))


# ---- tokens ---------------------------------------------------------------------------


def test_token_is_replaced_before_it_expires():
    now = [100.0]
    cache = _core.TokenCache(lambda: now[0])
    assert cache.current() is None
    cache.store(Token("a", 900, "s"), requested_at=100.0)
    now[0] = 100 + 900 - 60 - 0.001  # 60 s margin for a 15-minute token
    assert cache.current() == "a"
    now[0] += 0.001
    assert cache.current() is None


def test_short_tokens_get_a_tenth_of_their_lifetime_as_margin():
    now = [0.0]
    cache = _core.TokenCache(lambda: now[0])
    cache.store(Token("a", 60, "s"), requested_at=0.0)
    now[0] = 53.9
    assert cache.current() == "a"
    now[0] = 54.0
    assert cache.current() is None


def test_invalidate_only_forgets_the_same_token():
    cache = _core.TokenCache(lambda: 0.0)
    cache.store(Token("new", 900, "s"), requested_at=0.0)
    cache.invalidate("old")  # another call already replaced it
    assert cache.current() == "new"
    cache.invalidate("new")
    assert cache.current() is None


@pytest.mark.parametrize("bad_key", ["memcisive_abc\nmemcisive_", "memcisive_ab cd",
                                     "memcisive_abc\x00", "memcisive_ä", "memcisive_"])
def test_malformed_keys_are_refused_without_echoing_them(bad_key):
    with pytest.raises(errors.ConfigurationError) as caught:
        settings(api_key=bad_key)
    assert bad_key.strip() not in str(caught.value) or bad_key.strip() == "memcisive_"
    assert "abc" not in str(caught.value) and "ab cd" not in str(caught.value)


def test_surrounding_whitespace_is_tolerated():
    assert settings(api_key=f"  {KEY}\n").api_key == KEY  # e.g. read from a file


def test_version_matches_the_package_metadata():
    # __version__ (used in the User-Agent) and pyproject.toml must be bumped together.
    from importlib.metadata import version

    from memcisive_client import __version__

    assert version("memcisive-client") == __version__
