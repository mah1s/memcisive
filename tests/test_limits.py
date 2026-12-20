"""Per-client rate limits and quotas (memcisive.limits, `memcisive set-limits`)."""

import logging
from datetime import UTC, datetime

import psycopg
import pytest
from prometheus_client import REGISTRY

from conftest import add_memory, bearer, get_token
from fakes import ConceptEmbedder, FakeLLM, FakeReranker
from memcisive import config, db, limits
from memcisive.cli import run
from memcisive.limits import ClientLimits, LimitStore, RateLimiter, seconds_until_next_month
from memcisive.main import check_startup
from memcisive.memories.context import Condenser, get_condenser
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.worker import Worker, get_embedding_jobs


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """Read limits and usage on every request, so tests see changes at once."""
    monkeypatch.setattr(limits, "CACHE_SECONDS", 0.0)


@pytest.fixture
def api(client):
    client.embedder = ConceptEmbedder()
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        client.embedder, db.get_pool())
    client.app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        FakeReranker(), db.get_pool())
    client.app.dependency_overrides[get_condenser] = lambda: Condenser(FakeLLM(), db.get_pool())
    return client


@pytest.fixture
def tokens(api, store):
    return {name: get_token(api, store.create(name)) for name in ("alice", "bob")}


def listing(api, token):
    return api.get("/v1/memories", headers=bearer(token))


def context(api, token):
    return api.post("/v1/memories/context", json={"query": "Does she like green tea?"},
                    headers=bearer(token))


def metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


# ---- settings ---------------------------------------------------------------------------


def test_defaults():
    assert (config.get_rate_limit(), config.get_context_rate_limit()) == (600, 60)


@pytest.mark.parametrize("name", ["MEMCISIVE_RATE_LIMIT", "MEMCISIVE_CONTEXT_RATE_LIMIT"])
@pytest.mark.parametrize("raw", ["-1", "lots", "1.5"])
def test_invalid_settings_stop_the_server(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    with pytest.raises(RuntimeError, match=f"{name} must be a whole number"):
        check_startup()


# ---- the rate limiter ---------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [5000.0]
    monkeypatch.setattr(limits.time, "monotonic", lambda: now[0])
    return now


def test_bursts_up_to_the_limit_then_refills_evenly(clock):
    limiter = RateLimiter()
    assert [limiter.take("a", "requests", 3) for _ in range(3)] == [0, 0, 0]
    assert limiter.take("a", "requests", 3) == pytest.approx(20.0)  # 3 per minute: 1 per 20 s
    clock[0] += 20
    assert limiter.take("a", "requests", 3) == 0
    assert limiter.take("a", "requests", 3) > 0


def test_buckets_are_per_client_and_kind(clock):
    limiter = RateLimiter()
    limiter.take("a", "requests", 1)
    assert limiter.take("a", "requests", 1) > 0
    assert limiter.take("b", "requests", 1) == 0
    assert limiter.take("a", "context", 1) == 0


def test_idle_buckets_are_forgotten(clock):
    limiter = RateLimiter()
    limiter.take("a", "requests", 1)
    clock[0] += RateLimiter.IDLE_SECONDS + 1
    limiter.take("b", "requests", 1)
    assert list(limiter._buckets) == [("b", "requests")]


# ---- rate limits on the API ------------------------------------------------------------------


def test_requests_over_the_rate_get_429_with_retry_after(api, tokens, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "3")
    before = metric("memcisive_rate_limited_total", bucket="requests")
    assert [listing(api, tokens["alice"]).status_code for _ in range(3)] == [200] * 3
    r = listing(api, tokens["alice"])
    assert r.status_code == 429
    assert r.json() == {
        "error": "rate_limited",
        "error_description": "Too many requests: at most 3 per minute for this client.",
        "details": {"limit": 3, "window": "minute", "bucket": "requests"}}
    assert 1 <= int(r.headers["retry-after"]) <= 20 and r.headers["x-request-id"]
    assert listing(api, tokens["bob"]).status_code == 200  # per client
    assert metric("memcisive_rate_limited_total", bucket="requests") == before + 1


def test_every_data_endpoint_counts(api, tokens, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "2")
    add_memory(api, tokens["alice"], {"content": "tea"})
    api.post("/v1/memories/search", json={"query": "tea"}, headers=bearer(tokens["alice"]))
    assert add_memory(api, tokens["alice"], {"content": "tea"}).status_code == 429


def test_health_and_token_requests_are_not_limited(api, store, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "1")
    key = store.create("carol")
    assert all(api.get("/health").status_code == 200 for _ in range(3))
    assert all(get_token(api, key) for _ in range(3))


def test_context_has_its_own_lower_rate(api, tokens, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_CONTEXT_RATE_LIMIT", "2")
    assert [context(api, tokens["alice"]).status_code for _ in range(2)] == [200, 200]
    r = context(api, tokens["alice"])
    assert r.status_code == 429 and r.json()["details"]["bucket"] == "context"
    assert listing(api, tokens["alice"]).status_code == 200


def test_zero_means_no_limit(api, tokens, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "0")
    monkeypatch.setattr(config, "DEFAULT_RATE_LIMIT", 1)  # would bite if 0 weren't "off"
    assert all(listing(api, tokens["alice"]).status_code == 200 for _ in range(5))


def test_per_client_overrides(api, tokens, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "2")
    LimitStore(db.get_pool()).set("alice", requests_per_minute=0)  # no limit for alice
    LimitStore(db.get_pool()).set("bob", requests_per_minute=1)
    assert all(listing(api, tokens["alice"]).status_code == 200 for _ in range(4))
    assert [listing(api, tokens["bob"]).status_code for _ in range(2)] == [200, 429]


def test_overrides_are_cached(api, tokens, monkeypatch):
    monkeypatch.setattr(limits, "CACHE_SECONDS", 60.0)
    listing(api, tokens["alice"])  # reads alice's (default) limits
    LimitStore(db.get_pool()).set("alice", requests_per_minute=1)
    assert listing(api, tokens["alice"]).status_code == 200  # still cached
    limits.limit_cache.reset()  # i.e. a minute later
    listing(api, tokens["alice"])
    assert listing(api, tokens["alice"]).status_code == 429


def test_unreadable_limits_fall_back_to_defaults(api, tokens, monkeypatch, caplog):
    def broken(self, client_id):
        raise psycopg.OperationalError("database gone")

    monkeypatch.setattr(LimitStore, "get", broken)
    monkeypatch.setenv("MEMCISIVE_RATE_LIMIT", "1")
    with caplog.at_level(logging.WARNING):
        assert listing(api, tokens["alice"]).status_code == 200
        assert listing(api, tokens["alice"]).status_code == 429  # the default still applies
    assert "could not be read, using defaults" in caplog.text


# ---- quotas -----------------------------------------------------------------------------------


def test_memory_quota(api, tokens):
    LimitStore(db.get_pool()).set("alice", max_memories=2)
    assert [add_memory(api, tokens["alice"], {"content": f"m{i}"}).status_code
            for i in range(2)] == [201, 201]
    r = add_memory(api, tokens["alice"], {"content": "one more"})
    assert r.status_code == 429 and "retry-after" not in r.headers
    assert r.json()["error"] == "quota_exceeded"
    assert r.json()["details"] == {"quota": "max_memories", "limit": 2, "used": 2}
    assert add_memory(api, tokens["bob"], {"content": "bob's"}).status_code == 201
    assert listing(api, tokens["alice"]).status_code == 200  # reading still works


def test_memory_quota_holds_while_usage_is_cached(api, tokens, monkeypatch):
    monkeypatch.setattr(limits, "CACHE_SECONDS", 60.0)
    LimitStore(db.get_pool()).set("alice", max_memories=1)
    assert add_memory(api, tokens["alice"], {"content": "first"}).status_code == 201
    r = add_memory(api, tokens["alice"], {"content": "second"})
    assert r.status_code == 429 and r.json()["error"] == "quota_exceeded"


def test_deleting_memories_frees_the_quota(api, tokens):
    LimitStore(db.get_pool()).set("alice", max_memories=1)
    memory = add_memory(api, tokens["alice"], {"content": "first"}).json()
    api.delete(f"/v1/memories/{memory['id']}", headers=bearer(tokens["alice"]))
    assert add_memory(api, tokens["alice"], {"content": "second"}).status_code == 201


def embed_all(api):
    worker = Worker(get_embedding_jobs(), api.embedder, concurrency=4)
    while worker.run_once():
        pass


def test_embedding_token_quota(api, tokens):
    LimitStore(db.get_pool()).set("alice", embed_tokens_per_month=5)
    add_memory(api, tokens["alice"], {"content": "She drinks green tea every single day."})
    embed_all(api)  # 7 words = 7 tokens with the fake embedder
    r = add_memory(api, tokens["alice"], {"content": "more"})
    assert r.status_code == 429 and r.json()["details"]["quota"] == "embed_tokens_per_month"
    assert 1 <= int(r.headers["retry-after"]) <= 31 * 86400


def test_condensing_token_quota(api, tokens):
    add_memory(api, tokens["alice"], {"content": "She drinks green tea."})
    embed_all(api)
    LimitStore(db.get_pool()).set("alice", condense_tokens_per_month=10)
    before = metric("memcisive_quota_exceeded_total", quota="condense_tokens_per_month")
    assert context(api, tokens["alice"]).status_code == 200  # uses more than 10 tokens
    r = context(api, tokens["alice"])
    assert r.status_code == 429 and r.json()["details"]["quota"] == "condense_tokens_per_month"
    assert api.post("/v1/memories/search", json={"query": "tea"},
                    headers=bearer(tokens["alice"])).status_code == 200
    assert metric("memcisive_quota_exceeded_total", quota="condense_tokens_per_month") == before + 1


def test_condensing_quota_holds_while_usage_is_cached(api, tokens, monkeypatch):
    """Found live: the second /context within a minute passed on the cached usage."""
    monkeypatch.setattr(limits, "CACHE_SECONDS", 60.0)
    LimitStore(db.get_pool()).set("alice", condense_tokens_per_month=1)  # before it's cached
    add_memory(api, tokens["alice"], {"content": "She drinks green tea."})
    embed_all(api)
    assert context(api, tokens["alice"]).status_code == 200
    r = context(api, tokens["alice"])
    assert r.status_code == 429 and r.json()["details"]["quota"] == "condense_tokens_per_month"


@pytest.mark.parametrize("now, seconds", [
    (datetime(2026, 12, 31, 23, 59, 0, tzinfo=UTC), 60),
    (datetime(2027, 2, 1, 0, 0, 0, tzinfo=UTC), 28 * 86400),
    (datetime(2027, 1, 15, 12, 0, 0, tzinfo=UTC), 16 * 86400 + 12 * 3600),
])
def test_seconds_until_next_month(now, seconds):
    assert seconds_until_next_month(now) == seconds


# ---- the store ----------------------------------------------------------------------------------


def test_store_keeps_other_overrides_and_clears_with_none(store):
    store.create("alice")
    limit_store = LimitStore(db.get_pool())
    assert limit_store.get("alice") == ClientLimits()
    limit_store.set("alice", requests_per_minute=10, max_memories=100)
    limit_store.set("alice", requests_per_minute=None)
    assert limit_store.get("alice") == ClientLimits(max_memories=100)


@pytest.mark.parametrize("changes, message", [
    ({"requests_per_minute": -1}, "0 or more"),
    ({"max_memories": 0}, "positive"),
    ({"bogus": 1}, "Unknown limit"),
])
def test_store_validates(store, changes, message):
    store.create("alice")
    with pytest.raises(ValueError, match=message):
        LimitStore(db.get_pool()).set("alice", **changes)


def test_store_needs_a_client():
    with pytest.raises(ValueError, match="No client 'ghost'"):
        LimitStore(db.get_pool()).set("ghost", max_memories=1)


def test_limits_are_deleted_with_the_client(store):
    store.create("alice")
    LimitStore(db.get_pool()).set("alice", max_memories=5)
    store.delete("alice")
    with db.get_pool().connection() as conn:
        assert conn.execute("SELECT count(*) FROM client_limits").fetchone()[0] == 0


# ---- memcisive set-limits ----------------------------------------------------------------------------


def test_set_limits_shows_the_defaults(store, capsys):
    store.create("alice")
    assert run(["set-limits", "alice"]) == 0
    out = capsys.readouterr().out
    assert "requests          600 per minute (server default)" in out
    assert "context requests  60 per minute (server default)" in out
    assert "memories          no quota; 0 stored" in out


def test_set_limits_changes_and_reports(store, capsys):
    store.create("alice")
    assert run(["set-limits", "alice", "--rate", "100", "--context-rate", "off",
                "--max-memories", "10,000", "--condense-tokens", "2000000"]) == 0
    out = capsys.readouterr().out
    assert "requests          100 per minute (set)" in out
    assert "context requests  no limit (set)" in out
    assert "memories          10,000; 0 stored" in out
    assert "condense tokens   2,000,000; 0 this month" in out
    assert "Changes apply on every API server within" in out
    run(["list-clients"])
    assert "limits=rate:100,context-rate:off,max-memories:10000,condense-tokens:2000000" in \
        capsys.readouterr().out
    run(["set-limits", "alice", "--rate", "default", "--max-memories", "none",
         "--context-rate", "default", "--condense-tokens", "none"])
    run(["list-clients"])
    assert "limits=default" in capsys.readouterr().out


@pytest.mark.parametrize("argv, message", [
    (["--rate", "0"], "--rate must be a positive number, off or default"),
    (["--rate", "fast"], "--rate must be"),
    (["--max-memories", "off"], "--max-memories must be a positive number or none"),
])
def test_set_limits_rejects_bad_values(store, capsys, argv, message):
    store.create("alice")
    assert run(["set-limits", "alice", *argv]) == 1
    assert message in capsys.readouterr().err


def test_set_limits_unknown_client(capsys):
    assert run(["set-limits", "ghost"]) == 1
    assert "No client 'ghost'" in capsys.readouterr().err
