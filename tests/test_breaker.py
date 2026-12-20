"""Circuit breakers (memcisive.breaker) and the /context deadline."""

import logging
import time

import httpx2 as httpx
import pytest

from conftest import add_memory, bearer, get_token
from fakes import (
    ConceptEmbedder,
    FakeLLM,
    FakeReranker,
    configuration,
    rejected,
    transient,
)
from memcisive import breaker as breaker_module
from memcisive import db, llm
from memcisive.breaker import FAILURE_THRESHOLD, OPEN_SECONDS, CircuitBreaker, breaker_for
from memcisive.llm import LLMError
from memcisive.memories.context import MIN_LLM_SECONDS, Condenser, get_condenser
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.memories.routes import CONTEXT_DEADLINE_SECONDS
from memcisive.rerank import RerankError
from memcisive.worker import Worker, get_embedding_jobs
from prometheus_client import REGISTRY
from test_context import hit
from test_llm import client as anthropic_client
from test_llm import message


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(breaker_module.time, "monotonic", lambda: now[0])
    return now


def metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def fail(b, times, kind="transient"):
    for _ in range(times):
        assert b.allow()
        b.record(kind)


# ---- the breaker --------------------------------------------------------------------------


def test_opens_after_consecutive_failures(clock):
    b = CircuitBreaker("svc")
    fail(b, FAILURE_THRESHOLD - 1)
    assert b.state == "closed"
    fail(b, 1)
    assert b.state == "open" and not b.allow()


def test_a_success_resets_the_count(clock):
    b = CircuitBreaker("svc")
    fail(b, FAILURE_THRESHOLD - 1)
    b.record(None)
    fail(b, FAILURE_THRESHOLD - 1)
    assert b.state == "closed"


def test_configuration_errors_count_input_errors_do_not(clock):
    b = CircuitBreaker("svc")
    fail(b, 10, "input")
    assert b.state == "closed"
    fail(b, FAILURE_THRESHOLD, "configuration")
    assert b.state == "open"


def test_probe_after_the_open_period(clock):
    b = CircuitBreaker("svc")
    fail(b, FAILURE_THRESHOLD)
    clock[0] += OPEN_SECONDS - 1
    assert not b.allow()
    clock[0] += 1
    assert b.state == "half_open"
    assert b.allow()  # the probe
    assert not b.allow()  # one probe at a time
    b.record(None)
    assert b.state == "closed" and b.allow()


def test_a_failed_probe_opens_it_again(clock):
    b = CircuitBreaker("svc")
    fail(b, FAILURE_THRESHOLD)
    clock[0] += OPEN_SECONDS
    assert b.allow()
    b.record("transient")
    assert b.state == "open" and not b.allow()
    clock[0] += OPEN_SECONDS
    assert b.allow()


def test_an_inconclusive_probe_lets_the_next_request_probe(clock):
    b = CircuitBreaker("svc")
    fail(b, FAILURE_THRESHOLD)
    clock[0] += OPEN_SECONDS
    assert b.allow()
    b.record("other")  # e.g. an unexpected exception
    assert b.state == "half_open" and b.allow()


def test_state_and_skips_are_measured(clock):
    b = CircuitBreaker("metric-svc")
    assert metric("memcisive_breaker_state", service="metric-svc") == 0
    fail(b, FAILURE_THRESHOLD)
    assert metric("memcisive_breaker_state", service="metric-svc") == 1
    before = metric("memcisive_outside_calls_skipped_total", service="metric-svc")
    b.allow()
    b.allow()
    assert metric("memcisive_outside_calls_skipped_total", service="metric-svc") == before + 2
    clock[0] += OPEN_SECONDS
    b.state
    assert metric("memcisive_breaker_state", service="metric-svc") == 2


def test_opening_is_logged_once_and_skips_once_a_minute(clock, caplog):
    b = CircuitBreaker("log-svc")
    with caplog.at_level(logging.INFO, logger="memcisive.breaker"):
        fail(b, FAILURE_THRESHOLD)
        for _ in range(20):
            b.allow()
        clock[0] += OPEN_SECONDS
        b.allow()
        b.record(None)
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "log-svc failed 5 times in a row: breaker open, calls skipped for 30 s",
        "log-svc is failing: call skipped, falling back (breaker open)",
        "log-svc answers again: breaker closed",
    ]


def test_one_breaker_per_service():
    assert breaker_for("bedrock_embed") is breaker_for("bedrock_embed")
    assert breaker_for("bedrock_embed") is not breaker_for("anthropic")


# ---- search and context -------------------------------------------------------------------


@pytest.fixture
def api(client):
    client.embedder, client.reranker = ConceptEmbedder(), FakeReranker()
    client.llm = FakeLLM()
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        client.embedder, db.get_pool())
    client.app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        client.reranker, db.get_pool())
    client.app.dependency_overrides[get_condenser] = lambda: Condenser(client.llm, db.get_pool())
    return client


@pytest.fixture
def token(api, store):
    token = get_token(api, store.create("alice"))
    add_memory(api, token, {"content": "She drinks green tea."})
    worker = Worker(get_embedding_jobs(), api.embedder, concurrency=2)
    while worker.run_once():
        pass
    return token


def search(api, token):
    r = api.post("/v1/memories/search", json={"query": "green tea"}, headers=bearer(token))
    assert r.status_code == 200, r.json()
    return r.json()


def context(api, token):
    return api.post("/v1/memories/context", json={"query": "Does she like green tea?"},
                    headers=bearer(token)).json()


def test_failing_query_embedding_is_skipped_once_the_breaker_opens(api, token, clock):
    calls = len(api.embedder.calls)
    api.embedder.fail_next(*[transient()] * FAILURE_THRESHOLD)
    for _ in range(FAILURE_THRESHOLD):
        assert search(api, token)["mode"] == "keyword"
    assert len(api.embedder.calls) == calls + FAILURE_THRESHOLD
    result = search(api, token)
    assert result["mode"] == "keyword" and len(result["data"]) == 1  # found by keyword
    assert len(api.embedder.calls) == calls + FAILURE_THRESHOLD  # not called
    clock[0] += OPEN_SECONDS
    assert search(api, token)["mode"] == "semantic"  # the probe succeeded
    assert breaker_for("bedrock_embed").state == "closed"


def test_a_refused_key_opens_the_breaker_too(api, token, clock):
    api.embedder.fail_next(*[configuration()] * FAILURE_THRESHOLD)
    for _ in range(FAILURE_THRESHOLD):
        search(api, token)
    assert breaker_for("bedrock_embed").state == "open"


def test_rejected_queries_do_not_open_it(api, token):
    api.embedder.fail_next(*[rejected()] * (FAILURE_THRESHOLD + 2))
    for _ in range(FAILURE_THRESHOLD + 2):
        search(api, token)
    assert breaker_for("bedrock_embed").state == "closed"


def test_failing_reranker_is_skipped_once_the_breaker_opens(api, token, clock):
    api.reranker._errors.extend([RerankError("transient", "HTTP 429")] * FAILURE_THRESHOLD)
    for _ in range(FAILURE_THRESHOLD):
        assert search(api, token)["reranked"] is False
    calls = len(api.reranker.calls)
    assert search(api, token)["reranked"] is False
    assert len(api.reranker.calls) == calls
    clock[0] += OPEN_SECONDS
    assert search(api, token)["reranked"] is True


def test_failing_llm_is_skipped_once_the_breaker_opens(api, token, clock):
    api.llm._errors.extend([LLMError("transient", "HTTP 529", 529)] * FAILURE_THRESHOLD)
    for _ in range(FAILURE_THRESHOLD):
        assert context(api, token)["condensed"] is False
    calls = len(api.llm.calls)
    before = metric("memcisive_contexts_total", outcome="uncondensed", reason="breaker_open")
    body = context(api, token)
    assert body["condensed"] is False and body["context"] == "- She drinks green tea."
    assert len(api.llm.calls) == calls
    assert metric("memcisive_contexts_total", outcome="uncondensed",
                  reason="breaker_open") == before + 1
    clock[0] += OPEN_SECONDS
    assert context(api, token)["condensed"] is True


def test_unusable_answers_do_not_open_it(api, token):
    api.llm._answer = lambda q, m: {"context": "x", "memory_ids": []}  # uncited, but answered
    for _ in range(FAILURE_THRESHOLD + 1):
        context(api, token)
    assert breaker_for("anthropic").state == "closed"


def test_breakers_are_per_service(api, token):
    api.embedder.fail_next(*[transient()] * FAILURE_THRESHOLD)
    for _ in range(FAILURE_THRESHOLD):
        search(api, token)
    assert breaker_for("bedrock_embed").state == "open"
    assert search(api, token)["reranked"] is True  # rerank still called
    assert context(api, token)["condensed"] is True


# ---- the /context deadline --------------------------------------------------------------------


def test_the_llm_gets_the_time_left(api, token):
    context(api, token)
    timeout = api.llm.calls[-1]["timeout"]
    assert CONTEXT_DEADLINE_SECONDS - 5 < timeout <= CONTEXT_DEADLINE_SECONDS


def test_no_time_left_means_no_llm_call(caplog):
    llm_ = FakeLLM()
    with caplog.at_level(logging.WARNING):
        result = Condenser(llm_, None).condense(
            "alice", "tea?", [hit("She drinks tea.")], 100,
            deadline=time.monotonic() + MIN_LLM_SECONDS / 2)
    assert (result.condensed, result.reason) == (False, "deadline") and llm_.calls == []
    assert "no time left" in caplog.text


def test_without_a_deadline_the_clients_own_timeout_applies(monkeypatch):
    monkeypatch.setattr("memcisive.memories.context.record_usage_for", lambda *a: None)
    llm_ = FakeLLM()
    Condenser(llm_, None).condense("alice", "tea?", [hit("She drinks tea.")], 100)
    assert llm_.calls[0]["timeout"] is None


def overloaded(calls):
    def handler(request):
        calls.append(request)
        return httpx.Response(529, headers={"retry-after-ms": "1"},
                              json={"type": "error", "error": {"message": "overloaded"}})
    return handler


def test_a_call_with_a_timeout_is_not_retried():
    with_retry, with_deadline = [], []
    with pytest.raises(LLMError):
        anthropic_client(overloaded(with_retry), max_retries=llm.LLM_RETRIES).complete(
            "s", "u", 10)
    with pytest.raises(LLMError):
        anthropic_client(overloaded(with_deadline), max_retries=llm.LLM_RETRIES).complete(
            "s", "u", 10, timeout=5.0)
    assert (len(with_retry), len(with_deadline)) == (2, 1)


def test_a_call_with_a_timeout_still_answers():
    answer = anthropic_client(message("OK")).complete("s", "u", 10, timeout=3.0)
    assert answer.text == "OK"
