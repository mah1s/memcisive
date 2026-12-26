"""Prometheus metrics: settings, the listener, and what each part of memcisive records."""

import socket
import urllib.request

import pytest
from prometheus_client import REGISTRY, generate_latest

from conftest import add_memory, bearer, get_token
from fakes import ConceptEmbedder, FakeEmbedder, FakeLLM, FakeReranker, configuration, transient
from memcisive import config, db, metrics
from memcisive.llm import LLMError
from memcisive.memories.context import Condenser, get_condenser
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.rerank import RerankError
from memcisive.worker import Worker, get_embedding_jobs
from test_embeddings import bedrock_error, embedder as bedrock_embedder, titan_ok


def value(name, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


class Delta:
    """How much a sample grew while the block ran."""

    def __init__(self, name, **labels):
        self.name, self.labels = name, labels

    def __enter__(self):
        self.before = value(self.name, **self.labels)
        return self

    def __exit__(self, *exc):
        self.value = value(self.name, **self.labels) - self.before
        return False


@pytest.fixture
def api(client):
    embedder, reranker = ConceptEmbedder(), FakeReranker()
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool())
    client.app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        reranker, db.get_pool())
    client.embedder, client.reranker = embedder, reranker
    return client


@pytest.fixture
def token(api, store):
    return get_token(api, store.create("alice-7f3c"))


def embed_all(embedder):
    worker = Worker(get_embedding_jobs(), embedder, concurrency=8)
    while worker.run_once():
        pass


# ---- settings and the listener ------------------------------------------------------------


def test_off_unless_a_port_is_set():
    assert config.get_metrics_port() is None and metrics.start("serve") is None


@pytest.mark.parametrize("raw", ["0", "65536", "http", "-1"])
def test_invalid_ports_are_refused(monkeypatch, raw):
    monkeypatch.setenv("MEMCISIVE_METRICS_PORT", raw)
    with pytest.raises(RuntimeError, match="MEMCISIVE_METRICS_PORT must be a port number"):
        config.get_metrics_port()


def test_host_defaults_to_this_machine_only(monkeypatch):
    assert config.get_metrics_host() == "127.0.0.1"
    monkeypatch.setenv("MEMCISIVE_METRICS_HOST", "0.0.0.0")
    assert config.get_metrics_host() == "0.0.0.0"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_metrics_are_served_on_their_own_port(monkeypatch, api, token):
    port = free_port()
    monkeypatch.setenv("MEMCISIVE_METRICS_PORT", str(port))
    assert metrics.start("serve") == ("127.0.0.1", port)
    api.get("/v1/memories", headers=bearer(token))
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
        text = r.read().decode()
    assert 'memcisive_info{role="serve"} 1.0' in text
    assert 'memcisive_http_requests_total{method="GET",route="/v1/memories",status="200"}' in text
    assert "memcisive_embedding_queue_up 1.0" in text and "memcisive_db_pool_max" in text
    assert "python_gc_objects_collected_total" in text  # standard runtime metrics (process_* on Linux)
    assert api.get("/metrics").status_code == 404  # never on the API port


def test_a_taken_port_fails_loudly(monkeypatch):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setenv("MEMCISIVE_METRICS_PORT", str(taken.getsockname()[1]))
        with pytest.raises(OSError):
            metrics.start("worker")


# ---- HTTP -----------------------------------------------------------------------------------


def test_requests_are_counted_by_route_template_and_status(api, token):
    memory = add_memory(api, token, {"content": "tea"}).json()
    labels = {"method": "GET", "route": "/v1/memories/{memory_id}"}
    with Delta("memcisive_http_requests_total", **labels, status="200") as ok, \
            Delta("memcisive_http_requests_total", **labels, status="404") as missing, \
            Delta("memcisive_http_request_duration_seconds_count", **labels) as timed:
        api.get(f"/v1/memories/{memory['id']}", headers=bearer(token))
        api.get("/v1/memories/0c1ff939-cef5-440d-8896-ee961bd68b36", headers=bearer(token))
    assert (ok.value, missing.value, timed.value) == (1, 1, 2)
    assert value("memcisive_http_requests_in_progress") == 0


def test_labels_never_hold_client_ids_or_queries(api, token):
    # Markers of letters: digits would also match by chance inside metric values, such as
    # timestamps (1.79828961773...e+09 once contained "7731").
    add_memory(api, token, {"content": "secret-tea-qzvxk"})
    api.post("/v1/memories/search", json={"query": "where is qzvxk"}, headers=bearer(token))
    text = generate_latest(REGISTRY).decode()
    assert "alice-7f3c" not in text
    assert "qzvxk" not in text


# ---- search and context -----------------------------------------------------------------------


def search(api, token, **fields):
    return api.post("/v1/memories/search", json={"query": "tea", **fields}, headers=bearer(token))


@pytest.mark.parametrize("setup, fields, labels", [
    (lambda api: None, {}, ("semantic", "reranked")),
    (lambda api: None, {"rerank": False}, ("semantic", "off")),
    (lambda api: api.embedder.fail_next(transient()), {}, ("keyword", "reranked")),
    (lambda api: api.reranker._errors.append(RerankError("transient", "HTTP 429")), {},
     ("semantic", "fallback")),
])
def test_searches_are_counted_by_mode_and_rerank(api, token, setup, fields, labels):
    add_memory(api, token, {"content": "She drinks green tea."})
    embed_all(api.embedder)
    setup(api)
    mode, rerank = labels
    with Delta("memcisive_searches_total", endpoint="search", mode=mode, rerank=rerank) as d:
        assert search(api, token, **fields).status_code == 200
    assert d.value == 1


def test_search_without_a_reranker_counts_as_fallback(client, store):
    token = get_token(client, store.create("bob"))  # development, no Bedrock key
    with Delta("memcisive_searches_total", endpoint="search", mode="keyword", rerank="fallback") as d:
        search(client, token)
    assert d.value == 1


def context(api, token, query="Does she like green tea?"):
    return api.post("/v1/memories/context", json={"query": query}, headers=bearer(token))


@pytest.mark.parametrize("llm, memory, outcome, reason", [
    (FakeLLM(), "She drinks green tea.", "condensed", ""),
    (FakeLLM(), None, "empty", "no_hits"),
    (FakeLLM(answer=lambda q, m: {"context": "", "memory_ids": []}), "He cycles.",
     "empty", "nothing_relevant"),
    (FakeLLM(LLMError("transient", "HTTP 529", 529)), "She drinks green tea.",
     "uncondensed", "llm_error"),
])
def test_contexts_are_counted_by_outcome_and_reason(api, token, llm, memory, outcome, reason):
    api.app.dependency_overrides[get_condenser] = lambda: Condenser(llm, db.get_pool())
    if memory:
        add_memory(api, token, {"content": memory})
        embed_all(api.embedder)
    with Delta("memcisive_contexts_total", outcome=outcome, reason=reason) as d, \
            Delta("memcisive_searches_total", endpoint="context", mode="semantic",
                  rerank="reranked") as searched:
        assert context(api, token).status_code == 200
    assert d.value == 1 and searched.value == 1


def test_context_without_an_llm_counts_as_uncondensed(api, token):
    add_memory(api, token, {"content": "She drinks green tea."})
    with Delta("memcisive_contexts_total", outcome="uncondensed", reason="no_llm") as d:
        context(api, token)
    assert d.value == 1


# ---- outside calls and usage -------------------------------------------------------------------


def test_outside_calls_are_timed_by_outcome():
    ok = bedrock_embedder(titan_ok())
    refused = bedrock_embedder(bedrock_error(403, "AccessDeniedException"))
    with Delta("memcisive_outside_call_duration_seconds_count", service="bedrock_embed",
               outcome="ok") as good, \
            Delta("memcisive_outside_call_duration_seconds_count", service="bedrock_embed",
                  outcome="configuration") as bad:
        ok.embed("tea")
        with pytest.raises(Exception):
            refused.embed("tea")
    assert (good.value, bad.value) == (1, 1)


def test_the_decorator_records_errors_without_a_kind():
    @metrics.outside_call("test_service")
    def broken():
        raise ValueError("bug")

    with Delta("memcisive_outside_call_duration_seconds_count", service="test_service",
               outcome="error") as d, pytest.raises(ValueError):
        broken()
    assert d.value == 1


def test_billed_usage_is_counted_by_operation_and_model(api, token):
    add_memory(api, token, {"content": "She drinks green tea every day."})
    with Delta("memcisive_usage_requests_total", operation="embed", model="fake-titan-v2") as req, \
            Delta("memcisive_usage_tokens_total", operation="embed", model="fake-titan-v2",
                  direction="input") as tokens:
        embed_all(api.embedder)
    assert req.value == 1 and tokens.value > 0


# ---- worker ---------------------------------------------------------------------------------


def test_worker_outcomes_and_chunks(api, token):
    for text in ("She drinks tea.", "She drinks tea.", "He cycles."):  # one duplicate
        add_memory(api, token, {"content": text})
    with Delta("memcisive_worker_jobs_total", outcome="ready") as ready, \
            Delta("memcisive_worker_chunks_total", source="embedded") as embedded, \
            Delta("memcisive_worker_chunks_total", source="reused") as reused:
        worker = Worker(get_embedding_jobs(), api.embedder, concurrency=1)
        while worker.run_once():
            pass
    assert (ready.value, embedded.value, reused.value) == (3, 2, 1)


def test_worker_paused_gauge(api, token):
    add_memory(api, token, {"content": "tea"})
    worker = Worker(get_embedding_jobs(), FakeEmbedder(configuration()), concurrency=1)
    assert value("memcisive_worker_paused") == 0
    with Delta("memcisive_worker_jobs_total", outcome="paused") as paused:
        worker.run_once()
    assert paused.value == 1 and value("memcisive_worker_paused") == 1


# ---- read at scrape time -------------------------------------------------------------------------


def collect(collector) -> dict:
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for family in collector.collect() for s in family.samples}


def test_queue_collector_reads_the_queue(api, token):
    add_memory(api, token, {"content": "tea"})
    samples = collect(metrics.QueueCollector())
    assert samples[("memcisive_embedding_queue_up", ())] == 1
    assert samples[("memcisive_embedding_queue_jobs", (("state", "due"),))] == 1
    assert samples[("memcisive_embedding_queue_jobs", (("state", "failed"),))] == 0
    assert samples[("memcisive_embedding_queue_oldest_unclaimed_seconds", ())] >= 0


def test_queue_collector_caches_and_survives_a_database_outage(monkeypatch):
    from memcisive.memories.jobs import JobAdmin

    calls = []

    def down(self):
        calls.append(1)
        raise OSError("database down")

    monkeypatch.setattr(JobAdmin, "stats", down)
    collector = metrics.QueueCollector()
    assert collect(collector) == {("memcisive_embedding_queue_up", ()): 0}
    collect(collector)
    assert len(calls) == 1  # cached for CACHE_SECONDS


def test_pool_collector(api, token):
    api.get("/v1/memories", headers=bearer(token))
    samples = collect(metrics.PoolCollector())
    in_use = samples[("memcisive_db_pool_connections", (("state", "in_use"),))]
    idle = samples[("memcisive_db_pool_connections", (("state", "idle"),))]
    assert in_use >= 0 and idle >= 1
    assert samples[("memcisive_db_pool_max", ())] == 10
    assert samples[("memcisive_db_pool_requests_waiting", ())] == 0


def test_pool_collector_reports_nothing_without_a_pool():
    db.close_pools()
    assert collect(metrics.PoolCollector()) == {}
