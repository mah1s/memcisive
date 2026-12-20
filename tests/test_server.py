"""How memcisive serve runs (memcisive.server): body limit, thread pool, proxy headers, shutdown."""

import json
import logging
import threading
import time

import anyio
import anyio.to_thread
import httpx2 as httpx
import pytest
import uvicorn

from conftest import add_memory, bearer, get_token
from fakes import ConceptEmbedder, FakeLLM, FakeReranker
from memcisive import config, db, server
from memcisive.main import check_startup, create_app
from memcisive.memories.context import Condenser, get_condenser
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.server import MAX_BODY_BYTES, BodySizeLimitMiddleware, server_config

# ---- settings -----------------------------------------------------------------------------


def test_server_threads_default_and_range(monkeypatch):
    assert config.get_server_threads() == 100
    monkeypatch.setenv("MEMCISIVE_SERVER_THREADS", "250")
    assert config.get_server_threads() == 250
    for bad in ("0", "1001", "many", "1.5"):
        monkeypatch.setenv("MEMCISIVE_SERVER_THREADS", bad)
        with pytest.raises(RuntimeError, match="MEMCISIVE_SERVER_THREADS"):
            config.get_server_threads()


def test_forwarded_allow_ips(monkeypatch):
    assert config.get_forwarded_allow_ips() == "127.0.0.1,::1"
    monkeypatch.setenv("MEMCISIVE_FORWARDED_ALLOW_IPS", " 172.16.0.0/12, 10.0.0.5 ")
    assert config.get_forwarded_allow_ips() == "172.16.0.0/12,10.0.0.5"
    monkeypatch.setenv("MEMCISIVE_FORWARDED_ALLOW_IPS", "*")
    assert config.get_forwarded_allow_ips() == "*"
    for bad in ("nginx", "10.0.0.1,", "300.1.1.1"):
        monkeypatch.setenv("MEMCISIVE_FORWARDED_ALLOW_IPS", bad)
        with pytest.raises(RuntimeError, match="MEMCISIVE_FORWARDED_ALLOW_IPS"):
            config.get_forwarded_allow_ips()


@pytest.mark.parametrize("name, value", [("MEMCISIVE_SERVER_THREADS", "0"),
                                         ("MEMCISIVE_FORWARDED_ALLOW_IPS", "proxy")])
def test_startup_refuses_invalid_server_settings(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        check_startup()


def test_server_config(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_FORWARDED_ALLOW_IPS", "172.16.0.0/12")
    cfg = server_config(object(), "0.0.0.0", 8282)
    assert (cfg.host, cfg.port, cfg.proxy_headers, cfg.forwarded_allow_ips) == (
        "0.0.0.0", 8282, True, "172.16.0.0/12")
    assert cfg.server_header is False and cfg.access_log is False and cfg.log_config is None
    assert cfg.timeout_graceful_shutdown == server.SHUTDOWN_SECONDS > 15
    assert cfg.timeout_keep_alive == server.KEEP_ALIVE_SECONDS > 60


def test_thread_limit(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_SERVER_THREADS", "7")

    async def size():
        server.set_thread_limit()
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert anyio.run(size) == 7


def test_app_sets_the_thread_limit_at_startup(monkeypatch, client):
    monkeypatch.setenv("MEMCISIVE_SERVER_THREADS", "9")
    seen = []

    @client.app.get("/threads")
    async def threads():
        seen.append(anyio.to_thread.current_default_thread_limiter().total_tokens)

    with client:  # runs the lifespan
        client.get("/threads")
    assert seen == [9]


# ---- body limit ---------------------------------------------------------------------------


@pytest.fixture
def token(client, store):
    return get_token(client, store.create("alice"))


def test_body_over_the_limit_by_content_length(client, token):
    r = client.post("/v1/memories", content=b"x" * (MAX_BODY_BYTES + 1),
                    headers=bearer(token) | {"Content-Type": "application/json"})
    assert r.status_code == 413
    assert r.json() == {"error": "payload_too_large",
                        "error_description": "The request body is larger than 2 MiB.",
                        "details": {"max_bytes": MAX_BODY_BYTES}}
    assert r.headers["x-request-id"]


def test_body_over_the_limit_without_content_length(client, token):
    def chunks():  # sent chunked: no Content-Length
        for _ in range(3):
            yield b" " * (MAX_BODY_BYTES // 2)

    r = client.post("/v1/memories", content=chunks(),
                    headers=bearer(token) | {"Content-Type": "application/json"})
    assert "content-length" not in r.request.headers
    assert r.status_code == 413 and r.json()["error"] == "payload_too_large"


def test_body_limit_also_before_authentication(client):
    r = client.post("/v1/memories", content=b"x" * (MAX_BODY_BYTES + 1))
    assert r.status_code == 413


@pytest.mark.parametrize("char", ["é", "😀"])
def test_largest_valid_memory_fits_even_fully_escaped(client, token, char):
    body = json.dumps({"content": char * 100_000, "metadata": {"k": "v" * 16_000}},
                      ensure_ascii=True)
    assert len(body) > 500_000
    r = client.post("/v1/memories", content=body,
                    headers=bearer(token) | {"Content-Type": "application/json"})
    assert r.status_code == 201, r.text


def test_small_bodies_pass(client, token):
    assert add_memory(client, token).status_code == 201


def test_limit_counts_every_chunk():
    received = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            received.append(len(message["body"]))
            if not message.get("more_body"):
                break

    messages = iter([{"type": "http.request", "body": b"a" * 6, "more_body": True},
                     {"type": "http.request", "body": b"a" * 6, "more_body": False}])

    async def receive():
        return next(messages)

    async def run():
        await BodySizeLimitMiddleware(app, max_bytes=10)(
            {"type": "http", "headers": []}, receive, None)

    with pytest.raises(Exception) as info:
        anyio.run(run)
    assert getattr(info.value, "status_code", None) == 413 and received == [6]


# ---- a real server -------------------------------------------------------------------------


class RunningServer:
    def __init__(self, app) -> None:
        self.server = uvicorn.Server(server_config(app, "127.0.0.1", 0))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.02)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        self.server.should_exit = True  # what SIGTERM does
        self.thread.join(timeout=30)


@pytest.fixture
def slow_app():
    """The app with fakes; the LLM takes a second."""
    app = create_app()
    started = threading.Event()

    def answer(query, memories):
        started.set()
        time.sleep(1)
        return {"context": memories[0]["text"], "memory_ids": [memories[0]["id"]]}

    app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        ConceptEmbedder(), db.get_pool())
    app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        FakeReranker(), db.get_pool())
    app.dependency_overrides[get_condenser] = lambda: Condenser(
        FakeLLM(answer=answer), db.get_pool())
    app.state.llm_started = started
    return app


@pytest.fixture
def running(slow_app):
    running = RunningServer(slow_app)
    yield running
    running.stop()


@pytest.fixture
def live_token(running, store):
    key = store.create("alice")
    r = httpx.post(f"{running.url}/v1/auth/token", headers=bearer(key))
    return r.json()["access_token"]


def test_no_server_header(running):
    r = httpx.get(f"{running.url}/health")
    assert r.status_code == 200 and "server" not in r.headers


def test_shutdown_lets_requests_in_progress_finish(running, live_token, slow_app):
    httpx.post(f"{running.url}/v1/memories", json={"content": "She drinks green tea."},
               headers=bearer(live_token))
    result = {}

    def ask():
        result["response"] = httpx.post(f"{running.url}/v1/memories/context",
                                        json={"query": "tea?"}, headers=bearer(live_token),
                                        timeout=10)

    asking = threading.Thread(target=ask)
    asking.start()
    assert slow_app.state.llm_started.wait(5)
    running.stop()  # while the LLM call is in progress
    asking.join(timeout=10)
    r = result["response"]
    assert r.status_code == 200 and r.json()["condensed"] is True
    assert not running.thread.is_alive()
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{running.url}/health", timeout=1)


@pytest.mark.parametrize("trusted, expected", [("127.0.0.1", "203.0.113.7"),
                                               ("10.0.0.1", "127.0.0.1")])
def test_access_line_has_the_callers_address_from_trusted_proxies_only(
        monkeypatch, slow_app, caplog, trusted, expected):
    monkeypatch.setenv("MEMCISIVE_FORWARDED_ALLOW_IPS", trusted)
    running = RunningServer(slow_app)
    try:
        with caplog.at_level(logging.INFO, logger="memcisive.access"):
            httpx.get(f"{running.url}/v1/memories", headers={"X-Forwarded-For": "203.0.113.7"})
    finally:
        running.stop()
    [line] = [r for r in caplog.records if r.name == "memcisive.access"]
    assert (line.status, line.client_ip) == (401, expected)
