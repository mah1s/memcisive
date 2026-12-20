"""Logging: formats, settings, request ids, access lines, throttled warnings."""

import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from conftest import add_memory, bearer, get_token
from fakes import FakeEmbedder, transient
from memcisive import config, db, logs
from memcisive.main import create_app
from memcisive.memories.query import QueryEmbedder, get_query_embedder


def records(caplog, name="memcisive.access"):
    return [r for r in caplog.records if r.name == name]


# ---- settings -----------------------------------------------------------------------


def test_format_defaults_to_text_in_development_and_json_elsewhere(monkeypatch):
    assert config.get_log_format() == "text"
    monkeypatch.setenv("MEMCISIVE_ENV", "production")
    assert config.get_log_format() == "json"
    monkeypatch.setenv("MEMCISIVE_LOG_FORMAT", "TEXT")
    assert config.get_log_format() == "text"


def test_level_defaults_to_info(monkeypatch):
    assert config.get_log_level() == "INFO"
    monkeypatch.setenv("MEMCISIVE_LOG_LEVEL", "debug")
    assert config.get_log_level() == "DEBUG"


@pytest.mark.parametrize("name, value, message", [
    ("MEMCISIVE_LOG_FORMAT", "xml", "json or text"),
    ("MEMCISIVE_LOG_LEVEL", "LOUD", "DEBUG, INFO, WARNING, ERROR"),
])
def test_invalid_settings_are_refused(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=message):
        logs.configure()


# ---- formats --------------------------------------------------------------------------


def make_record(message="Search of %s failed", args=("alice",), **extra):
    record = logging.getLogger("memcisive.test").makeRecord(
        "memcisive.test", logging.WARNING, "f.py", 1, message, args, None, extra=extra or None)
    return record


def test_json_lines_have_time_level_logger_message_and_extras():
    logs.request_id_var.set("req-1")
    try:
        entry = json.loads(logs.JsonFormatter().format(make_record(route="/v1/x", status=200)))
    finally:
        logs.request_id_var.set(None)
    assert entry.pop("time").endswith("+00:00")
    assert entry == {"level": "WARNING", "logger": "memcisive.test", "message": "Search of alice failed",
                     "request_id": "req-1", "route": "/v1/x", "status": 200}


def test_json_lines_outside_requests_have_no_request_id():
    assert "request_id" not in json.loads(logs.JsonFormatter().format(make_record()))


def test_json_lines_include_the_traceback():
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("x").makeRecord("x", logging.ERROR, "f", 1, "failed", (),
                                                    __import__("sys").exc_info())
    entry = json.loads(logs.JsonFormatter().format(record))
    assert "ValueError: boom" in entry["error"] and "\n" not in json.dumps(entry).strip("\n")


def test_text_lines_show_the_request_id():
    logs.request_id_var.set("req-2")
    try:
        line = logs.TextFormatter().format(make_record())
    finally:
        logs.request_id_var.set(None)
    assert re.fullmatch(r"\S+ \S+ WARNING memcisive\.test \[req-2\]: Search of alice failed", line)


def test_configure_replaces_only_its_own_handler():
    root = logging.getLogger()
    others = [h for h in root.handlers if not getattr(h, "memcisive", False)]
    logs.configure("json")
    logs.configure("text")
    ours = [h for h in root.handlers if getattr(h, "memcisive", False)]
    assert len(ours) == 1 and isinstance(ours[0].formatter, logs.TextFormatter)
    assert [h for h in root.handlers if not getattr(h, "memcisive", False)] == others


def test_configure_quiets_per_request_library_logs():
    logs.configure("text")
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("anthropic").level == logging.WARNING
    assert logging.getLogger("uvicorn.access").disabled


# ---- request ids -------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["abc", "7f3c-11:req.1_X", "a" * 128])
def test_safe_request_ids_are_kept(value):
    assert logs.request_id_from(value) == value


@pytest.mark.parametrize("value", [None, "", "a" * 129, "has space", "x\nINFO fake line",
                                   "é", "<script>"])
def test_unsafe_request_ids_are_replaced(value):
    assert re.fullmatch(r"[0-9a-f]{32}", logs.request_id_from(value))


def test_responses_carry_a_new_request_id(client):
    first, second = client.get("/health"), client.get("/health")
    assert re.fullmatch(r"[0-9a-f]{32}", first.headers["x-request-id"])
    assert first.headers["x-request-id"] != second.headers["x-request-id"]


def test_a_safe_incoming_request_id_is_echoed(client):
    assert client.get("/health", headers={"X-Request-ID": "trace-42"}).headers[
        "x-request-id"] == "trace-42"


def test_an_unsafe_incoming_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id\r"})
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["x-request-id"])


def test_error_responses_carry_the_request_id(client):
    r = client.get("/v1/memories", headers={"X-Request-ID": "e-1"})
    assert r.status_code == 401 and r.headers["x-request-id"] == "e-1"


class Route:
    def __init__(self, path):
        self.path = path


@pytest.mark.parametrize("path, relative, template", [
    ("/v1/memories/0c1f-x", "/memories/{memory_id}", "/v1/memories/{memory_id}"),
    ("/v1/memories/", "/memories", "/v1/memories"),
    ("/health", "/health", "/health"),
    ("/.well-known/jwks.json", "/.well-known/jwks.json", "/.well-known/jwks.json"),
    ("/v1", "/", "/v1"),
    ("/nowhere", None, "unmatched"),
])
def test_route_templates(path, relative, template):
    scope = {"path": path} | ({"route": Route(relative)} if relative else {})
    assert logs.route_template(scope) == template


# ---- access lines -----------------------------------------------------------------------


def test_one_access_line_per_request_with_route_template_and_client(client, store, caplog):
    token = get_token(client, store.create("alice"))
    memory = add_memory(client, token, {"content": "secret text"}).json()
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        r = client.get(f"/v1/memories/{memory['id']}?x=private", headers=bearer(token)
                       | {"X-Request-ID": "get-1"})
    [line] = records(caplog)
    assert r.status_code == 200
    assert (line.method, line.route, line.status, line.client_id, line.request_id) == (
        "GET", "/v1/memories/{memory_id}", 200, "alice", "get-1")
    assert line.duration_ms >= 0
    assert line.getMessage().startswith("GET /v1/memories/{memory_id} 200 ")
    assert memory["id"] not in line.getMessage() and "private" not in line.getMessage()


def test_bodies_and_queries_are_never_logged(client, store, caplog):
    token = get_token(client, store.create("alice"))
    with caplog.at_level(logging.DEBUG):
        add_memory(client, token, {"content": "The user's PIN is 4421."})
        client.post("/v1/memories/search", json={"query": "what is the PIN 4421"},
                    headers=bearer(token))
        client.post("/v1/memories/context", json={"query": "PIN 4421?"}, headers=bearer(token))
    assert caplog.records and not any("4421" in r.getMessage() for r in caplog.records)


def test_unauthenticated_and_unknown_requests_are_logged_without_a_client(client, caplog):
    with caplog.at_level(logging.INFO):
        client.get("/v1/memories")
        client.get("/nowhere")
    lines = records(caplog)
    assert [(l.route, l.status, l.client_id) for l in lines] == [
        ("/v1/memories", 401, None), ("unmatched", 404, None)]


def test_health_checks_are_logged_at_debug_only(client, caplog):
    with caplog.at_level(logging.INFO):
        client.get("/health")
    assert records(caplog) == []
    with caplog.at_level(logging.DEBUG):
        client.get("/health")
    assert [l.levelno for l in records(caplog)] == [logging.DEBUG]


def test_log_lines_written_during_a_request_carry_its_id(client, store, caplog):
    embedder = FakeEmbedder()
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool())
    token = get_token(client, store.create("alice"))
    embedder.fail_next(transient())
    with caplog.at_level(logging.INFO):
        client.post("/v1/memories/search", json={"query": "tea"},
                    headers=bearer(token) | {"X-Request-ID": "search-7"})
    [warning] = records(caplog, "memcisive.memories.query")
    assert warning.request_id == "search-7" and "not embedded" in warning.getMessage()


def test_unexpected_errors_are_logged_with_the_request_id(caplog):
    app = create_app()

    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom")

    with TestClient(app, raise_server_exceptions=False) as client, caplog.at_level(logging.INFO):
        r = client.get("/boom", headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    [error] = records(caplog, "memcisive.errors")
    assert error.request_id == "boom-1" and error.exc_info
    [line] = records(caplog)
    assert (line.route, line.status, line.request_id) == ("/boom", 500, "boom-1")


# ---- throttled warnings -------------------------------------------------------------------


def test_repeated_warnings_are_logged_once_a_minute_with_a_count(monkeypatch, caplog):
    now = [1000.0]
    monkeypatch.setattr(logs.time, "monotonic", lambda: now[0])
    logger = logging.getLogger("memcisive.test")
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            logs.throttled(logger, logging.WARNING, "bedrock", "Bedrock failed: %s", "429")
        logs.throttled(logger, logging.WARNING, "llm", "LLM failed")  # another kind
        now[0] += 61
        logs.throttled(logger, logging.WARNING, "bedrock", "Bedrock failed: %s", "429")
    assert [r.getMessage() for r in caplog.records] == [
        "Bedrock failed: 429", "LLM failed",
        "Bedrock failed: 429 (2 more like this in the last 60 s)"]


def test_a_broken_bedrock_key_logs_once_not_per_search(client, store, caplog):
    embedder = FakeEmbedder()
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool())
    token = get_token(client, store.create("alice"))
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            embedder.fail_next(transient())
            client.post("/v1/memories/search", json={"query": "tea"}, headers=bearer(token))
    assert len(records(caplog, "memcisive.memories.query")) == 1


def test_uvicorn_colour_copies_are_not_logged():
    record = make_record(color_message="\x1b[1mhi\x1b[0m")
    assert "color_message" not in json.loads(logs.JsonFormatter().format(record))


def test_token_requests_are_logged_with_the_client(client, store, caplog):
    key = store.create("alice")
    with caplog.at_level(logging.INFO):
        get_token(client, key)
    [line] = records(caplog)
    assert (line.route, line.status, line.client_id) == ("/v1/auth/token", 200, "alice")
