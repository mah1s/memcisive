"""Embedding search queries in the API server (Phase 4, step 1)."""

import logging

import httpx2 as httpx
import psycopg
import pytest

from memcisive import db
from memcisive.embeddings import EMBEDDING_DIMENSIONS, QUERY_TIMEOUT, BedrockEmbedder
from memcisive.main import check_startup
from memcisive.memories import query
from memcisive.memories.query import QueryEmbedder, check_query_embedding, get_query_embedder

MODEL = "amazon.titan-embed-text-v2:0"
VECTOR = [0.5] * EMBEDDING_DIMENSIONS


def bedrock(status=200, tokens=4, error_type=None):
    def handler(request):
        if status == 200:
            return httpx.Response(200, json={"embedding": VECTOR, "inputTextTokenCount": tokens})
        return httpx.Response(status, headers={"x-amzn-ErrorType": error_type or ""},
                              json={"message": "nope"})
    return handler


def query_embedder(handler) -> QueryEmbedder:
    embedder = BedrockEmbedder("key", "eu-north-1", MODEL, transport=httpx.MockTransport(handler))
    return QueryEmbedder(embedder, db.get_pool())


def search_usage(migrated_database, client_id):
    with psycopg.connect(migrated_database) as conn:
        conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
        return conn.execute(
            "SELECT operation, model, requests, input_tokens FROM client_usage"
        ).fetchall()


@pytest.fixture
def clients(store):
    store.create("alice")
    store.create("bob")


def test_returns_the_vector_and_records_search_usage(clients, migrated_database):
    embedder = query_embedder(bedrock(tokens=4))
    assert embedder.embed("alice", "what does the user drink?") == VECTOR
    embedder.embed("alice", "and eat?")

    assert search_usage(migrated_database, "alice") == [("search", MODEL, 2, 8)]
    assert search_usage(migrated_database, "bob") == []


@pytest.mark.parametrize(
    "status, error_type, level",
    [
        (429, "ThrottlingException", logging.WARNING),
        (503, "ServiceUnavailableException", logging.WARNING),
        (403, "AccessDeniedException", logging.ERROR),
        (400, "ValidationException", logging.WARNING),
    ],
)
def test_bedrock_failure_means_keyword_search(clients, migrated_database, caplog,
                                               status, error_type, level):
    embedder = query_embedder(bedrock(status, error_type=error_type))
    with caplog.at_level(logging.WARNING, logger="memcisive.memories.query"):
        assert embedder.embed("alice", "tea") is None
    assert search_usage(migrated_database, "alice") == []  # nothing billed
    [record] = caplog.records
    assert record.levelno == level and "keyword search only" in record.message
    assert "tea" not in record.message  # the query isn't logged


def test_timeout_means_keyword_search(clients):
    def slow(request):
        raise httpx.ReadTimeout("slow")

    assert query_embedder(slow).embed("alice", "tea") is None


def test_deleted_client_is_not_an_error(store):
    store.create("gone")
    embedder = query_embedder(bedrock())
    store.delete("gone")
    assert embedder.embed("gone", "tea") == VECTOR


def test_query_timeout_is_short():
    assert QUERY_TIMEOUT.read <= 5 and QUERY_TIMEOUT.connect <= 2


# ---- the process-wide embedder ---------------------------------------------------


def test_no_key_means_no_query_embedder():
    assert get_query_embedder() is None


def test_one_embedder_per_process(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "api-server-key")
    first, second = get_query_embedder(), get_query_embedder()
    assert first._embedder is second._embedder
    assert first.model == MODEL
    assert first._embedder._http.timeout.read == QUERY_TIMEOUT.read

    query.close_query_embedders()
    assert get_query_embedder()._embedder is not first._embedder


# ---- startup ----------------------------------------------------------------------


@pytest.mark.parametrize("env", ["production", "staging"])
def test_api_server_needs_a_bedrock_key_outside_development(monkeypatch, store, env):
    store.create("agent")
    monkeypatch.setenv("MEMCISIVE_ENV", env)
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", "anthropic-key")  # condensing needs one too
    with pytest.raises(RuntimeError, match="separate from the workers'"):
        check_startup()
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "api-server-key")
    check_startup()


def test_development_without_a_key_warns(caplog):
    with caplog.at_level(logging.WARNING):
        check_query_embedding()
    assert "keyword matching only" in caplog.text


def test_invalid_bedrock_settings_stop_startup_even_in_development(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_REGION", "stockholm")
    with pytest.raises(RuntimeError, match="MEMCISIVE_BEDROCK_REGION"):
        check_query_embedding()


@pytest.mark.parametrize("env", ["development", "production"])
def test_a_broken_key_setting_is_an_error_not_keyword_search(monkeypatch, tmp_path, env):
    monkeypatch.setenv("MEMCISIVE_ENV", env)
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "a")
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY_FILE", str(tmp_path / "key"))
    with pytest.raises(RuntimeError, match="not both"):
        check_query_embedding()

    monkeypatch.delenv("MEMCISIVE_BEDROCK_API_KEY")  # only the file, which doesn't exist
    with pytest.raises(RuntimeError, match="Could not read"):
        check_query_embedding()
    with pytest.raises(RuntimeError, match="Could not read"):
        get_query_embedder()
