"""Reranking search results: POST /v1/memories/search with rerank, QueryReranker, memcisive eval --rerank."""

import logging
from datetime import UTC, datetime

import pytest

from conftest import add_memory, bearer, get_token
from fakes import ConceptEmbedder, FakeReranker, transient
from memcisive import cli, db
from memcisive.cli import run
from memcisive.evals.search import read_eval_set, run_search_eval, scores
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.memories.routes import RERANK_CANDIDATES
from memcisive.rerank import RerankError
from memcisive.usage import usage_report
from memcisive.worker import Worker, get_embedding_jobs
from test_eval import SMALL_SET, write_set


def prefers(word):
    """A scorer that puts texts containing `word` first."""
    return lambda query, text: 0.9 if word in text.lower() else 0.2


@pytest.fixture
def embedder():
    return ConceptEmbedder()


@pytest.fixture
def reranker():
    return FakeReranker(scorer=prefers("oolong"))


@pytest.fixture
def api(client, embedder, reranker):
    client.app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(
        embedder, db.get_pool())
    client.app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(
        reranker, db.get_pool())
    return client


@pytest.fixture
def tokens(api, store):
    return {name: get_token(api, store.create(name)) for name in ("alice", "bob")}


@pytest.fixture
def embed_all(embedder):
    worker = Worker(get_embedding_jobs(), embedder, concurrency=16)

    def run_all():
        while worker.run_once():
            pass

    return run_all


def search(api, token, query, **fields):
    return api.post("/v1/memories/search", json={"query": query, **fields}, headers=bearer(token))


def contents(response):
    return [d["memory"]["content"] for d in response.json()["data"]]


TEAS = ["She drinks green tea.", "She drinks black tea.", "She drinks oolong tea."]


def add_teas(api, token, embed_all):
    for text in TEAS:
        add_memory(api, token, {"content": text})
    embed_all()


# ---- the endpoint -------------------------------------------------------------------


def test_rerank_reorders_and_scores_from_0_to_1(api, tokens, embed_all):
    add_teas(api, tokens["alice"], embed_all)
    plain = search(api, tokens["alice"], "Which drink?", rerank=False)
    assert plain.json()["reranked"] is False

    r = search(api, tokens["alice"], "Which drink?")  # reranked by default
    assert r.status_code == 200
    body = r.json()
    assert body["reranked"] is True and body["mode"] == "semantic"
    assert contents(r)[0] == "She drinks oolong tea."
    assert [d["score"] for d in body["data"]] == [0.9, 0.2, 0.2]
    assert sorted(contents(r)) == sorted(contents(plain))


def test_reranker_gets_search_candidates_and_returns_limit(api, tokens, embed_all, reranker):
    for i in range(12):
        add_memory(api, tokens["alice"], {"content": f"Tea note {i}."})
    embed_all()

    r = search(api, tokens["alice"], "tea", rerank=True, limit=3)
    assert len(r.json()["data"]) == 3
    [(query, documents, top_n)] = reranker.calls
    assert query == "tea" and top_n == 3
    assert len(documents) == 12  # all candidates, up to RERANK_CANDIDATES
    assert RERANK_CANDIDATES == 50


def test_reranker_reads_each_memorys_matching_part(api, tokens, embed_all, reranker):
    long_text = "She drinks oolong tea every day. " + "Unrelated filler sentence here. " * 120
    add_memory(api, tokens["alice"], {"content": long_text})
    embed_all()
    r = search(api, tokens["alice"], "oolong tea", rerank=True)
    [(_, [document], _)] = reranker.calls
    assert document == r.json()["data"][0]["match"]
    assert len(document) < len(long_text)


def test_rerank_false_skips_the_reranker(api, tokens, embed_all, reranker):
    add_teas(api, tokens["alice"], embed_all)
    r = search(api, tokens["alice"], "Which drink?", rerank=False)
    assert r.json()["reranked"] is False and reranker.calls == []


def test_reranker_failure_keeps_search_order(api, tokens, embed_all, reranker, caplog):
    add_teas(api, tokens["alice"], embed_all)
    plain = search(api, tokens["alice"], "Which secret drink?", rerank=False)
    reranker.__init__(transient_rerank_error(), scorer=prefers("oolong"))

    with caplog.at_level(logging.WARNING):
        r = search(api, tokens["alice"], "Which secret drink?", rerank=True)
    assert r.status_code == 200 and r.json()["reranked"] is False
    assert contents(r) == contents(plain)
    assert "not reranked" in caplog.text and "secret" not in caplog.text
    assert rerank_usage("alice") == []  # failed calls aren't billed


def transient_rerank_error():
    return RerankError("transient", "Bedrock did not answer in time.")


def test_without_a_reranker_results_are_not_reranked(client, tokens, embed_all, embedder):
    client.app.dependency_overrides.pop(get_query_reranker)  # no Bedrock key: None
    add_teas(client, tokens["alice"], embed_all)
    r = search(client, tokens["alice"], "Which drink?", rerank=True)
    assert r.status_code == 200 and r.json()["reranked"] is False


def test_rerank_usage_is_recorded_for_the_client(api, tokens, embed_all):
    add_teas(api, tokens["alice"], embed_all)
    search(api, tokens["alice"], "Which drink?", rerank=True)
    search(api, tokens["alice"], "Which drink?", rerank=True)
    [row] = rerank_usage("alice")
    assert (row.model, row.requests, row.input_tokens) == ("fake-rerank", 2, 0)
    assert rerank_usage("bob") == []


def rerank_usage(client_id):
    today = datetime.now(UTC).date()
    return [u for u in usage_report(today, today, client_id) if u.operation == "rerank"]


def test_keyword_results_are_reranked_too(api, tokens, embed_all, embedder):
    add_teas(api, tokens["alice"], embed_all)
    embedder.fail_next(transient())  # the query can't be embedded
    r = search(api, tokens["alice"], "tea", rerank=True)
    assert r.json()["mode"] == "keyword" and r.json()["reranked"] is True
    assert contents(r)[0] == "She drinks oolong tea."


def test_nothing_found_calls_no_reranker(api, tokens, reranker):
    r = search(api, tokens["alice"], "tea", rerank=True)
    assert r.json()["data"] == [] and reranker.calls == []


def test_reranker_never_sees_other_clients_memories(api, tokens, embed_all, reranker):
    add_memory(api, tokens["bob"], {"content": "Bob drinks oolong tea secretly."})
    add_memory(api, tokens["alice"], {"content": "She drinks green tea."})
    embed_all()
    r = search(api, tokens["alice"], "oolong tea", rerank=True)
    assert contents(r) == ["She drinks green tea."]
    assert all("Bob" not in doc for _, docs, _ in reranker.calls for doc in docs)


@pytest.mark.parametrize("value", ["maybe", 2, None, [True]])
def test_rerank_must_be_a_boolean(api, tokens, value):
    assert search(api, tokens["alice"], "tea", rerank=value).status_code == 422


# ---- QueryReranker ----------------------------------------------------------------------


def test_deleted_client_is_ignored(store, embed_all):
    from memcisive.memories.store import get_memory_store

    store.create("carol")
    memories = get_memory_store()
    memories.create("carol", "She drinks oolong tea.")
    embed_all()
    hits = memories.search("carol", "tea", None, "fake-titan-v2", 5).hits
    store.delete("carol")
    reordered = QueryReranker(FakeReranker(), db.get_pool()).rerank("carol", "tea", hits, 5)
    assert [h.memory.content for h in reordered] == ["She drinks oolong tea."]


# ---- memcisive eval --rerank -----------------------------------------------------------------


def test_eval_scores_search_and_reranked_orders(migrated_database, tmp_path):
    reranker = FakeReranker(scorer=prefers("paris"))
    report = run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(),
                             reranker=reranker)
    assert [r.rank for r in report.results] == [1, 1, 1]
    assert [r.rank for r in report.reranked] == [2, 2, 1]  # "paris" put first every time
    assert scores(report.reranked)["all"].hit1 == 1
    assert report.rerank_units == 3 and len(reranker.calls) == 3
    assert all(top_n == 10 for _, _, top_n in reranker.calls)


def test_eval_waits_out_throttling(migrated_database, tmp_path, monkeypatch):
    from memcisive.evals import search as eval_search

    monkeypatch.setattr(eval_search, "RERANK_RETRY_DELAYS", (0.0, 0.0))
    reranker = FakeReranker(transient_rerank_error(), transient_rerank_error())
    report = run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(),
                             reranker=reranker)
    assert len(report.reranked) == 3 and len(reranker.calls) == 5


def test_eval_rerank_error_stops_the_run_and_cleans_up(migrated_database, tmp_path,
                                                       monkeypatch):
    from memcisive.evals import search as eval_search
    from test_eval import eval_clients

    monkeypatch.setattr(eval_search, "RERANK_RETRY_DELAYS", (0.0,))
    with pytest.raises(RerankError):  # still throttled after the retries
        run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(),
                        reranker=FakeReranker(*[transient_rerank_error()] * 2))
    with pytest.raises(RerankError, match="403"):  # not retried
        run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(),
                        reranker=FakeReranker(RerankError("configuration", "HTTP 403")))
    assert eval_clients(migrated_database)[0] == []


class Managed:
    """Adds what the CLI expects of a Bedrock client to a fake."""

    def __init__(self, fake, region="us-east-1"):
        self._fake, self.region = fake, region

    def __getattr__(self, name):
        return getattr(self._fake, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_eval_command_with_rerank_prints_both_tables(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "get_embedder", lambda: Managed(ConceptEmbedder()))
    monkeypatch.setattr(cli, "get_reranker",
                        lambda: Managed(FakeReranker(scorer=prefers("paris"))))
    assert run(["eval", "--rerank", "--set", write_set(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "rerank    fake-rerank" in out
    assert "\nSearch\n" in out and "\nReranked\n" in out
    assert "all               3      3/3" in out and "all               3      1/3" in out
    assert "rerank 3 search units" in out


def test_eval_command_checks_the_reranker_first(monkeypatch, migrated_database, tmp_path,
                                                capsys):
    from test_eval import eval_clients

    monkeypatch.setattr(cli, "get_embedder", lambda: Managed(ConceptEmbedder()))
    monkeypatch.setattr(cli, "get_reranker", lambda: Managed(FakeReranker(
        RerankError("configuration", "Bedrock AccessDeniedException (HTTP 403)"))))
    assert run(["eval", "--rerank", "--set", write_set(tmp_path)]) == 1
    assert "HTTP 403" in capsys.readouterr().err
    assert eval_clients(migrated_database) == ([], [])
