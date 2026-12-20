"""memcisive eval: the data set, scoring, and the live run (with a fake embedder)."""

import json

import psycopg
import pytest

from fakes import ConceptEmbedder, configuration, rejected
from memcisive import cli
from memcisive.cli import run
from memcisive.evals.search import (
    CLIENT_PREFIX,
    EvalQuery,
    QueryResult,
    default_set_text,
    misses,
    parse_eval_set,
    read_eval_set,
    run_search_eval,
    score,
    scores,
)
from memcisive.memories.jobs import EmbeddingJobs
from memcisive.memories.store import get_memory_store
from memcisive import db

SMALL_SET = {
    "memories": {
        "tea": "The user drinks green tea every morning.",
        "tennis": "The user plays tennis on Saturdays.",
        "paris": "The user is planning a trip to Paris.",
    },
    "queries": [
        {"kind": "paraphrase", "query": "What beverages does the user like?", "expect": ["tea"]},
        {"kind": "paraphrase", "query": "What sport does the user do?", "expect": ["tennis"]},
        {"kind": "exact", "query": "Paris", "expect": ["paris"]},
    ],
}


def write_set(tmp_path, data=SMALL_SET) -> str:
    path = tmp_path / "set.json"
    path.write_text(json.dumps(data))
    return str(path)


# ---- the data set -------------------------------------------------------------------


def test_built_in_set_is_valid_and_sizeable():
    eval_set = read_eval_set()
    assert len(eval_set.memories) >= 40 and len(eval_set.queries) >= 40
    kinds = {q.kind for q in eval_set.queries}
    assert kinds == {"paraphrase", "exact"}


def test_built_in_set_has_no_duplicate_keys():
    # JSON parsers silently keep the last of two equal keys, which would drop a memory.
    def no_duplicates(pairs):
        keys = [k for k, _ in pairs]
        assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
        return dict(pairs)

    json.loads(default_set_text(), object_pairs_hook=no_duplicates)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("memories"), "needs 'memories'"),
        (lambda d: d.update(memories={}), "needs 'memories'"),
        (lambda d: d["memories"].update(tea="  "), "memory 'tea' must be non-empty"),
        (lambda d: d.update(queries=[]), "needs 'queries'"),
        (lambda d: d["queries"].append("text"), "query 4 must be an object"),
        (lambda d: d["queries"][0].update(query=""), "query 1: 'query' must be non-empty"),
        (lambda d: d["queries"][0].update(kind="fuzzy"), "'kind' must be one of"),
        (lambda d: d["queries"][0].update(expect=[]), "'expect' must be a non-empty list"),
        (lambda d: d["queries"][0].update(expect="tea"), "'expect' must be a non-empty list"),
        (lambda d: d["queries"][1].update(expect=["golf"]), "unknown memory golf"),
    ],
)
def test_invalid_sets_are_refused(change, message):
    data = json.loads(json.dumps(SMALL_SET))
    change(data)
    with pytest.raises(ValueError, match=message):
        parse_eval_set(json.dumps(data))


def test_invalid_json_is_refused():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_eval_set("{memories:")


# ---- scoring ------------------------------------------------------------------------


def result(found, expect=("a",), kind="paraphrase"):
    return QueryResult(EvalQuery("q", frozenset(expect), kind), list(found), "semantic")


def test_rank_is_the_first_expected_memory():
    assert result(["a", "b"]).rank == 1
    assert result(["x", "b", "a"], expect=("a", "b")).rank == 2
    assert result(["x", "y"]).rank is None
    assert result([]).rank is None


def test_score():
    s = score([result(["a"]), result(["x", "a"]), result(["x", "y", "z", "a"]), result(["x"])])
    assert (s.queries, s.hit1, s.hit3) == (4, 1, 2)
    assert s.mrr == pytest.approx((1 + 1 / 2 + 1 / 4 + 0) / 4)


def test_score_of_nothing():
    assert score([]).mrr == 0.0


# ---- the live run -------------------------------------------------------------------


def eval_clients(database_url) -> tuple[list[str], list[str]]:
    with psycopg.connect(database_url) as conn:
        live = [r[0] for r in conn.execute("SELECT id FROM clients WHERE id LIKE 'memcisive-eval-%'")]
        deleted = [r[0] for r in conn.execute(
            "SELECT id FROM deleted_clients WHERE id LIKE 'memcisive-eval-%'")]
    return live, deleted


def test_run_finds_memories_by_meaning_and_cleans_up(migrated_database, tmp_path):
    embedder = ConceptEmbedder()
    report = run_search_eval(read_eval_set(write_set(tmp_path)), embedder)

    assert report.memories == 3
    assert [r.rank for r in report.results] == [1, 1, 1]
    assert all(r.mode == "semantic" for r in report.results)
    by_kind = scores(report.results)
    assert list(by_kind) == ["paraphrase", "exact", "all"]
    assert (by_kind["all"].hit1, by_kind["all"].mrr) == (3, 1.0)
    assert misses(report.results) == []
    assert report.reranked is None and report.rerank_units == 0
    usage = {u.operation: (u.requests, u.input_tokens) for u in report.usage}
    assert usage["embed"][0] == 3 and usage["search"][0] == 3

    live, deleted = eval_clients(migrated_database)
    assert live == [] and len(deleted) == 1 and deleted[0].startswith(CLIENT_PREFIX)


def test_run_leaves_other_clients_queue_alone(store, tmp_path):
    store.create("alice")
    get_memory_store().create("alice", "Alice's memory waits for the real worker.")
    run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder())
    with db.get_pool().connection() as conn:
        (jobs,) = conn.execute(
            "SELECT count(*) FROM embedding_jobs WHERE client_id = 'alice' AND attempts = 0"
        ).fetchone()
    assert jobs == 1  # not claimed


def test_claim_can_be_limited_to_one_client(store):
    store.create("alice")
    store.create("bob")
    memories = get_memory_store()
    memories.create("alice", "a")
    memories.create("bob", "b")
    jobs = EmbeddingJobs(db.get_pool())
    assert [j.client_id for j in jobs.claim(10, client_id="bob")] == ["bob"]
    assert [j.client_id for j in jobs.claim(10)] == ["alice"]


def test_rejected_memory_stops_the_run_and_cleans_up(migrated_database, tmp_path):
    with pytest.raises(RuntimeError, match="rejected a memory"):
        run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(rejected()))
    assert eval_clients(migrated_database)[0] == []


def test_refused_key_stops_the_run(migrated_database, tmp_path):
    with pytest.raises(RuntimeError, match="memcisive bedrock check"):
        run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(configuration()))
    assert eval_clients(migrated_database)[0] == []


def test_limit_is_checked(tmp_path):
    with pytest.raises(ValueError, match="--limit"):
        run_search_eval(read_eval_set(write_set(tmp_path)), ConceptEmbedder(), limit=0)


# ---- memcisive eval ---------------------------------------------------------------------


class FakeBedrock(ConceptEmbedder):
    """ConceptEmbedder with what the CLI expects of a BedrockEmbedder."""

    region = "us-east-1"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_eval_command_reports_scores_and_misses(monkeypatch, tmp_path, capsys):
    data = json.loads(json.dumps(SMALL_SET))
    data["queries"].append({"kind": "exact", "query": "Paris", "expect": ["tennis"]})  # a miss
    monkeypatch.setattr(cli, "get_embedder", FakeBedrock)
    assert run(["eval", "--set", write_set(tmp_path, data)]) == 0
    out = capsys.readouterr().out
    assert "3 memories, 4 queries" in out and "fake-titan-v2 in us-east-1" in out
    assert "paraphrase        2      2/2      2/2   1.00" in out
    assert "all               4      3/4" in out
    assert "Not first (1):" in out and "'Paris': expected tennis; first paris" in out
    assert "usage     embed 3 requests" in out and "search 4 requests" in out


def test_eval_command_without_a_key_fails_clearly(tmp_path, capsys):
    assert run(["eval", "--set", write_set(tmp_path)]) == 1
    assert "MEMCISIVE_BEDROCK_API_KEY is not set" in capsys.readouterr().err


def test_eval_command_checks_bedrock_before_storing(monkeypatch, migrated_database, tmp_path,
                                                    capsys):
    monkeypatch.setattr(cli, "get_embedder", lambda: FakeBedrock(configuration()))
    assert run(["eval", "--set", write_set(tmp_path)]) == 1
    assert "memcisive bedrock check" in capsys.readouterr().err
    assert eval_clients(migrated_database) == ([], [])  # nothing was created


def test_eval_command_refuses_a_broken_set(tmp_path, capsys):
    path = tmp_path / "set.json"
    path.write_text("[]")
    assert run(["eval", "--set", str(path)]) == 1
    assert "must be a JSON object" in capsys.readouterr().err
