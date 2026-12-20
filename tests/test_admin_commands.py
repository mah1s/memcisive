"""memcisive reembed, memcisive usage and the queue in memcisive db status."""

from datetime import UTC, datetime

import psycopg
import pytest

from fakes import FakeEmbedder, rejected
from memcisive.cli import run
from memcisive.config import DEFAULT_EMBEDDING_MODEL
from memcisive.memories.store import get_memory_store
from memcisive.worker import Worker, get_embedding_jobs


class Fresh:
    """Builds the object anew on each use: CLI commands close the connection pools."""

    def __init__(self, factory):
        self._factory = factory

    def __getattr__(self, name):
        return getattr(self._factory(), name)


@pytest.fixture
def memories(store):
    store.create("alice")
    store.create("bob")
    return Fresh(get_memory_store)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def worker(embedder):
    return Fresh(lambda: Worker(get_embedding_jobs(), embedder, concurrency=8))


@pytest.fixture
def sql(migrated_database):
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        yield conn


def job(sql, memory_id):
    return sql.execute(
        "SELECT attempts, run_after <= now(), last_error FROM embedding_jobs WHERE memory_id = %s",
        (memory_id,),
    ).fetchone()


# ---- reembed --failed -----------------------------------------------------------------


def test_reembed_failed_queues_failed_memories_again(memories, worker, embedder, sql, capsys):
    failed = memories.create("alice", "tea").memory
    embedder.fail_next(rejected())
    worker.run_once()
    assert memories.get("alice", failed.id).status == "failed"

    assert run(["reembed", "--failed"]) == 0
    assert "Queued 1 memory (failed)" in capsys.readouterr().out
    assert memories.get("alice", failed.id).status == "pending"
    assert job(sql, failed.id) == (0, True, None)  # fresh attempts, due now

    assert worker.run_once() == ["ready"]


def test_reembed_failed_for_one_client(memories, worker, embedder, capsys):
    alice = memories.create("alice", "a").memory
    bob = memories.create("bob", "b").memory
    embedder.fail_next(rejected(), rejected())
    worker.run_once()

    assert run(["reembed", "--failed", "--client", "bob"]) == 0
    assert memories.get("alice", alice.id).status == "failed"
    assert memories.get("bob", bob.id).status == "pending"


def test_reembed_with_nothing_to_do(memories, capsys):
    assert run(["reembed", "--failed"]) == 0
    out = capsys.readouterr().out
    assert "Queued 0 memories" in out and "worker" not in out


def test_reembed_unknown_client(memories, capsys):
    assert run(["reembed", "--failed", "--client", "nobody"]) == 1
    assert "nobody" in capsys.readouterr().err


# ---- reembed --other-model ------------------------------------------------------------


def test_reembed_other_model_requeues_vectors_of_old_models(memories, worker, sql, capsys):
    old = [memories.create(c, f"{c}'s memory").memory for c in ("alice", "bob")]
    worker.run_once()  # embedded with the fake model, not the configured one
    pending = memories.create("alice", "not embedded yet").memory

    assert run(["reembed", "--other-model"]) == 0
    out = capsys.readouterr().out
    assert f"Queued 2 memories (embedded with a model other than {DEFAULT_EMBEDDING_MODEL})" in out
    assert [memories.get(m.client_id, m.id).status for m in old] == ["pending", "pending"]
    assert job(sql, pending.id)[0] == 0  # its existing job is untouched

    current = FakeEmbedder()
    current.model = DEFAULT_EMBEDDING_MODEL
    assert Worker(get_embedding_jobs(), current, concurrency=8).run_once() == ["ready"] * 3
    assert sql.execute("SELECT count(*) FROM embedding_jobs").fetchone()[0] == 0
    assert run(["reembed", "--other-model"]) == 0
    assert "Queued 0 memories" in capsys.readouterr().out


def test_reembed_needs_one_choice(capsys):
    with pytest.raises(SystemExit):
        run(["reembed"])
    with pytest.raises(SystemExit):
        run(["reembed", "--failed", "--other-model"])


# ---- usage --------------------------------------------------------------------------


def test_usage_shows_each_client_and_a_total(memories, worker, capsys):
    memories.create("alice", "one two three")
    memories.create("alice", "four five")
    memories.create("bob", "six")
    worker.run_once()

    assert run(["usage"]) == 0
    lines = capsys.readouterr().out.splitlines()
    today = datetime.now(UTC).date()
    assert lines[0] == f"Usage {today.replace(day=1)} to {today} (UTC)"
    assert lines[1].split() == ["client", "operation", "model", "requests", "input", "tokens",
                                "output", "tokens"]
    assert lines[2].split() == ["alice", "embed", "fake-titan-v2", "2", "5", "0"]
    assert lines[3].split() == ["bob", "embed", "fake-titan-v2", "1", "1", "0"]
    assert lines[4].split() == ["total", "3", "6", "0"]


def test_usage_daily_and_for_one_client(memories, worker, capsys):
    memories.create("alice", "one two")
    memories.create("bob", "three")
    worker.run_once()

    assert run(["usage", "--client", "bob", "--daily"]) == 0
    lines = capsys.readouterr().out.splitlines()
    today = datetime.now(UTC).date()
    assert lines[2].split() == ["bob", str(today), "embed", "fake-titan-v2", "1", "1", "0"]
    assert len(lines) == 4


def test_usage_outside_the_period(memories, worker, capsys):
    memories.create("alice", "x")
    worker.run_once()
    assert run(["usage", "--since", "2020-01-01", "--until", "2020-01-31"]) == 0
    assert "No usage in this period." in capsys.readouterr().out


@pytest.mark.parametrize(
    "args, message",
    [
        (["--since", "2026-12-10", "--until", "2026-12-01"], "is after"),
        (["--client", "nobody"], "No client 'nobody'"),
    ],
)
def test_usage_errors(memories, capsys, args, message):
    assert run(["usage", *args]) == 1
    assert message in capsys.readouterr().err


def test_usage_rejects_bad_dates(capsys):
    with pytest.raises(SystemExit):
        run(["usage", "--since", "13/12/2026"])
    assert "not a date" in capsys.readouterr().err


# ---- db status ----------------------------------------------------------------------


def test_db_status_shows_the_queue(memories, worker, embedder, capsys):
    memories.create("alice", "a")
    embedder.fail_next(rejected())
    worker.run_once()
    memories.create("alice", "b")

    assert run(["db", "status"]) == 0
    out = capsys.readouterr().out
    assert "queue    1 waiting (1 due now), 1 failed; oldest unclaimed" in out
    assert "memcisive reembed --failed" in out
    assert "Is `memcisive worker` running?" not in out


def test_db_status_warns_when_no_worker_seems_to_run(memories, sql, capsys):
    memories.create("alice", "a")
    sql.execute("UPDATE embedding_jobs SET created_at = now() - interval '10 minutes'")
    run(["db", "status"])
    out = capsys.readouterr().out
    assert "oldest unclaimed 10 min" in out
    assert "Is `memcisive worker` running?" in out


def test_db_status_with_an_empty_queue(memories, capsys):
    run(["db", "status"])
    out = capsys.readouterr().out
    assert "queue    0 waiting (0 due now), 0 failed\n" in out
