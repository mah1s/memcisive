"""The embedding worker, with a fake embedder and the real database."""

import threading
import time
from datetime import timedelta

import psycopg
import pytest

from fakes import FakeEmbedder, configuration, rejected, transient, vector_for
from memcisive.cli import run
from memcisive.memories import jobs as jobs_module
from memcisive.memories.jobs import MAX_ATTEMPTS, EmbeddingJobs, retry_delay
from memcisive.memories.store import get_memory_store
from memcisive.worker import Worker, get_embedding_jobs

LONG_TEXT = "\n\n".join(f"Paragraph {i}. " + "word " * 300 for i in range(4))  # 4 chunks


@pytest.fixture
def memories(store):
    store.create("alice")
    store.create("bob")
    return get_memory_store()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def worker(embedder):
    return Worker(get_embedding_jobs(), embedder, concurrency=4, poll_interval=60)


@pytest.fixture
def sql(migrated_database):
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        yield conn


def as_client(sql, client_id, query, params=()):
    with sql.transaction():
        sql.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
        return sql.execute(query, params).fetchall()


def job_row(sql, memory_id):
    """(attempts, seconds until due, last_error), or None if the job is gone."""
    row = sql.execute(
        "SELECT attempts, extract(epoch FROM run_after - now()), last_error "
        "FROM embedding_jobs WHERE memory_id = %s",
        (memory_id,),
    ).fetchone()
    return None if row is None else (row[0], float(row[1]), row[2])


def make_due(sql, memory_id=None):
    """Pretend the retry delay (or lease) has passed."""
    sql.execute(
        "UPDATE embedding_jobs SET run_after = now() - interval '1 second' "
        "WHERE run_after < 'infinity'" + (" AND memory_id = %s" if memory_id else ""),
        (memory_id,) if memory_id else (),
    )


def usage(sql, client_id):
    return as_client(
        sql, client_id,
        "SELECT operation, model, requests, input_tokens FROM client_usage",
    )


# ---- success ------------------------------------------------------------------------


def test_embeds_a_memory_and_marks_it_ready(memories, worker, embedder, sql):
    memory = memories.create("alice", "the user prefers green tea").memory

    assert worker.run_once() == ["ready"]

    assert memories.get("alice", memory.id).status == "ready"
    [(embedding, model)] = as_client(
        sql, "alice", "SELECT embedding::text, embedding_model FROM memory_chunks"
    )
    stored = [float(v) for v in embedding.strip("[]").split(",")]
    assert stored == pytest.approx(vector_for("the user prefers green tea"), abs=1e-3)  # halfvec
    assert model == "fake-titan-v2"
    assert job_row(sql, memory.id) is None
    assert usage(sql, "alice") == [("embed", "fake-titan-v2", 1, 5)]


def test_every_chunk_is_embedded(memories, worker, embedder, sql):
    memory = memories.create("alice", LONG_TEXT).memory
    chunks = memories.chunks("alice", memory.id)
    assert len(chunks) > 1

    assert worker.run_once() == ["ready"]

    assert embedder.calls == chunks
    rows = as_client(sql, "alice", "SELECT count(*) FROM memory_chunks WHERE embedding IS NULL")
    assert rows == [(0,)]
    [(_, _, requests, tokens)] = usage(sql, "alice")
    assert requests == len(chunks)
    assert tokens == sum(len(c.split()) for c in chunks)


def test_usage_is_kept_per_client_and_adds_up(memories, worker, sql):
    memories.create("alice", "one two three")
    memories.create("alice", "four five")
    memories.create("bob", "six")

    assert sorted(worker.run_once()) == ["ready"] * 3

    assert usage(sql, "alice") == [("embed", "fake-titan-v2", 2, 5)]
    assert usage(sql, "bob") == [("embed", "fake-titan-v2", 1, 1)]


def test_each_clients_vectors_go_to_its_own_chunks(memories, worker, sql):
    alice = memories.create("alice", "alice text").memory
    bob = memories.create("bob", "bob text").memory
    worker.run_once()

    for client_id, memory in (("alice", alice), ("bob", bob)):
        rows = as_client(
            sql, client_id, "SELECT memory_id, embedding IS NOT NULL FROM memory_chunks"
        )
        assert rows == [(memory.id, True)]


def test_jobs_are_claimed_once_across_workers(memories, sql):
    for i in range(6):
        memories.create("alice", f"memory {i}")
    queue = get_embedding_jobs()
    first, second = queue.claim(4), queue.claim(4)
    assert len(first) == 4 and len(second) == 2
    assert not {j.memory_id for j in first} & {j.memory_id for j in second}
    assert queue.claim(4) == []  # all leased


def test_concurrent_workers_embed_each_memory_once(memories, sql):
    ids = [memories.create("alice", f"memory {i}").memory.id for i in range(20)]
    embedders = [FakeEmbedder(), FakeEmbedder(), FakeEmbedder()]
    workers = [Worker(get_embedding_jobs(), e, concurrency=2) for e in embedders]

    def drain(w):
        while w.run_once():
            pass

    threads = [threading.Thread(target=drain, args=(w,)) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(len(e.calls) for e in embedders) == 20
    statuses = {memories.get("alice", i).status for i in ids}
    assert statuses == {"ready"}
    assert usage(sql, "alice")[0][2] == 20


# ---- failures -----------------------------------------------------------------------


def test_transient_errors_are_retried_later(memories, worker, embedder, sql):
    memory = memories.create("alice", "tea").memory
    embedder.fail_next(transient())

    assert worker.run_once() == ["retry"]
    attempts, due_in, error = job_row(sql, memory.id)
    assert attempts == 1
    assert 20 < due_in < 40  # about 30 s
    assert "ThrottlingException" in error
    assert memories.get("alice", memory.id).status == "pending"
    assert worker.run_once() == []  # not due yet

    make_due(sql)
    assert worker.run_once() == ["ready"]
    assert memories.get("alice", memory.id).status == "ready"


def test_gives_up_after_max_attempts(memories, worker, embedder, sql):
    memory = memories.create("alice", "tea").memory
    embedder.fail_next(*[transient()] * MAX_ATTEMPTS)

    outcomes = []
    for _ in range(MAX_ATTEMPTS):
        make_due(sql)
        outcomes += worker.run_once()

    assert outcomes == ["retry"] * (MAX_ATTEMPTS - 1) + ["failed"]
    assert memories.get("alice", memory.id).status == "failed"
    attempts, due_in, error = job_row(sql, memory.id)
    assert attempts == MAX_ATTEMPTS
    assert due_in == float("inf")  # kept for its error, never due
    assert error.startswith(f"Gave up after {MAX_ATTEMPTS} attempts")
    make_due(sql)
    assert worker.run_once() == []


def test_rejected_text_fails_at_once(memories, worker, embedder, sql):
    memory = memories.create("alice", "tea").memory
    embedder.fail_next(rejected())

    assert worker.run_once() == ["failed"]
    assert memories.get("alice", memory.id).status == "failed"
    assert job_row(sql, memory.id)[2] == "ValidationException (HTTP 400): the text was rejected."


def test_configuration_errors_pause_without_using_attempts(memories, worker, embedder, sql):
    memory = memories.create("alice", "tea").memory
    embedder.fail_next(configuration())

    assert worker.run_once() == ["paused"]
    attempts, due_in, error = job_row(sql, memory.id)
    assert attempts == 0  # given back: the memory isn't at fault
    assert 50 < due_in < 70
    assert "key expired" in error
    assert memories.get("alice", memory.id).status == "pending"

    make_due(sql)
    assert worker.run_once() == []  # the worker itself is paused too
    worker._paused_until = 0
    assert worker.run_once() == ["ready"]


def test_usage_is_recorded_for_chunks_embedded_before_a_failure(memories, worker, embedder, sql):
    memory = memories.create("alice", LONG_TEXT).memory
    first_chunk = memories.chunks("alice", memory.id)[0]
    embedder.fail_next()  # nothing yet
    original = embedder.embed

    calls = []

    def fail_second(text):
        calls.append(text)
        if len(calls) == 2:
            raise transient()
        return original(text)

    embedder.embed = fail_second
    assert worker.run_once() == ["retry"]
    assert usage(sql, "alice") == [("embed", "fake-titan-v2", 1, len(first_chunk.split()))]
    no_vectors = as_client(sql, "alice", "SELECT count(*) FROM memory_chunks WHERE embedding IS NOT NULL")
    assert no_vectors == [(0,)]  # vectors are stored only all together


def test_unexpected_errors_are_retried_and_do_not_stop_the_worker(memories, worker, embedder, sql):
    memory = memories.create("alice", "tea").memory
    embedder.fail_next(KeyError("bug"))

    assert worker.run_once() == ["retry"]
    assert job_row(sql, memory.id)[2] == "Internal error: KeyError"


def test_retry_delays_grow_to_one_hour():
    for attempt, seconds in [(1, 30), (2, 120), (3, 480), (4, 1920), (5, 3600), (9, 3600)]:
        delay = retry_delay(attempt).total_seconds()
        assert seconds * 0.8 <= delay <= seconds * 1.2


# ---- races --------------------------------------------------------------------------


def test_a_worker_that_lost_its_lease_changes_nothing(memories, embedder, sql):
    memory = memories.create("alice", "tea").memory
    queue = get_embedding_jobs()
    slow_worker = Worker(queue, embedder, concurrency=1)
    [stale] = queue.claim(1)
    make_due(sql)  # lease ran out ...
    [current] = queue.claim(1)  # ... and another worker took the job
    assert current.attempt == stale.attempt + 1

    assert slow_worker.process(stale) == "lost"
    assert memories.get("alice", memory.id).status == "pending"
    assert job_row(sql, memory.id)[0] == current.attempt
    assert usage(sql, "alice")[0][2] == 1  # the Bedrock call still counts

    assert slow_worker.process(current) == "ready"


def test_a_crashed_workers_job_is_picked_up_after_the_lease(memories, worker, sql):
    memory = memories.create("alice", "tea").memory
    get_embedding_jobs().claim(1)  # claimed, then the worker "crashes"
    assert worker.run_once() == []
    assert job_row(sql, memory.id)[1] > jobs_module.LEASE.total_seconds() - 60

    make_due(sql)
    assert worker.run_once() == ["ready"]


def test_memory_deleted_while_embedding(memories, embedder, sql):
    memory = memories.create("alice", "tea").memory
    queue = get_embedding_jobs()
    [job] = queue.claim(1)
    original = embedder.embed

    def delete_then_embed(text):
        memories.delete("alice", memory.id)
        return original(text)

    embedder.embed = delete_then_embed
    assert Worker(queue, embedder, 1).process(job) == "lost"
    assert job_row(sql, memory.id) is None


def test_memory_deleted_before_processing(memories, worker, sql):
    memory = memories.create("alice", "tea").memory
    queue = get_embedding_jobs()
    [job] = queue.claim(1)
    memories.delete("alice", memory.id)
    assert worker.process(job) == "gone"


def test_client_deleted_while_embedding(memories, embedder, store, sql):
    memories.create("alice", "tea")
    queue = get_embedding_jobs()
    [job] = queue.claim(1)
    original = embedder.embed

    def delete_client_then_embed(text):
        store.delete("alice")
        return original(text)

    embedder.embed = delete_client_then_embed
    assert Worker(queue, embedder, 1).process(job) == "lost"
    assert sql.execute("SELECT count(*) FROM embedding_jobs").fetchone()[0] == 0


# ---- the loop -----------------------------------------------------------------------


@pytest.fixture
def running_worker(worker):
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,))
    thread.start()
    yield worker
    stop.set()
    thread.join(timeout=10)
    assert not thread.is_alive(), "worker did not stop"


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_running_worker_wakes_on_new_memories(memories, running_worker):
    time.sleep(0.3)  # let it go idle (poll interval is 60 s, so only NOTIFY can wake it)
    started = time.monotonic()
    memory = memories.create("alice", "wake up").memory
    assert wait_for(lambda: memories.get("alice", memory.id).status == "ready")
    assert time.monotonic() - started < 3


def test_running_worker_handles_many_memories(memories, running_worker):
    ids = [memories.create("alice", f"memory {i}").memory.id for i in range(15)]
    assert wait_for(lambda: all(memories.get("alice", i).status == "ready" for i in ids))


def test_running_worker_wakes_when_a_retry_is_due(memories, running_worker, embedder, sql,
                                                  monkeypatch):
    monkeypatch.setattr(jobs_module, "retry_delay", lambda attempt: timedelta(seconds=1))
    monkeypatch.setattr("memcisive.worker.retry_delay", lambda attempt: timedelta(seconds=1))
    embedder.fail_next(transient())
    memory = memories.create("alice", "tea").memory
    assert wait_for(lambda: memories.get("alice", memory.id).status == "ready")


def test_stop_finishes_quickly_when_idle(worker):
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,))
    thread.start()
    time.sleep(0.3)
    started = time.monotonic()
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert time.monotonic() - started < 2.5


# ---- CLI ----------------------------------------------------------------------------


def test_worker_command_needs_bedrock_settings(capsys):
    assert run(["worker"]) == 1
    assert "MEMCISIVE_BEDROCK_API_KEY is not set" in capsys.readouterr().err


def test_worker_command_rejects_bad_concurrency(monkeypatch, capsys):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "k")
    assert run(["worker", "--concurrency", "0"]) == 1
    assert "between 1 and 32" in capsys.readouterr().err
    monkeypatch.setenv("MEMCISIVE_WORKER_CONCURRENCY", "x")
    assert run(["worker"]) == 1
    assert "MEMCISIVE_WORKER_CONCURRENCY" in capsys.readouterr().err


# ---- reusing vectors ----------------------------------------------------------------


def test_identical_text_reuses_the_clients_vectors(memories, worker, embedder, sql):
    first = memories.create("alice", LONG_TEXT).memory
    worker.run_once()
    calls_before = len(embedder.calls)
    usage_before = usage(sql, "alice")

    second = memories.create("alice", LONG_TEXT).memory
    assert worker.run_once() == ["ready"]

    assert len(embedder.calls) == calls_before  # no Bedrock call
    assert usage(sql, "alice") == usage_before  # nothing to bill
    vectors = as_client(
        sql, "alice",
        "SELECT memory_id, chunk_index, embedding::text FROM memory_chunks ORDER BY chunk_index",
    )
    by_memory = {m: [v for mid, _, v in vectors if mid == m] for m in (first.id, second.id)}
    assert by_memory[first.id] == by_memory[second.id]


def test_vectors_are_never_reused_across_clients(memories, worker, embedder, sql):
    memories.create("alice", "the same words")
    worker.run_once()
    memories.create("bob", "the same words")
    worker.run_once()

    assert embedder.calls == ["the same words", "the same words"]
    assert usage(sql, "bob") == [("embed", "fake-titan-v2", 1, 3)]


def test_vectors_of_another_model_are_not_reused(memories, worker, embedder, sql):
    memories.create("alice", "tea")
    worker.run_once()
    embedder.model = "another-model"
    memories.create("alice", "tea")
    assert worker.run_once() == ["ready"]
    assert embedder.calls == ["tea", "tea"]


def test_different_text_is_not_reused(memories, worker, embedder):
    memories.create("alice", "tea")
    worker.run_once()
    memories.create("alice", "coffee")
    worker.run_once()
    assert embedder.calls == ["tea", "coffee"]


# ---- through the API ----------------------------------------------------------------


def test_memory_added_through_the_api_becomes_ready(client, store, worker):
    from conftest import add_memory, bearer, get_token

    token = get_token(client, store.create("agent"))
    created = add_memory(client, token, {"content": "the user prefers green tea"}).json()
    assert created["status"] == "pending"

    assert worker.run_once() == ["ready"]

    fetched = client.get(f"/v1/memories/{created['id']}", headers=bearer(token)).json()
    assert fetched["status"] == "ready"
    listed = client.get("/v1/memories", headers=bearer(token)).json()["data"]
    assert [m["status"] for m in listed] == ["ready"]
