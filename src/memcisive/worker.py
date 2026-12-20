"""`memcisive worker`: embeds new memories in the background.

Loop: claim due jobs (up to MEMCISIVE_WORKER_CONCURRENCY at a time), embed each
memory's chunks with Bedrock in a thread pool, then store the vectors, mark the
memory ready and record the client's usage in one transaction. When there is
nothing to do it sleeps until a new memory's NOTIFY, the next retry falls due,
or POLL_INTERVAL passes (a fallback in case a notification is missed).

Failures (see embeddings.EmbeddingError.kind):
- transient (throttling, Bedrock or network trouble): retried with growing
  delays; after MAX_ATTEMPTS the memory is marked failed.
- configuration (expired API key, no model access): not the memory's fault.
  The job goes back without using up an attempt and the worker pauses
  claiming for CONFIGURATION_PAUSE, logging the error each time.
- input (Bedrock rejected the text): the memory is marked failed at once.

Any number of workers can run, on any servers: jobs are leased with
FOR UPDATE SKIP LOCKED, so each is processed by one worker at a time.
"""

import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import timedelta

import psycopg
from psycopg_pool import PoolTimeout

from memcisive import db, metrics
from memcisive.config import get_database_url
from memcisive.embeddings import Embedder, EmbeddingError
from memcisive.memories.jobs import MAX_ATTEMPTS, EmbeddingJobs, Job, retry_delay, usage_of
from memcisive.memories.store import EMBEDDING_JOBS_CHANNEL
from memcisive.usage import Usage

logger = logging.getLogger(__name__)

POLL_INTERVAL = 30.0  # seconds
CONFIGURATION_PAUSE = timedelta(seconds=60)
RECONNECT_DELAY = 5.0  # seconds, after losing the database


class Worker:
    def __init__(
        self,
        jobs: EmbeddingJobs,
        embedder: Embedder,
        concurrency: int,
        poll_interval: float = POLL_INTERVAL,
    ) -> None:
        self.jobs = jobs
        self.embedder = embedder
        self.concurrency = concurrency
        self.poll_interval = poll_interval
        self._paused_until = 0.0  # time.monotonic() value
        self._lock = threading.Lock()
        metrics.worker_paused.set_function(lambda: float(self._pause_remaining() > 0))

    # ---- one job --------------------------------------------------------

    def process(self, job: Job) -> str:
        """Embed one claimed job. Returns the outcome (for logs and tests):
        ready, retry, failed, paused, lost (another worker took over) or gone (deleted)."""
        model = self.embedder.model
        chunks = self.jobs.chunks(job)
        if not chunks:  # deleted (with its job) since it was claimed
            return "gone"

        reusable = self.jobs.reusable_vectors(job, model)
        vectors = []  # (chunk, vector) for every chunk, new or reused
        done = []  # (chunk, Embedding) for the Bedrock calls made
        try:
            for chunk in chunks:
                if (reused := reusable.get(chunk.content)) is not None:
                    vectors.append((chunk, reused))
                    continue
                embedding = self.embedder.embed(chunk.content)
                done.append((chunk, embedding))
                vectors.append((chunk, embedding.vector))
        except EmbeddingError as exc:
            usage = usage_of(model, done)
            match exc.kind:
                case "input":
                    self.jobs.fail(job, str(exc), usage)
                    logger.warning("Memory %s of %s failed: %s", job.memory_id, job.client_id, exc)
                    return "failed"
                case "configuration":
                    self.jobs.retry_later(job, str(exc), CONFIGURATION_PAUSE, usage,
                                          count_attempt=False)
                    self._pause(exc)
                    return "paused"
                case _:
                    return self._retry_or_fail(job, str(exc), usage)

        metrics.worker_chunks.labels("embedded").inc(len(done))
        metrics.worker_chunks.labels("reused").inc(len(vectors) - len(done))
        if not self.jobs.complete(job, model, vectors, usage_of(model, done)):
            logger.info("Memory %s: lease lost, result discarded", job.memory_id)
            return "lost"
        logger.info(
            "Embedded memory %s of %s: %d chunk(s), %d reused, %d token(s)",
            job.memory_id, job.client_id, len(vectors), len(vectors) - len(done),
            sum(e.input_tokens for _, e in done),
        )
        return "ready"

    def _retry_or_fail(self, job: Job, error: str, usage: Usage | None = None) -> str:
        if job.attempt >= MAX_ATTEMPTS:
            self.jobs.fail(job, f"Gave up after {job.attempt} attempts. Last error: {error}", usage)
            logger.warning("Memory %s of %s failed after %d attempts: %s",
                           job.memory_id, job.client_id, job.attempt, error)
            return "failed"
        delay = retry_delay(job.attempt)
        self.jobs.retry_later(job, error, delay, usage)
        logger.info("Memory %s: attempt %d failed (%s); retrying in %ds",
                    job.memory_id, job.attempt, error, delay.total_seconds())
        return "retry"

    def _process_safely(self, job: Job) -> str:
        """process(), for the thread pool: an unexpected error must not kill the worker."""
        outcome = self._process_or_recover(job)
        metrics.worker_jobs.labels(outcome).inc()
        return outcome

    def _process_or_recover(self, job: Job) -> str:
        try:
            return self.process(job)
        except Exception as exc:
            logger.exception("Unexpected error embedding memory %s", job.memory_id)
            try:
                return self._retry_or_fail(job, f"Internal error: {type(exc).__name__}")
            except Exception:
                return "lost"  # e.g. database down: the lease runs out and the job is retried

    def _pause(self, exc: EmbeddingError) -> None:
        with self._lock:
            self._paused_until = time.monotonic() + CONFIGURATION_PAUSE.total_seconds()
        logger.error(
            "Bedrock refused the request: %s. Check MEMCISIVE_BEDROCK_API_KEY, "
            "MEMCISIVE_BEDROCK_REGION and model access (memcisive bedrock check). "
            "Pausing for %ds.", exc, CONFIGURATION_PAUSE.total_seconds(),
        )

    def _pause_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._paused_until - time.monotonic())

    # ---- the loop -------------------------------------------------------

    def run_once(self) -> list[str]:
        """Claim what's due (up to `concurrency`) and process it here; for tests and scripts."""
        if self._pause_remaining():
            return []
        return [self._process_safely(job) for job in self.jobs.claim(self.concurrency)]

    def run(self, stop: threading.Event) -> None:
        """Process jobs until `stop` is set, then finish the jobs in hand and return."""
        listener: psycopg.Connection | None = None
        running: set[Future] = set()
        with ThreadPoolExecutor(self.concurrency, thread_name_prefix="memcisive-embed") as pool:
            while not stop.is_set():
                try:
                    if listener is None:
                        listener = _listen()
                    running = {f for f in running if not f.done()}
                    free = self.concurrency - len(running)
                    if free == 0:
                        wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
                        continue
                    claimed = [] if self._pause_remaining() else self.jobs.claim(free)
                    running |= {pool.submit(self._process_safely, job) for job in claimed}
                    if claimed and len(claimed) == free:
                        continue  # maybe more due: claim again when a slot frees up
                    self._sleep(listener, stop, running)
                except (psycopg.OperationalError, PoolTimeout) as exc:
                    logger.warning("Database unavailable (%s); retrying in %ds",
                                   exc, RECONNECT_DELAY)
                    if listener is not None:
                        listener.close()
                        listener = None
                    stop.wait(RECONNECT_DELAY)
            if listener is not None:
                listener.close()
            # Leaving the with block waits for the jobs in hand.

    def _sleep(self, listener: psycopg.Connection, stop: threading.Event,
               running: set[Future]) -> None:
        """Wait for a NOTIFY, the next due retry, a free slot, the poll interval or stop."""
        timeout = self.poll_interval
        if paused := self._pause_remaining():
            timeout = min(timeout, paused)
        elif (due := self.jobs.seconds_until_next_due()) is not None:
            timeout = min(timeout, due)
        deadline = time.monotonic() + timeout
        while not stop.is_set() and (remaining := deadline - time.monotonic()) > 0:
            if any(listener.notifies(timeout=min(remaining, 1.0), stop_after=1)):
                return
            if running and any(f.done() for f in running):
                return


def _listen() -> psycopg.Connection:
    conn = psycopg.connect(
        get_database_url(), autocommit=True, connect_timeout=db.CONNECT_TIMEOUT_SECONDS,
        application_name="memcisive-worker",
    )
    conn.execute(f"LISTEN {EMBEDDING_JOBS_CHANNEL}")
    return conn


def check_startup() -> None:
    """Fail closed, like the API server: migrated schema and a role that RLS applies to."""
    db.check_schema()
    db.check_role()


def get_embedding_jobs() -> EmbeddingJobs:
    return EmbeddingJobs(db.get_pool())
