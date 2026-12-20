"""Prometheus metrics for `memcisive serve` and `memcisive worker`.

Off unless MEMCISIVE_METRICS_PORT is set; then served at http://MEMCISIVE_METRICS_HOST
(default 127.0.0.1):MEMCISIVE_METRICS_PORT/metrics by a separate listener, never on
the API port. Keep that port internal (a private network, or bound to localhost
with the scraper on the same machine): metrics need no token.

Names start with memcisive_. Labels never hold client ids, queries or memory text
(per-client figures are in `memcisive usage`); routes are templates.

API server:
- memcisive_http_requests_total{method, route, status}, memcisive_http_request_duration_seconds
  {method, route}, memcisive_http_requests_in_progress
- memcisive_searches_total{endpoint, mode, rerank}: mode semantic | keyword (the query
  couldn't be embedded); rerank reranked | fallback (requested, failed or
  unavailable) | off (rerank: false)
- memcisive_contexts_total{outcome, reason}: condensed | empty | uncondensed, and why
- memcisive_rate_limited_total{bucket} (requests | context), memcisive_quota_exceeded_total{quota}

Both:
- memcisive_outside_call_duration_seconds{service, outcome}: bedrock_embed,
  bedrock_rerank, anthropic; outcome ok, transient, configuration or input
- memcisive_breaker_state{service} (API server: 0 closed, 1 open, 2 half-open) and
  memcisive_outside_calls_skipped_total{service}: see memcisive.breaker
- memcisive_usage_requests_total / memcisive_usage_tokens_total{operation, model[, direction]}:
  what is billed, as recorded in the usage table
- memcisive_embedding_queue_jobs{state}, memcisive_embedding_queue_oldest_unclaimed_seconds,
  memcisive_embedding_queue_up: read from the database at scrape time (cached 10 s);
  every instance reports the same queue, so aggregate with max()
- memcisive_db_pool_connections{state}, memcisive_db_pool_max, memcisive_db_pool_requests_waiting
- memcisive_info{role}

Worker:
- memcisive_worker_jobs_total{outcome}: ready, retry, failed, paused, lost, gone
- memcisive_worker_chunks_total{source}: embedded (Bedrock call) or reused
- memcisive_worker_paused: 1 while paused after Bedrock refused the key or model

One process per container or unit (uvicorn without --workers), so the default
registry is enough; no multiprocess mode.
"""

import functools
import logging
import threading
import time
from collections.abc import Callable

from prometheus_client import Counter, Gauge, Histogram, start_http_server
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import REGISTRY, Collector

from memcisive import config

logger = logging.getLogger(__name__)

# Seconds: from a fast database read to the LLM's 20 s timeout.
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0)

http_requests = Counter("memcisive_http_requests_total", "HTTP requests handled.",
                        ["method", "route", "status"])
http_duration = Histogram("memcisive_http_request_duration_seconds", "HTTP request duration.",
                          ["method", "route"], buckets=BUCKETS)
http_in_progress = Gauge("memcisive_http_requests_in_progress", "HTTP requests being handled.")

searches = Counter("memcisive_searches_total", "Memory searches (search and context endpoints).",
                   ["endpoint", "mode", "rerank"])
contexts = Counter("memcisive_contexts_total", "Context requests by outcome.",
                   ["outcome", "reason"])

outside_calls = Histogram("memcisive_outside_call_duration_seconds",
                          "Calls to Bedrock and the LLM, by outcome.",
                          ["service", "outcome"], buckets=BUCKETS)

breaker_state = Gauge("memcisive_breaker_state",
                      "Circuit breaker per outside service: 0 closed, 1 open, 2 half-open.",
                      ["service"])
outside_calls_skipped = Counter("memcisive_outside_calls_skipped_total",
                                "Calls skipped because the service's breaker was open.",
                                ["service"])

rate_limited = Counter("memcisive_rate_limited_total",
                       "Requests refused with 429 rate_limited.", ["bucket"])
quota_exceeded = Counter("memcisive_quota_exceeded_total",
                         "Requests refused with 429 quota_exceeded.", ["quota"])

usage_requests = Counter("memcisive_usage_requests_total", "Billed requests recorded.",
                         ["operation", "model"])
usage_tokens = Counter("memcisive_usage_tokens_total", "Billed tokens recorded.",
                       ["operation", "model", "direction"])

worker_jobs = Counter("memcisive_worker_jobs_total", "Embedding jobs processed, by outcome.",
                      ["outcome"])
worker_chunks = Counter("memcisive_worker_chunks_total", "Chunks embedded or reused.", ["source"])
worker_paused = Gauge("memcisive_worker_paused", "1 while the worker is paused (Bedrock refused).")

info = Gauge("memcisive_info", "This process's role.", ["role"])


# ---- helpers -------------------------------------------------------------------


def observe_request(method: str, route: str, status: int, seconds: float) -> None:
    http_requests.labels(method, route, str(status)).inc()
    http_duration.labels(method, route).observe(seconds)


def outside_call(service: str) -> Callable:
    """Decorator for a client method calling an outside service: records its duration
    with outcome ok, or the `kind` of the error it raised (transient, configuration,
    input)."""
    def decorate(method: Callable) -> Callable:
        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            outcome = "ok"
            try:
                return method(*args, **kwargs)
            except Exception as exc:
                outcome = getattr(exc, "kind", "error")
                raise
            finally:
                outside_calls.labels(service, outcome).observe(time.perf_counter() - started)
        return wrapper
    return decorate


def record_usage(operation: str, model: str, requests: int, input_tokens: int,
                 output_tokens: int) -> None:
    usage_requests.labels(operation, model).inc(requests)
    if input_tokens:
        usage_tokens.labels(operation, model, "input").inc(input_tokens)
    if output_tokens:
        usage_tokens.labels(operation, model, "output").inc(output_tokens)


# ---- read at scrape time ---------------------------------------------------------


class QueueCollector(Collector):
    """The embedding queue, from the database; cached so frequent scrapes (or several
    scrapers) don't add load."""

    CACHE_SECONDS = 10.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._read_at = float("-inf")
        self._stats = None
        self._up = 0

    def collect(self):
        with self._lock:
            if time.monotonic() - self._read_at >= self.CACHE_SECONDS:
                self._refresh()
            stats, up = self._stats, self._up
        yield GaugeMetricFamily("memcisive_embedding_queue_up",
                                "1 if the queue could be read from the database.", value=up)
        if stats is None:
            return
        jobs = GaugeMetricFamily("memcisive_embedding_queue_jobs", "Embedding jobs by state.",
                                 labels=["state"])
        jobs.add_metric(["due"], stats.due)
        jobs.add_metric(["scheduled"], stats.waiting - stats.due)
        jobs.add_metric(["failed"], stats.failed)
        yield jobs
        yield GaugeMetricFamily(
            "memcisive_embedding_queue_oldest_unclaimed_seconds",
            "Age of the oldest job no worker has picked up (0 if none): large means no "
            "worker is running.", value=stats.oldest_unclaimed_seconds or 0.0)

    def _refresh(self) -> None:
        from memcisive import db
        from memcisive.memories.jobs import JobAdmin

        self._read_at = time.monotonic()
        try:
            self._stats, self._up = JobAdmin(db.get_pool()).stats(), 1
        except Exception as exc:  # database down: report it, don't fail the scrape
            logger.debug("Queue metrics unavailable: %s", exc)
            self._stats, self._up = None, 0


class PoolCollector(Collector):
    """Connections of this process's open database pools (none opened for metrics)."""

    def collect(self):
        from memcisive import db

        stats = db.pool_stats()
        if not stats:
            return
        connections = GaugeMetricFamily("memcisive_db_pool_connections",
                                        "Database connections of this process.",
                                        labels=["state"])
        size = sum(s.get("pool_size", 0) for s in stats)
        idle = sum(s.get("pool_available", 0) for s in stats)
        connections.add_metric(["in_use"], size - idle)
        connections.add_metric(["idle"], idle)
        yield connections
        yield GaugeMetricFamily("memcisive_db_pool_max", "Most connections this process may open.",
                                value=sum(s.get("pool_max", 0) for s in stats))
        yield GaugeMetricFamily("memcisive_db_pool_requests_waiting",
                                "Requests waiting for a database connection.",
                                value=sum(s.get("requests_waiting", 0) for s in stats))


# ---- the listener ----------------------------------------------------------------

_started_lock = threading.Lock()
_collectors: list[Collector] = []


def register_collectors(registry=REGISTRY) -> None:
    """Add the scrape-time collectors (once)."""
    with _started_lock:
        if not _collectors:
            _collectors.extend([QueueCollector(), PoolCollector()])
            for collector in _collectors:
                registry.register(collector)


def start(role: str) -> tuple[str, int] | None:
    """Serve metrics if MEMCISIVE_METRICS_PORT is set; returns (host, port), or None if off."""
    port = config.get_metrics_port()
    if port is None:
        return None
    host = config.get_metrics_host()
    info.labels(role).set(1)
    register_collectors()
    start_http_server(port, addr=host)  # a daemon thread; raises OSError if the port is taken
    logger.info("Metrics at http://%s:%d/metrics", host, port)
    return host, port
