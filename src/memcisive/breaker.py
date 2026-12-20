"""Circuit breakers for the API server's calls to Bedrock and the LLM.

When an outside service is down, slow or refusing the key, every request would
otherwise wait for its own timeout (seconds each) before falling back. A breaker
counts consecutive failures per service in this process; after
FAILURE_THRESHOLD of them it opens, and calls are skipped for OPEN_SECONDS:
requests fall back at once (keyword search, search order, uncondensed memories).
Then one request is let through as a probe: if it succeeds the breaker closes,
otherwise it stays open for another OPEN_SECONDS.

Only failures that say the service is unusable count: transient (timeout,
connection, 429, 5xx) and configuration (key refused, no model access). An
input error is about one request's data and leaves the breaker alone.

Per process, not shared: each API server instance finds out for itself, which
needs no coordination and costs at most FAILURE_THRESHOLD slow requests per
instance. The worker has its own handling (pause on configuration errors,
backoff per memory) and uses no breaker.

Services: bedrock_embed (search queries), bedrock_rerank, anthropic.
"""

import logging
import threading
import time
from typing import Literal

from memcisive import metrics
from memcisive.logs import throttled

logger = logging.getLogger(__name__)

FAILURE_THRESHOLD = 5  # consecutive failures that open the breaker
OPEN_SECONDS = 30.0  # how long calls are skipped before a probe

State = Literal["closed", "open", "half_open"]
_STATE_VALUES = {"closed": 0, "open": 1, "half_open": 2}


class CircuitBreaker:
    def __init__(self, service: str, failure_threshold: int = FAILURE_THRESHOLD,
                 open_seconds: float = OPEN_SECONDS) -> None:
        self.service = service
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = 0.0
        self._state: State = "closed"
        self._probing = False
        metrics.breaker_state.labels(service).set(0)

    @property
    def state(self) -> State:
        with self._lock:
            return self._current()

    def allow(self) -> bool:
        """Whether to call the service now. While open, False (and counted as skipped);
        once OPEN_SECONDS have passed, True for one probe at a time."""
        with self._lock:
            state = self._current()
            if state == "closed":
                return True
            if state == "half_open" and not self._probing:
                self._probing = True
                return True
        metrics.outside_calls_skipped.labels(self.service).inc()
        throttled(logger, logging.WARNING, f"breaker-skip-{self.service}",
                  "%s is failing: call skipped, falling back (breaker open)", self.service)
        return False

    def success(self) -> None:
        with self._lock:
            was = self._state
            self._failures, self._probing = 0, False
            self._set("closed")
        if was != "closed":
            logger.info("%s answers again: breaker closed", self.service)

    def failure(self) -> None:
        with self._lock:
            self._failures += 1
            probe_failed = self._probing
            self._probing = False
            if not probe_failed and (self._state == "open" or
                                     self._failures < self.failure_threshold):
                return
            self._opened_at = time.monotonic()
            self._set("open")
        logger.warning("%s failed %s: breaker open, calls skipped for %.0f s",
                       self.service,
                       "again" if probe_failed else f"{self.failure_threshold} times in a row",
                       self.open_seconds)

    def record(self, kind: str | None) -> None:
        """Count one call's outcome: None (succeeded) or the error's kind. Any other
        kind ("input", or "other" for an unexpected exception) says nothing about the
        service: it only ends a probe, so the next request probes again."""
        if kind is None:
            self.success()
        elif kind in ("transient", "configuration"):
            self.failure()
        else:
            with self._lock:
                self._probing = False

    def _current(self) -> State:
        if self._state == "open" and time.monotonic() - self._opened_at >= self.open_seconds:
            self._set("half_open")
        return self._state

    def _set(self, state: State) -> None:
        self._state = state
        metrics.breaker_state.labels(self.service).set(_STATE_VALUES[state])


_breakers_lock = threading.Lock()
_breakers: dict[str, CircuitBreaker] = {}


def breaker_for(service: str) -> CircuitBreaker:
    """This process's breaker for `service`."""
    with _breakers_lock:
        if service not in _breakers:
            _breakers[service] = CircuitBreaker(service)
        return _breakers[service]


def reset_breakers() -> None:
    """Close every breaker (tests)."""
    with _breakers_lock:
        _breakers.clear()
