"""Per-client rate limits and monthly quotas.

Rate limits (on by default): requests per minute per client, counted in each API
server's memory (a token bucket: bursts up to the limit, refilled evenly over a
minute). Every /v1 data request counts against MEMCISIVE_RATE_LIMIT (default 600);
/v1/memories/context also against MEMCISIVE_CONTEXT_RATE_LIMIT (default 60), since
each calls the LLM. With N API servers behind a load balancer, a client can get up
to N times the limit. Over it: 429 rate_limited with Retry-After.

Quotas (off unless set for a client): stored memories (checked when adding one),
embedding tokens per calendar month (UTC; checked when adding a memory) and LLM
tokens for condensing per month (checked at /context). Usage is read from the
database and cached CACHE_SECONDS per client, so a client can go a little over
before requests are refused. Each server adds the memories it accepts and the
condensing tokens it uses to its cached figures, so those quotas hold within a
server; other servers' use, and embedding tokens (recorded by workers), show up
at the next read. Over: 429
quota_exceeded, with Retry-After until the next month for monthly quotas.

Overrides per client (table client_limits, `memcisive set-limits`) are read with the
same cache: changes apply within CACHE_SECONDS on every server, without a restart.
If the database can't be read, the server defaults apply and no quota is enforced
(availability over strictness; the request itself still needs the database).
"""

import logging
import math
import threading
import time
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime

from fastapi import Depends
from psycopg_pool import ConnectionPool

from memcisive import config, db, metrics
from memcisive.auth import Client, require_client
from memcisive.errors import APIError
from memcisive.logs import throttled

logger = logging.getLogger(__name__)

CACHE_SECONDS = 60.0
QUOTAS = ("max_memories", "embed_tokens_per_month", "condense_tokens_per_month")
RATES = ("requests_per_minute", "context_requests_per_minute")


@dataclass(frozen=True)
class ClientLimits:
    """A client's overrides as stored: None = the default (server rate, no quota);
    a rate of 0 = no rate limit."""

    requests_per_minute: int | None = None
    context_requests_per_minute: int | None = None
    max_memories: int | None = None
    embed_tokens_per_month: int | None = None
    condense_tokens_per_month: int | None = None

    def effective_rate(self, name: str) -> int | None:
        """The rate that applies (None = no limit)."""
        value = getattr(self, name)
        if value is None:
            value = (config.get_rate_limit() if name == "requests_per_minute"
                     else config.get_context_rate_limit())
        return value or None


@dataclass(frozen=True)
class Used:
    """A client's usage counted against quotas."""

    memories: int = 0
    embed_tokens: int = 0  # this month
    condense_tokens: int = 0  # this month, input + output


class LimitStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def get(self, client_id: str) -> ClientLimits:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"SELECT {', '.join(f.name for f in fields(ClientLimits))} "
                "FROM client_limits WHERE client_id = %s", (client_id,)).fetchone()
        return ClientLimits(*row) if row else ClientLimits()

    def set(self, client_id: str, **changes: int | None) -> ClientLimits:
        """Change some overrides (None = back to the default); raises ValueError for an
        unknown client or invalid value."""
        for name, value in changes.items():
            if name not in RATES + QUOTAS:
                raise ValueError(f"Unknown limit {name!r}.")
            if value is not None and (value < 0 or (name in QUOTAS and value == 0)):
                raise ValueError(f"{name} must be {'positive' if name in QUOTAS else '0 or more'}.")
        with self._pool.connection() as conn:
            if not conn.execute("SELECT 1 FROM clients WHERE id = %s", (client_id,)).fetchone():
                raise ValueError(f"No client {client_id!r}.")
            limits = replace(self.get(client_id), **changes)
            names = [f.name for f in fields(ClientLimits)]
            conn.execute(
                f"""
                INSERT INTO client_limits (client_id, {', '.join(names)})
                VALUES (%s, {', '.join(['%s'] * len(names))})
                ON CONFLICT (client_id) DO UPDATE SET
                    {', '.join(f'{n} = EXCLUDED.{n}' for n in names)}, updated_at = now()
                """,
                (client_id, *(getattr(limits, n) for n in names)),
            )
        return limits

    def used(self, client_id: str) -> Used:
        month = datetime.now(UTC).date().replace(day=1)
        with self._pool.connection() as conn:
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
            memories = conn.execute("SELECT count(*) FROM memories WHERE client_id = %s",
                                    (client_id,)).fetchone()[0]
            embed, condense = conn.execute(
                """
                SELECT coalesce(sum(input_tokens) FILTER (WHERE operation = 'embed'), 0),
                       coalesce(sum(input_tokens + output_tokens)
                                FILTER (WHERE operation = 'condense'), 0)
                FROM client_usage WHERE client_id = %s AND day >= %s
                """, (client_id, month)).fetchone()
        return Used(memories, int(embed), int(condense))


# ---- rate limits -------------------------------------------------------------------


class RateLimiter:
    """Token buckets per (client, bucket), in this process."""

    IDLE_SECONDS = 300.0  # forget buckets untouched this long (they are full again)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], tuple[float, float]] = {}  # tokens, updated
        self._swept = time.monotonic()

    def take(self, client_id: str, bucket: str, per_minute: int) -> float:
        """Take one request from the bucket: 0 if allowed, otherwise the seconds until
        one is available."""
        now = time.monotonic()
        rate = per_minute / 60.0
        with self._lock:
            tokens, updated = self._buckets.get((client_id, bucket), (float(per_minute), now))
            tokens = min(float(per_minute), tokens + max(0.0, now - updated) * rate)
            if tokens >= 1.0:
                self._buckets[(client_id, bucket)] = (tokens - 1.0, now)
                wait = 0.0
            else:
                self._buckets[(client_id, bucket)] = (tokens, now)
                wait = (1.0 - tokens) / rate
            if now - self._swept > self.IDLE_SECONDS:
                self._sweep(now)
        return wait

    def _sweep(self, now: float) -> None:
        self._swept = now
        for key, (_, updated) in list(self._buckets.items()):
            if now - updated > self.IDLE_SECONDS:
                del self._buckets[key]

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = RateLimiter()


# ---- cached per-client figures ------------------------------------------------------------


class LimitCache:
    """Each client's overrides and usage, read at most once per CACHE_SECONDS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._limits: dict[str, tuple[float, ClientLimits]] = {}
        self._used: dict[str, tuple[float, Used]] = {}

    def limits(self, client_id: str) -> ClientLimits:
        return self._cached(self._limits, client_id,
                            lambda: LimitStore(db.get_pool()).get(client_id), ClientLimits())

    def used(self, client_id: str) -> Used | None:
        return self._cached(self._used, client_id,
                            lambda: LimitStore(db.get_pool()).used(client_id), None)

    def count(self, client_id: str, memories: int = 0, condense_tokens: int = 0) -> None:
        """Add this server's own use to the cached figures, so quotas hold between reads
        (within this server; others catch up on their next read)."""
        with self._lock:
            hit = self._used.get(client_id)
            if hit:
                used = hit[1]
                self._used[client_id] = (hit[0], replace(
                    used, memories=used.memories + memories,
                    condense_tokens=used.condense_tokens + condense_tokens))

    def _cached(self, cache, client_id, read, fallback):
        now = time.monotonic()
        with self._lock:
            hit = cache.get(client_id)
        if hit and now - hit[0] < CACHE_SECONDS:
            return hit[1]
        try:
            value = read()
        except Exception as exc:  # database trouble: defaults, no quota
            throttled(logger, logging.WARNING, "limits-unreadable",
                      "Client limits could not be read, using defaults: %s", exc)
            return fallback
        with self._lock:
            cache[client_id] = (now, value)
        return value

    def reset(self) -> None:
        with self._lock:
            self._limits.clear()
            self._used.clear()


limit_cache = LimitCache()


def reset() -> None:
    """Forget buckets and cached figures (tests)."""
    rate_limiter.reset()
    limit_cache.reset()


# ---- FastAPI dependencies -------------------------------------------------------------------


def _check_rate(client_id: str, name: str, bucket: str, what: str) -> None:
    per_minute = limit_cache.limits(client_id).effective_rate(name)
    if per_minute is None:
        return
    wait = rate_limiter.take(client_id, bucket, per_minute)
    if wait:
        metrics.rate_limited.labels(bucket).inc()
        raise APIError(
            429, "rate_limited",
            f"Too many {what}: at most {per_minute} per minute for this client.",
            details={"limit": per_minute, "window": "minute", "bucket": bucket},
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )


def enforce_rate_limit(client: Client = Depends(require_client)) -> None:
    """On every /v1 data endpoint."""
    _check_rate(client.id, "requests_per_minute", "requests", "requests")


def enforce_context_limits(client: Client = Depends(require_client)) -> None:
    """On /v1/memories/context: its own rate, and the condensing quota."""
    _check_rate(client.id, "context_requests_per_minute", "context", "context requests")
    _check_quota(client.id, "condense_tokens_per_month", lambda u: u.condense_tokens,
                 "LLM tokens for condensing this month")


def enforce_memory_quotas(client: Client = Depends(require_client)) -> None:
    """On POST /v1/memories: stored memories and embedding tokens."""
    _check_quota(client.id, "max_memories", lambda u: u.memories, "stored memories")
    _check_quota(client.id, "embed_tokens_per_month", lambda u: u.embed_tokens,
                 "embedding tokens this month")
    limit_cache.count(client.id, memories=1)


def _check_quota(client_id: str, name: str, amount, what: str) -> None:
    limit = getattr(limit_cache.limits(client_id), name)
    if limit is None:
        return
    used = limit_cache.used(client_id)
    if used is None or amount(used) < limit:
        return
    metrics.quota_exceeded.labels(name).inc()
    headers = {}
    if name.endswith("_per_month"):
        headers["Retry-After"] = str(seconds_until_next_month())
    raise APIError(
        429, "quota_exceeded", f"Quota reached: {what} ({amount(used):,} of {limit:,}).",
        details={"quota": name, "limit": limit, "used": amount(used)}, headers=headers or None,
    )


def seconds_until_next_month(now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    first = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    following = first.replace(year=first.year + 1, month=1) if first.month == 12 \
        else first.replace(month=first.month + 1)
    return max(1, math.ceil((following - now).total_seconds()))
