"""Per-client Bedrock usage: recording it, and reports (`memcisive usage`).

client_usage holds one row per client, UTC day, operation and model (migration
0004). It has row-level security like memories, so the report reads each
client's rows while acting as that client.
"""

from dataclasses import dataclass
from datetime import date

from psycopg import Connection
from psycopg_pool import ConnectionPool

from memcisive import metrics
from memcisive.db import get_pool


@dataclass(frozen=True)
class Usage:
    """Bedrock calls to add to a client's usage."""

    model: str
    requests: int
    input_tokens: int
    output_tokens: int = 0


def record_usage(conn: Connection, client_id: str, operation: str, usage: Usage) -> None:
    """Add to the client's totals for today (UTC). `conn` must be acting as the client."""
    conn.execute(
        """
        INSERT INTO client_usage
            (client_id, day, operation, model, requests, input_tokens, output_tokens)
        VALUES (%s, (now() AT TIME ZONE 'utc')::date, %s, %s, %s, %s, %s)
        ON CONFLICT (client_id, day, operation, model) DO UPDATE SET
            requests = client_usage.requests + EXCLUDED.requests,
            input_tokens = client_usage.input_tokens + EXCLUDED.input_tokens,
            output_tokens = client_usage.output_tokens + EXCLUDED.output_tokens
        """,
        (client_id, operation, usage.model, usage.requests, usage.input_tokens,
         usage.output_tokens),
    )
    metrics.record_usage(operation, usage.model, usage.requests, usage.input_tokens,
                         usage.output_tokens)


@dataclass(frozen=True)
class UsageRow:
    client_id: str
    day: date | None  # None when totalled over the whole period
    operation: str
    model: str
    requests: int
    input_tokens: int
    output_tokens: int


def usage_report(
    since: date,
    until: date,
    client_id: str | None = None,
    daily: bool = False,
    pool: ConnectionPool | None = None,
) -> list[UsageRow]:
    """Usage from `since` to `until` (inclusive, UTC days), per client, operation and model;
    also per day with daily=True. Deleted clients' usage is gone with them."""
    if since > until:
        raise ValueError(f"--since ({since}) is after --until ({until}).")
    pool = pool or get_pool()
    with pool.connection() as conn:
        client_ids = [row[0] for row in conn.execute("SELECT id FROM clients ORDER BY id")]
    if client_id is not None:
        if client_id not in client_ids:
            raise ValueError(f"No client {client_id!r}.")
        client_ids = [client_id]

    day = "day" if daily else "NULL::date"
    rows: list[UsageRow] = []
    for cid in client_ids:
        with pool.connection() as conn:
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (cid,))
            result = conn.execute(
                f"""
                SELECT client_id, {day}, operation, model,
                       sum(requests)::bigint, sum(input_tokens)::bigint, sum(output_tokens)::bigint
                FROM client_usage
                WHERE client_id = %s AND day BETWEEN %s AND %s
                GROUP BY 1, 2, 3, 4
                ORDER BY 2, 3, 4
                """,
                (cid, since, until),
            )
            rows += [UsageRow(*row) for row in result]
    return rows


# ---- retention ------------------------------------------------------------------

DEFAULT_KEEP_DAYS = 400  # 13 months: a year back, plus the month in progress
MIN_KEEP_DAYS = 62  # always the current and the previous month (quotas, billing)


@dataclass(frozen=True)
class Pruned:
    cutoff: date  # rows of days before this were (or would be) deleted
    rows: int


def prune_usage(keep_days: int = DEFAULT_KEEP_DAYS, dry_run: bool = False,
                pool: ConnectionPool | None = None) -> Pruned:
    """Delete usage rows of days more than `keep_days` before today (UTC), per client
    (row-level security). With dry_run, only count them."""
    if keep_days < MIN_KEEP_DAYS:
        raise ValueError(f"--keep-days must be at least {MIN_KEEP_DAYS}, so the current and "
                         f"previous month are kept; got {keep_days}.")
    pool = pool or get_pool()
    with pool.connection() as conn:
        cutoff = conn.execute("SELECT (now() AT TIME ZONE 'utc')::date - %s",
                              (keep_days,)).fetchone()[0]
        client_ids = [row[0] for row in conn.execute("SELECT id FROM clients ORDER BY id")]
    rows = 0
    for cid in client_ids:
        with pool.connection() as conn:  # one transaction per client
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (cid,))
            if dry_run:
                query = "SELECT count(*) FROM client_usage WHERE client_id = %s AND day < %s"
            else:
                query = ("WITH gone AS (DELETE FROM client_usage WHERE client_id = %s "
                         "AND day < %s RETURNING 1) SELECT count(*) FROM gone")
            rows += conn.execute(query, (cid, cutoff)).fetchone()[0]
    return Pruned(cutoff, rows)
