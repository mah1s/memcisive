"""Per-client Bedrock usage reports (`memai usage`).

client_usage holds one row per client, UTC day, operation and model (migration
0004). It has row-level security like memories, so the report reads each
client's rows while acting as that client.
"""

from dataclasses import dataclass
from datetime import date

from psycopg_pool import ConnectionPool

from mem_ai.db import get_pool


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
            conn.execute("SELECT set_config('memai.client_id', %s, true)", (cid,))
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
