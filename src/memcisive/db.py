"""PostgreSQL access: one connection pool per process, plus schema-version checks.

Usage:

    with get_pool().connection() as conn:   # commits on success, rolls back on error
        conn.execute("SELECT ...")

Schema changes are managed with Alembic (src/memcisive/migrations) and applied
with `memcisive db upgrade`.

Two roles (docs/guide.md: Database roles):
- the owner of memcisive's tables runs migrations (MEMCISIVE_MIGRATION_DATABASE_URL);
- the runtime role (MEMCISIVE_DATABASE_URL) serves requests and runs workers and admin
  commands. It may read and write rows, nothing else: it can't alter tables or turn
  off row-level security, which keeps clients' memories apart. `upgrade()` grants it
  that access after migrating.
Neither may be a superuser or have BYPASSRLS: row-level security doesn't apply to them.
With only MEMCISIVE_DATABASE_URL set, one role does both (development).

Compatible with PgBouncer in transaction mode: client ids and search settings are
set per transaction (set_config(..., true), SET LOCAL). Prepared statements need
PgBouncer 1.21+ with max_prepared_statements > 0, or MEMCISIVE_DB_PREPARED_STATEMENTS=false.
Workers LISTEN for new memories, so they should connect to Postgres directly.
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import psycopg
from psycopg import errors, sql
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool

from memcisive.config import (
    db_prepared_statements,
    get_database_url,
    get_db_pool_size,
    get_env,
    get_migration_database_url,
)

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
CONNECT_TIMEOUT_SECONDS = 5
POOL_TIMEOUT_SECONDS = 10  # max wait for a free connection

_pools: dict[tuple[str, int], ConnectionPool] = {}
_pools_lock = threading.Lock()


def get_pool() -> ConnectionPool:
    """Return the connection pool for the configured database, opening it on first use."""
    key = (get_database_url(), get_db_pool_size(), db_prepared_statements())
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            url, size, prepare = key
            kwargs = {"connect_timeout": CONNECT_TIMEOUT_SECONDS, "application_name": "memcisive"}
            if not prepare:  # None: psycopg never prepares statements
                kwargs["prepare_threshold"] = None
            pool = ConnectionPool(
                url,
                min_size=1,
                max_size=size,
                timeout=POOL_TIMEOUT_SECONDS,
                kwargs=kwargs,
                # Discard connections broken by a database restart before handing them out.
                check=ConnectionPool.check_connection,
                open=False,
                name="memcisive",
            )
            pool.open(wait=False)
            _pools[key] = pool
        return pool


def close_pools() -> None:
    """Close every open pool (on app shutdown and at the end of CLI commands)."""
    with _pools_lock:
        for pool in _pools.values():
            pool.close()
        _pools.clear()


def pool_stats() -> list[dict[str, int]]:
    """Connection counts of the open pools (psycopg_pool's get_stats); opens none."""
    with _pools_lock:
        return [pool.get_stats() for pool in _pools.values()]


def ping() -> None:
    """Raise if the database can't be reached."""
    with get_pool().connection() as conn:
        conn.execute("SELECT 1")


# ---- database role -----------------------------------------------------------------


@dataclass(frozen=True)
class RoleInfo:
    name: str
    superuser: bool
    bypass_rls: bool
    owns_tables: bool = False  # the owner of memcisive's tables, or a member of it

    @property
    def skips_row_level_security(self) -> bool:
        return self.superuser or self.bypass_rls


def current_role() -> RoleInfo:
    """The role memcisive is connected as, and whether row-level security applies to it."""
    with get_pool().connection() as conn:
        name, superuser, bypass_rls, owns_tables = conn.execute(
            """
            SELECT rolname, rolsuper, rolbypassrls,
                   coalesce((SELECT pg_has_role(current_user, relowner, 'MEMBER')
                             FROM pg_class WHERE oid = to_regclass('memories')), false)
            FROM pg_roles WHERE rolname = current_user
            """
        ).fetchone()
    return RoleInfo(name, superuser, bypass_rls, owns_tables)


def role_problem(role: RoleInfo) -> str | None:
    """Why this role is unsafe for memcisive, or None if it is fine."""
    if role.skips_row_level_security:
        what = "a superuser" if role.superuser else "allowed to bypass row-level security"
        return (
            f"Connected to the database as {role.name!r}, which is {what}. Row-level security "
            "does not apply to it, so the database would not keep clients' memories apart. "
            "Connect as a normal role (see docs/guide.md: Database roles)."
        )
    if role.owns_tables:
        return (
            f"Connected to the database as {role.name!r}, which owns memcisive's tables and could "
            "turn off the row-level security that keeps clients' memories apart. Connect as "
            "a runtime role in MEMCISIVE_DATABASE_URL, and as the owner only for migrations, in "
            "MEMCISIVE_MIGRATION_DATABASE_URL (see docs/guide.md: Database roles)."
        )
    return None


def check_role() -> None:
    """Refuse a role that skips row-level security, except in development (warning only).

    Fails closed: any MEMCISIVE_ENV other than "development" (production, staging, ...) refuses.
    In development, one role may own the tables and run memcisive (warning only).
    """
    problem = role_problem(current_role())
    if problem is None:
        return
    if get_env() != "development":
        raise RuntimeError(problem)
    logger.warning("%s Allowed only because MEMCISIVE_ENV=development.", problem)


# ---- migrations -----------------------------------------------------------------


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    # Passed as an attribute, not an ini option, so "%" in passwords needs no escaping.
    config.attributes["database_url"] = get_migration_database_url()
    return config


def head_revision() -> str:
    head = ScriptDirectory.from_config(_alembic_config()).get_current_head()
    if head is None:
        raise RuntimeError("No migrations found.")
    return head


def current_revision() -> str | None:
    """The schema revision the database is at, or None if never migrated."""
    with get_pool().connection() as conn:
        try:
            row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
        except errors.UndefinedTable:
            return None
    return row[0] if row else None


def upgrade() -> str | None:
    """Apply all pending migrations as the owner, then give the runtime role access to
    every table. Returns the runtime role's name if it differs from the owner."""
    command.upgrade(_alembic_config(), "head")
    return grant_runtime_access()


def runtime_role_name() -> str:
    """The user in MEMCISIVE_DATABASE_URL (asked of the server if the URL names none)."""
    user = conninfo_to_dict(get_database_url()).get("user")
    if user:
        return user
    with psycopg.connect(get_database_url(), connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
        return conn.execute("SELECT current_user").fetchone()[0]


def grant_runtime_access() -> str | None:
    """As the owner: let the runtime role read and write rows of every table (and read
    the schema version), nothing more. Repeated on every upgrade, so new tables are
    covered. Nothing to do when one role does both."""
    role = runtime_role_name()
    with psycopg.connect(get_migration_database_url(),
                         connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
        owner = conn.execute("SELECT current_user").fetchone()[0]
        if role == owner:
            return None
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
        if not exists:
            raise RuntimeError(
                f"The runtime role {role!r} in MEMCISIVE_DATABASE_URL doesn't exist. Create it "
                "first, as an administrator (see docs/guide.md: Database roles)."
            )
        ident = sql.Identifier(role)
        for statement in (
            "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}",
            "REVOKE INSERT, UPDATE, DELETE ON alembic_version FROM {}",
            "GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}",
        ):
            conn.execute(sql.SQL(statement).format(ident))
    return role


def check_schema() -> None:
    """Raise unless the database is reachable and fully migrated."""
    current, head = current_revision(), head_revision()
    if current != head:
        raise RuntimeError(
            f"Database schema is at {current or 'nothing (never migrated)'}, "
            f"expected {head}. Run: memcisive db upgrade"
        )
