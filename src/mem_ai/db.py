"""PostgreSQL access: one connection pool per process, plus schema-version checks.

Usage:

    with get_pool().connection() as conn:   # commits on success, rolls back on error
        conn.execute("SELECT ...")

Schema changes are managed with Alembic (src/mem_ai/migrations) and applied
with `memai db upgrade`.

memai must connect as a normal role (not a superuser, no BYPASSRLS): row-level
security, which keeps clients' memories apart, does not apply to those roles.
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from psycopg import errors
from psycopg_pool import ConnectionPool

from mem_ai.config import get_database_url, get_db_pool_size, get_env

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
CONNECT_TIMEOUT_SECONDS = 5
POOL_TIMEOUT_SECONDS = 10  # max wait for a free connection

_pools: dict[tuple[str, int], ConnectionPool] = {}
_pools_lock = threading.Lock()


def get_pool() -> ConnectionPool:
    """Return the connection pool for the configured database, opening it on first use."""
    key = (get_database_url(), get_db_pool_size())
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            url, size = key
            pool = ConnectionPool(
                url,
                min_size=1,
                max_size=size,
                timeout=POOL_TIMEOUT_SECONDS,
                kwargs={"connect_timeout": CONNECT_TIMEOUT_SECONDS, "application_name": "memai"},
                # Discard connections broken by a database restart before handing them out.
                check=ConnectionPool.check_connection,
                open=False,
                name="memai",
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

    @property
    def skips_row_level_security(self) -> bool:
        return self.superuser or self.bypass_rls


def current_role() -> RoleInfo:
    """The role memai is connected as, and whether row-level security applies to it."""
    with get_pool().connection() as conn:
        name, superuser, bypass_rls = conn.execute(
            "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    return RoleInfo(name, superuser, bypass_rls)


def role_problem(role: RoleInfo) -> str | None:
    """Why this role is unsafe for memai, or None if it is fine."""
    if not role.skips_row_level_security:
        return None
    what = "a superuser" if role.superuser else "allowed to bypass row-level security"
    return (
        f"Connected to the database as {role.name!r}, which is {what}. Row-level security "
        "does not apply to it, so the database would not keep clients' memories apart. "
        "Connect as a normal role (see README: Database roles)."
    )


def check_role() -> None:
    """Refuse a role that skips row-level security, except in development (warning only).

    Fails closed: any MEMAI_ENV other than "development" (production, staging, ...) refuses.
    """
    problem = role_problem(current_role())
    if problem is None:
        return
    if get_env() != "development":
        raise RuntimeError(problem)
    logger.warning("%s Allowed only because MEMAI_ENV=development.", problem)


# ---- migrations -----------------------------------------------------------------


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    # Passed as an attribute, not an ini option, so "%" in passwords needs no escaping.
    config.attributes["database_url"] = get_database_url()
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


def upgrade() -> None:
    """Apply all pending migrations."""
    command.upgrade(_alembic_config(), "head")


def check_schema() -> None:
    """Raise unless the database is reachable and fully migrated."""
    current, head = current_revision(), head_revision()
    if current != head:
        raise RuntimeError(
            f"Database schema is at {current or 'nothing (never migrated)'}, "
            f"expected {head}. Run: memai db upgrade"
        )
