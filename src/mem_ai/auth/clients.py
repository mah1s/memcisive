"""Per-client API keys, stored as SHA-256 hashes in a SQLite database.

API keys are only used to obtain short-lived access tokens (POST /auth/token);
API endpoints accept tokens, not keys.

Only hashes are stored, so a leaked database does not leak usable keys.
SHA-256 (not bcrypt) is the right choice here: keys are 256-bit random
tokens, not guessable passwords, and the hash is computed on every request.

Each call opens its own short-lived connection, so the store is safe to use
from FastAPI's worker threads and from the CLI at the same time. Writes use
`BEGIN IMMEDIATE` transactions, so concurrent CLI commands cannot lose updates.
"""

import hashlib
import logging
import os
import re
import secrets
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mem_ai.config import get_auth_db

logger = logging.getLogger(__name__)

KEY_PREFIX = "memai_"
# Tokens carry this many hex characters of the issuing key's hash ("kh" claim),
# so strict mode can tell whether that key was revoked. Not enough to identify
# or reconstruct the key.
KEY_REF_LENGTH = 16
DEFAULT_SCOPES = ("memory:read", "memory:write")
# Write last_used_at at most this often per key, to avoid a DB write on every request.
LAST_USED_RESOLUTION = timedelta(seconds=60)

_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SCOPE_RE = re.compile(r"^[A-Za-z0-9:_.-]+$")

SCHEMA_VERSION = 3
_SCHEMA_V1 = """
CREATE TABLE clients (
    id          TEXT PRIMARY KEY,
    scopes      TEXT NOT NULL,                 -- space-separated
    active      INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at  TEXT NOT NULL
);

CREATE TABLE api_keys (
    key_hash     TEXT PRIMARY KEY,             -- SHA-256 hex of the key
    client_id    TEXT NOT NULL REFERENCES clients(id) ON DELETE CASCADE,
    created_at   TEXT NOT NULL,
    last_used_at TEXT,
    revoked_at   TEXT                          -- NULL while the key is valid
);

CREATE INDEX api_keys_client_id ON api_keys(client_id);
"""

# Version 2 was used by a since-removed Auth0 integration, which added a
# denied_jwt_clients table. Version 3 drops that table; on databases that never
# had it, it is a no-op. Either way the clients and keys are untouched.
_SCHEMA_V3 = """
DROP TABLE IF EXISTS denied_jwt_clients;
"""


def _run_script(conn: sqlite3.Connection, script: str) -> None:
    for statement in script.split(";"):
        if statement.strip():
            conn.execute(statement)


def generate_key() -> str:
    """Return a new random API key. The prefix makes leaked keys easy to spot."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


def _ts(dt: datetime) -> str:
    # Fixed format so timestamps compare correctly as strings in SQL.
    return dt.isoformat(timespec="seconds")


@dataclass
class Client:
    """A caller: loaded from the database, or rebuilt from a verified access token."""

    id: str
    scopes: list[str] = field(default_factory=list)
    active: bool = True
    created_at: str | None = None  # not carried in tokens


def _row_to_client(row: sqlite3.Row) -> Client:
    return Client(
        id=row["id"],
        scopes=row["scopes"].split(),
        active=bool(row["active"]),
        created_at=row["created_at"],
    )


def _validate_scopes(scopes: list[str]) -> list[str]:
    for scope in scopes:
        if not _SCOPE_RE.match(scope):
            raise ValueError(f"Invalid scope {scope!r}")
    return scopes


class ClientStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._schema_ready = False

    # ---- connections ----------------------------------------------------

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        if not self._schema_ready:
            self._init_db()
        # isolation_level=None: autocommit, transactions only where we BEGIN them.
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # take the write lock up front
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _init_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            # Create the file owner-only before SQLite touches it.
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode = WAL")  # readers don't block the writer
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                conn.execute("ROLLBACK")
                raise RuntimeError(
                    f"{self.path} has schema version {version}; this memai "
                    f"supports up to {SCHEMA_VERSION}. Upgrade memai."
                )
            if version < 1:
                _run_script(conn, _SCHEMA_V1)
            if version < 3:
                _run_script(conn, _SCHEMA_V3)
            # Future migrations: `if version < 4: ...`
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        finally:
            conn.close()
        self._schema_ready = True

    # ---- reading --------------------------------------------------------

    def authenticate(self, key: str) -> Client | None:
        """Return the active client owning this (unrevoked) key, or None."""
        key_hash = hash_key(key)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.* FROM api_keys k JOIN clients c ON c.id = k.client_id
                WHERE k.key_hash = ? AND k.revoked_at IS NULL AND c.active = 1
                """,
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            self._touch(conn, key_hash)
            return _row_to_client(row)

    def _touch(self, conn: sqlite3.Connection, key_hash: str) -> None:
        now = _now()
        try:
            conn.execute(
                """
                UPDATE api_keys SET last_used_at = ?
                WHERE key_hash = ? AND (last_used_at IS NULL OR last_used_at < ?)
                """,
                (_ts(now), key_hash, _ts(now - LAST_USED_RESOLUTION)),
            )
        except sqlite3.OperationalError as exc:
            # Usage tracking must never fail a request (e.g. DB briefly locked).
            logger.warning("Could not update last_used_at: %s", exc)

    def key_still_valid(self, client_id: str, key_ref: str) -> bool:
        """Strict token mode: is the key a token was issued from still usable?

        `key_ref` is the first KEY_REF_LENGTH hex characters of the key's hash,
        as carried in the token's "kh" claim.
        """
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM api_keys k JOIN clients c ON c.id = k.client_id
                WHERE k.client_id = ? AND substr(k.key_hash, 1, ?) = ?
                  AND k.revoked_at IS NULL AND c.active = 1
                """,
                (client_id, KEY_REF_LENGTH, key_ref),
            ).fetchone()
        return row is not None

    def all(self) -> list[Client]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM clients ORDER BY created_at, id").fetchall()
        return [_row_to_client(r) for r in rows]

    def get(self, client_id: str) -> Client:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM clients WHERE id = ?", (client_id,)).fetchone()
        if row is None:
            raise ValueError(f"No client with id {client_id!r}")
        return _row_to_client(row)

    def key_summary(self, client_id: str) -> tuple[int, str | None]:
        """Return (number of valid keys, most recent last_used_at) for a client."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT count(*) AS n, max(last_used_at) AS last_used FROM api_keys
                WHERE client_id = ? AND revoked_at IS NULL
                """,
                (client_id,),
            ).fetchone()
        return row["n"], row["last_used"]

    # ---- writing (used by the CLI) --------------------------------------

    def create(self, client_id: str, scopes: list[str] | None = None) -> str:
        """Add a client and return its key. The key is not stored and cannot be recovered."""
        if not _CLIENT_ID_RE.match(client_id):
            raise ValueError(
                "Client id must be 1-64 characters: letters, digits, '.', '_' or '-'."
            )
        scopes = _validate_scopes(list(scopes or DEFAULT_SCOPES))
        key = generate_key()
        now = _ts(_now())
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT INTO clients (id, scopes, active, created_at) VALUES (?, ?, 1, ?)",
                    (client_id, " ".join(scopes), now),
                )
                conn.execute(
                    "INSERT INTO api_keys (key_hash, client_id, created_at) VALUES (?, ?, ?)",
                    (hash_key(key), client_id, now),
                )
        except sqlite3.IntegrityError:
            raise ValueError(f"Client {client_id!r} already exists") from None
        return key

    def rotate_key(self, client_id: str) -> str:
        """Add a new key to a client. Old keys keep working until revoke_old_keys."""
        key = generate_key()
        with self._transaction() as conn:
            self._require_client(conn, client_id)
            conn.execute(
                "INSERT INTO api_keys (key_hash, client_id, created_at) VALUES (?, ?, ?)",
                (hash_key(key), client_id, _ts(_now())),
            )
        return key

    def revoke_old_keys(self, client_id: str) -> int:
        """Revoke all but the newest valid key. Returns how many were revoked.

        Revoked keys stay in the table (with revoked_at set) as an audit trail.
        """
        with self._transaction() as conn:
            self._require_client(conn, client_id)
            cur = conn.execute(
                """
                UPDATE api_keys SET revoked_at = ?
                WHERE client_id = ? AND revoked_at IS NULL
                  AND rowid <> (SELECT max(rowid) FROM api_keys
                                WHERE client_id = ? AND revoked_at IS NULL)
                """,
                (_ts(_now()), client_id, client_id),
            )
            return cur.rowcount

    def set_active(self, client_id: str, active: bool) -> None:
        with self._transaction() as conn:
            self._require_client(conn, client_id)
            conn.execute(
                "UPDATE clients SET active = ? WHERE id = ?", (int(active), client_id)
            )

    @staticmethod
    def _require_client(conn: sqlite3.Connection, client_id: str) -> None:
        if not conn.execute("SELECT 1 FROM clients WHERE id = ?", (client_id,)).fetchone():
            raise ValueError(f"No client with id {client_id!r}")


_stores: dict[Path, ClientStore] = {}


def get_client_store() -> ClientStore:
    """Return the store for the configured database (one instance per path)."""
    path = get_auth_db().resolve()
    if path not in _stores:
        _stores[path] = ClientStore(path)
    return _stores[path]
