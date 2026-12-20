"""Per-client API keys, stored as SHA-256 hashes in PostgreSQL.

API keys are only used to obtain short-lived access tokens (POST /v1/auth/token);
API endpoints accept tokens, not keys.

Only hashes are stored, so a leaked database does not leak usable keys.
SHA-256 (not bcrypt) is the right choice here: keys are 256-bit random
tokens, not guessable passwords, and the hash is computed on every request.

Every memcisive server shares the same database, so a key created, rotated or
revoked through the CLI on one machine applies to all of them immediately.
Tables are created by migrations (`memcisive db upgrade`).
"""

import hashlib
import logging
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime

from psycopg import Connection, errors
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from memcisive.db import get_pool

logger = logging.getLogger(__name__)

KEY_PREFIX = "memcisive_"
# Tokens carry this many hex characters of the issuing key's hash ("kh" claim),
# so strict mode can tell whether that key was revoked. Not enough to identify
# or reconstruct the key.
KEY_REF_LENGTH = 16
DEFAULT_SCOPES = ("memory:read", "memory:write")
# Write last_used_at at most this often per key, to avoid a DB write on every request.
LAST_USED_RESOLUTION_SECONDS = 60

_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SCOPE_RE = re.compile(r"^[A-Za-z0-9:_.-]+$")


def generate_key() -> str:
    """Return a new random API key. The prefix makes leaked keys easy to spot."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _iso(value: datetime | None) -> str | None:
    return value.isoformat(timespec="seconds") if value else None


@dataclass
class Client:
    """A caller: loaded from the database, or rebuilt from a verified access token."""

    id: str
    scopes: list[str] = field(default_factory=list)
    active: bool = True
    created_at: str | None = None  # not carried in tokens


def _row_to_client(row: dict) -> Client:
    return Client(
        id=row["id"],
        scopes=list(row["scopes"]),
        active=row["active"],
        created_at=_iso(row["created_at"]),
    )


def _validate_scopes(scopes: list[str]) -> list[str]:
    for scope in scopes:
        if not _SCOPE_RE.match(scope):
            raise ValueError(f"Invalid scope {scope!r}")
    return scopes


class ClientStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def _connection(self):
        # Commits when the block succeeds, rolls back if it raises.
        return self._pool.connection()

    # ---- reading --------------------------------------------------------

    def authenticate(self, key: str) -> Client | None:
        """Return the active client owning this (unrevoked) key, or None."""
        key_hash = hash_key(key)
        with self._connection() as conn:
            row = conn.cursor(row_factory=dict_row).execute(
                """
                SELECT c.* FROM api_keys k JOIN clients c ON c.id = k.client_id
                WHERE k.key_hash = %s AND k.revoked_at IS NULL AND c.active
                """,
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            self._touch(conn, key_hash)
            return _row_to_client(row)

    @staticmethod
    def _touch(conn: Connection, key_hash: str) -> None:
        """Record key usage, at most once per LAST_USED_RESOLUTION_SECONDS."""
        try:
            with conn.transaction():  # savepoint: a failure here must not fail the request
                conn.execute(
                    """
                    UPDATE api_keys SET last_used_at = now()
                    WHERE id IN (
                        SELECT id FROM api_keys
                        WHERE key_hash = %s
                          AND (last_used_at IS NULL
                               OR last_used_at < now() - make_interval(secs => %s))
                        FOR UPDATE SKIP LOCKED   -- never wait on a concurrent request
                    )
                    """,
                    (key_hash, LAST_USED_RESOLUTION_SECONDS),
                )
        except errors.Error as exc:
            logger.warning("Could not update last_used_at: %s", exc)

    def key_still_valid(self, client_id: str, key_ref: str) -> bool:
        """Strict token mode: is the key a token was issued from still usable?

        `key_ref` is the first KEY_REF_LENGTH hex characters of the key's hash,
        as carried in the token's "kh" claim.
        """
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM api_keys k JOIN clients c ON c.id = k.client_id
                WHERE k.client_id = %s AND left(k.key_hash, %s) = %s
                  AND k.revoked_at IS NULL AND c.active
                """,
                (client_id, KEY_REF_LENGTH, key_ref),
            ).fetchone()
        return row is not None

    def all(self) -> list[Client]:
        with self._connection() as conn:
            rows = conn.cursor(row_factory=dict_row).execute(
                "SELECT * FROM clients ORDER BY created_at, id"
            ).fetchall()
        return [_row_to_client(r) for r in rows]

    def get(self, client_id: str) -> Client:
        with self._connection() as conn:
            row = conn.cursor(row_factory=dict_row).execute(
                "SELECT * FROM clients WHERE id = %s", (client_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"No client with id {client_id!r}")
        return _row_to_client(row)

    def key_summary(self, client_id: str) -> tuple[int, str | None]:
        """Return (number of valid keys, most recent last_used_at) for a client."""
        with self._connection() as conn:
            count, last_used = conn.execute(
                """
                SELECT count(*), max(last_used_at) FROM api_keys
                WHERE client_id = %s AND revoked_at IS NULL
                """,
                (client_id,),
            ).fetchone()
        return count, _iso(last_used)

    # ---- writing (used by the CLI) --------------------------------------

    def create(self, client_id: str, scopes: list[str] | None = None) -> str:
        """Add a client and return its key. The key is not stored and cannot be recovered."""
        if not _CLIENT_ID_RE.match(client_id):
            raise ValueError(
                "Client id must be 1-64 characters: letters, digits, '.', '_' or '-'."
            )
        scopes = _validate_scopes(list(scopes or DEFAULT_SCOPES))
        key = generate_key()
        try:
            with self._connection() as conn:
                conn.execute(
                    "INSERT INTO clients (id, scopes) VALUES (%s, %s)", (client_id, scopes)
                )
                # Checked after the insert: if a delete of this id was in progress, the
                # insert waited for it to commit, so its tombstone is visible now.
                if conn.execute(
                    "SELECT 1 FROM deleted_clients WHERE id = %s", (client_id,)
                ).fetchone():
                    raise ValueError(
                        f"Client id {client_id!r} belonged to a deleted client and can't be "
                        "reused (its old access tokens may still be valid). Choose another id."
                    )
                conn.execute(
                    "INSERT INTO api_keys (key_hash, client_id) VALUES (%s, %s)",
                    (hash_key(key), client_id),
                )
        except errors.UniqueViolation:
            raise ValueError(f"Client {client_id!r} already exists") from None
        return key

    def rotate_key(self, client_id: str) -> str:
        """Add a new key to a client. Old keys keep working until revoke_old_keys."""
        key = generate_key()
        with self._connection() as conn:
            self._lock_client(conn, client_id)
            conn.execute(
                "INSERT INTO api_keys (key_hash, client_id) VALUES (%s, %s)",
                (hash_key(key), client_id),
            )
        return key

    def revoke_old_keys(self, client_id: str) -> int:
        """Revoke all but the newest valid key, atomically. Returns how many were revoked.

        Revoked keys stay in the table (with revoked_at set) as an audit trail.
        """
        with self._connection() as conn:
            self._lock_client(conn, client_id)
            cur = conn.execute(
                """
                UPDATE api_keys SET revoked_at = now()
                WHERE client_id = %s AND revoked_at IS NULL
                  AND id <> (SELECT max(id) FROM api_keys
                             WHERE client_id = %s AND revoked_at IS NULL)
                """,
                (client_id, client_id),
            )
            return cur.rowcount

    def set_active(self, client_id: str, active: bool) -> None:
        with self._connection() as conn:
            self._lock_client(conn, client_id)
            conn.execute("UPDATE clients SET active = %s WHERE id = %s", (active, client_id))

    def delete(self, client_id: str) -> int:
        """Permanently delete a client with all its keys and memories.

        Returns how many memories were deleted. Already-issued tokens stay valid
        until they expire (unless strict mode is on), but find no memories and
        can't create any. The id is recorded in deleted_clients and can never be
        used again, so those tokens can't reach a future client's memories.
        """
        with self._connection() as conn:
            self._lock_client(conn, client_id)
            # Memories are visible only when acting for their client (row-level security).
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
            (memories,) = conn.execute("SELECT count(*) FROM memories").fetchone()
            conn.execute("INSERT INTO deleted_clients (id) VALUES (%s)", (client_id,))
            # Keys, memories and chunks go with it (ON DELETE CASCADE).
            conn.execute("DELETE FROM clients WHERE id = %s", (client_id,))
        return memories

    @staticmethod
    def _lock_client(conn: Connection, client_id: str) -> None:
        """Raise if the client doesn't exist; otherwise lock it for this transaction,
        so concurrent key changes for the same client run one after another."""
        row = conn.execute(
            "SELECT 1 FROM clients WHERE id = %s FOR UPDATE", (client_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"No client with id {client_id!r}")


def get_client_store() -> ClientStore:
    """Return a store backed by the configured database's connection pool."""
    return ClientStore(get_pool())
