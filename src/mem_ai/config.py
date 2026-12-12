"""Runtime configuration, loaded from the environment and an optional .env file.

Values already set in the real environment take precedence over .env,
so systemd/Docker settings win over a local file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def get_env() -> str:
    """Return the deployment environment name (e.g. "development", "production")."""
    return os.getenv("MEMAI_ENV", "development").strip().lower()


def docs_enabled() -> bool:
    """API docs (/docs, /redoc, /openapi.json) are served only in development."""
    return get_env() == "development"


# ---- database ----------------------------------------------------------------

DEFAULT_DB_POOL_SIZE = 10


def get_database_url() -> str:
    """PostgreSQL connection URL, e.g. postgresql://user:pass@host:5432/memai.

    Read from MEMAI_DATABASE_URL or the file named by MEMAI_DATABASE_URL_FILE,
    since it usually contains a password.
    """
    url = (_read_secret("MEMAI_DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "MEMAI_DATABASE_URL is not set, e.g. postgresql://memai:memai@127.0.0.1:5432/memai"
        )
    if not url.startswith(("postgresql://", "postgres://")):
        raise RuntimeError("MEMAI_DATABASE_URL must start with postgresql://")
    return url


def get_db_pool_size() -> int:
    """Maximum database connections per memai process."""
    raw = os.getenv("MEMAI_DB_POOL_SIZE", "").strip()
    if not raw:
        return DEFAULT_DB_POOL_SIZE
    try:
        size = int(raw)
    except ValueError:
        raise RuntimeError(f"MEMAI_DB_POOL_SIZE must be a whole number; got {raw!r}.") from None
    if not 1 <= size <= 100:
        raise RuntimeError(f"MEMAI_DB_POOL_SIZE must be between 1 and 100; got {size}.")
    return size


# ---- access tokens -----------------------------------------------------------

DEFAULT_TOKEN_TTL = 900  # 15 minutes
MIN_TOKEN_TTL = 60
MAX_TOKEN_TTL = 86_400  # 24 hours


def get_token_issuer() -> str:
    """The "iss" claim of tokens memai issues, and the only issuer it accepts."""
    return os.getenv("MEMAI_TOKEN_ISSUER", "").strip() or "memai"


def get_token_audience() -> str:
    """The "aud" claim of tokens memai issues, and the only audience it accepts."""
    return os.getenv("MEMAI_TOKEN_AUDIENCE", "").strip() or "memai-api"


def get_token_ttl() -> int:
    """Lifetime of issued access tokens, in seconds."""
    raw = os.getenv("MEMAI_TOKEN_TTL", "").strip()
    if not raw:
        return DEFAULT_TOKEN_TTL
    try:
        ttl = int(raw)
    except ValueError:
        raise RuntimeError(f"MEMAI_TOKEN_TTL must be a whole number of seconds; got {raw!r}.") from None
    if not MIN_TOKEN_TTL <= ttl <= MAX_TOKEN_TTL:
        raise RuntimeError(
            f"MEMAI_TOKEN_TTL must be between {MIN_TOKEN_TTL} and {MAX_TOKEN_TTL} seconds; got {ttl}."
        )
    return ttl


def token_strict_mode() -> bool:
    """Strict mode: also check on every request that the client and key are still valid.

    Default (stateless): tokens are checked cryptographically only, so a revoked
    key or disabled client keeps working until its current tokens expire.
    """
    raw = os.getenv("MEMAI_TOKEN_STRICT", "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise RuntimeError(f"MEMAI_TOKEN_STRICT must be true or false; got {raw!r}.")


def _read_secret(name: str) -> str | None:
    """Read a secret from NAME, or from the file named by NAME_FILE.

    The _FILE form works with Docker/Kubernetes secrets and secrets-manager
    agents (Vault, AWS/GCP CSI drivers) that mount secrets as files.
    PEM values in NAME may use literal "\\n" for newlines (single-line env vars).
    """
    value = os.getenv(name, "").strip()
    file_name = os.getenv(f"{name}_FILE", "").strip()
    if value and file_name:
        raise RuntimeError(f"Set {name} or {name}_FILE, not both.")
    if file_name:
        try:
            return Path(file_name).expanduser().read_text()
        except OSError as exc:
            raise RuntimeError(f"Could not read {name}_FILE ({file_name}): {exc}") from None
    if value and "\n" not in value:
        value = value.replace("\\n", "\n")
    return value or None


def get_signing_key_pem() -> str | None:
    """PEM private key used to sign new access tokens."""
    return _read_secret("MEMAI_SIGNING_KEY")


def get_previous_signing_keys_pem() -> str | None:
    """PEM key(s), private or public, still accepted for tokens signed before a rotation."""
    return _read_secret("MEMAI_PREVIOUS_SIGNING_KEYS")
