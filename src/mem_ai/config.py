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


def get_auth_db() -> Path:
    """Path of the SQLite database holding API clients and their key hashes."""
    return Path(os.getenv("MEMAI_AUTH_DB", "auth.db")).expanduser()
