"""Runtime configuration, loaded from the environment and an optional .env file.

Values already set in the real environment take precedence over .env,
so systemd/Docker settings win over a local file.
"""

import ipaddress
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def get_env() -> str:
    """Return the deployment environment name (e.g. "development", "production")."""
    return os.getenv("MEMCISIVE_ENV", "development").strip().lower()


def docs_enabled() -> bool:
    """API docs (/docs, /redoc, /openapi.json) are served only in development."""
    return get_env() == "development"


# ---- database ----------------------------------------------------------------

DEFAULT_DB_POOL_SIZE = 10


def get_database_url() -> str:
    """PostgreSQL connection URL memcisive runs with (the runtime role), e.g.
    postgresql://memcisive_app:pass@host:5432/memcisive.

    Read from MEMCISIVE_DATABASE_URL or the file named by MEMCISIVE_DATABASE_URL_FILE,
    since it usually contains a password.
    """
    url = (_read_secret("MEMCISIVE_DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "MEMCISIVE_DATABASE_URL is not set, e.g. "
            "postgresql://memcisive_app:memcisive_app@127.0.0.1:5432/memcisive"
        )
    return _check_url("MEMCISIVE_DATABASE_URL", url)


def get_migration_database_url() -> str:
    """URL `memcisive db upgrade` connects with: the role owning memcisive's tables.
    MEMCISIVE_MIGRATION_DATABASE_URL (or _FILE); unset: MEMCISIVE_DATABASE_URL (one role)."""
    url = (_read_secret("MEMCISIVE_MIGRATION_DATABASE_URL") or "").strip()
    return _check_url("MEMCISIVE_MIGRATION_DATABASE_URL", url) if url else get_database_url()


def _check_url(name: str, url: str) -> str:
    if not url.startswith(("postgresql://", "postgres://")):
        raise RuntimeError(f"{name} must start with postgresql://")
    return url


def db_prepared_statements() -> bool:
    """MEMCISIVE_DB_PREPARED_STATEMENTS: false for connection poolers that can't keep
    prepared statements (PgBouncer before 1.21, or with max_prepared_statements = 0)."""
    return _bool("MEMCISIVE_DB_PREPARED_STATEMENTS", True)


def get_db_pool_size() -> int:
    """Maximum database connections per memcisive process."""
    raw = os.getenv("MEMCISIVE_DB_POOL_SIZE", "").strip()
    if not raw:
        return DEFAULT_DB_POOL_SIZE
    try:
        size = int(raw)
    except ValueError:
        raise RuntimeError(f"MEMCISIVE_DB_POOL_SIZE must be a whole number; got {raw!r}.") from None
    if not 1 <= size <= 100:
        raise RuntimeError(f"MEMCISIVE_DB_POOL_SIZE must be between 1 and 100; got {size}.")
    return size


# ---- Amazon Bedrock ----------------------------------------------------------

DEFAULT_BEDROCK_REGION = "us-east-1"  # N. Virginia
DEFAULT_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
# Request/response format the embedder speaks; other models need other code.
SUPPORTED_EMBEDDING_MODEL_PREFIX = "amazon.titan-embed-text-v2"

_REGION_PATTERN = re.compile(r"^[a-z]{2}(-[a-z]+)+-\d{1,2}$")


def get_bedrock_api_key() -> str:
    """Bedrock API key, sent as a bearer token. From MEMCISIVE_BEDROCK_API_KEY or its _FILE."""
    key = (_read_secret("MEMCISIVE_BEDROCK_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "MEMCISIVE_BEDROCK_API_KEY is not set. Create a Bedrock API key in the AWS console "
            "(Amazon Bedrock > API keys) and set it, or MEMCISIVE_BEDROCK_API_KEY_FILE."
        )
    return key


def bedrock_api_key_configured() -> bool:
    """Whether MEMCISIVE_BEDROCK_API_KEY or its _FILE is set (not whether it is valid)."""
    return any(os.getenv(name, "").strip()
               for name in ("MEMCISIVE_BEDROCK_API_KEY", "MEMCISIVE_BEDROCK_API_KEY_FILE"))


def get_bedrock_region() -> str:
    """AWS region whose Bedrock endpoint memcisive calls; text is processed there."""
    region = os.getenv("MEMCISIVE_BEDROCK_REGION", "").strip().lower() or DEFAULT_BEDROCK_REGION
    if not _REGION_PATTERN.fullmatch(region):
        raise RuntimeError(f"MEMCISIVE_BEDROCK_REGION must be an AWS region like us-east-1; got {region!r}.")
    return region


def get_embedding_model() -> str:
    """Bedrock model id used to embed memories. Only Titan Text Embeddings V2 is supported."""
    model = os.getenv("MEMCISIVE_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    if not model.startswith(SUPPORTED_EMBEDDING_MODEL_PREFIX):
        raise RuntimeError(
            f"MEMCISIVE_EMBEDDING_MODEL must be an Amazon Titan Text Embeddings V2 model "
            f"(e.g. {DEFAULT_EMBEDDING_MODEL}); got {model!r}."
        )
    return model


DEFAULT_RERANK_MODEL = "cohere.rerank-v3-5:0"
SUPPORTED_RERANK_MODEL_PREFIX = "cohere.rerank-v3-5"


def get_rerank_model() -> str:
    """Bedrock id of the rerank model. Only Cohere Rerank 3.5 is supported."""
    model = os.getenv("MEMCISIVE_RERANK_MODEL", "").strip() or DEFAULT_RERANK_MODEL
    if not model.startswith(SUPPORTED_RERANK_MODEL_PREFIX):
        raise RuntimeError(
            f"MEMCISIVE_RERANK_MODEL must be a Cohere Rerank 3.5 model "
            f"(e.g. {DEFAULT_RERANK_MODEL}); got {model!r}."
        )
    return model


# ---- Anthropic API (condensing) -------------------------------------------------

DEFAULT_LLM_MODEL = "claude-haiku-5-5"
_LLM_MODEL_PATTERN = re.compile(r"^claude-[a-z0-9-]+$")
# Where Anthropic may process requests (the API's inference_geo). Unset: not sent,
# so the API's default applies (anywhere). "us" keeps processing in the US (costs more).
LLM_INFERENCE_GEOS = ("global", "us")


def get_anthropic_api_key() -> str:
    """Anthropic API key for condensing memories. From MEMCISIVE_ANTHROPIC_API_KEY or its _FILE."""
    key = (_read_secret("MEMCISIVE_ANTHROPIC_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "MEMCISIVE_ANTHROPIC_API_KEY is not set. Create an API key in the Anthropic Console "
            "(platform.claude.com > API keys) and set it, or MEMCISIVE_ANTHROPIC_API_KEY_FILE."
        )
    return key


def anthropic_api_key_configured() -> bool:
    """Whether MEMCISIVE_ANTHROPIC_API_KEY or its _FILE is set (not whether it is valid)."""
    return any(os.getenv(name, "").strip()
               for name in ("MEMCISIVE_ANTHROPIC_API_KEY", "MEMCISIVE_ANTHROPIC_API_KEY_FILE"))


def get_llm_model() -> str:
    """LLM (Anthropic API model id) that condenses memories."""
    model = os.getenv("MEMCISIVE_LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL
    if not _LLM_MODEL_PATTERN.fullmatch(model):
        raise RuntimeError(
            f"MEMCISIVE_LLM_MODEL must be a model id on the Anthropic API "
            f"(e.g. {DEFAULT_LLM_MODEL}); got {model!r}."
        )
    return model


def get_llm_inference_geo() -> str | None:
    """MEMCISIVE_LLM_INFERENCE_GEO, or None (not sent: processed anywhere)."""
    geo = os.getenv("MEMCISIVE_LLM_INFERENCE_GEO", "").strip().lower()
    if not geo:
        return None
    if geo not in LLM_INFERENCE_GEOS:
        raise RuntimeError(
            f"MEMCISIVE_LLM_INFERENCE_GEO must be one of {', '.join(LLM_INFERENCE_GEOS)} "
            f"(or unset for anywhere); got {geo!r}."
        )
    return geo


DEFAULT_WORKER_CONCURRENCY = 4


def get_worker_concurrency() -> int:
    """How many memories one `memcisive worker` process embeds at the same time."""
    raw = os.getenv("MEMCISIVE_WORKER_CONCURRENCY", "").strip()
    if not raw:
        return DEFAULT_WORKER_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"MEMCISIVE_WORKER_CONCURRENCY must be a whole number; got {raw!r}.") from None
    if not 1 <= value <= 32:
        raise RuntimeError(f"MEMCISIVE_WORKER_CONCURRENCY must be between 1 and 32; got {value}.")
    return value


# ---- access tokens -----------------------------------------------------------

DEFAULT_TOKEN_TTL = 900  # 15 minutes
MIN_TOKEN_TTL = 60
MAX_TOKEN_TTL = 86_400  # 24 hours


def get_token_issuer() -> str:
    """The "iss" claim of tokens memcisive issues, and the only issuer it accepts."""
    return os.getenv("MEMCISIVE_TOKEN_ISSUER", "").strip() or "memcisive"


def get_token_audience() -> str:
    """The "aud" claim of tokens memcisive issues, and the only audience it accepts."""
    return os.getenv("MEMCISIVE_TOKEN_AUDIENCE", "").strip() or "memcisive-api"


def get_token_ttl() -> int:
    """Lifetime of issued access tokens, in seconds."""
    raw = os.getenv("MEMCISIVE_TOKEN_TTL", "").strip()
    if not raw:
        return DEFAULT_TOKEN_TTL
    try:
        ttl = int(raw)
    except ValueError:
        raise RuntimeError(f"MEMCISIVE_TOKEN_TTL must be a whole number of seconds; got {raw!r}.") from None
    if not MIN_TOKEN_TTL <= ttl <= MAX_TOKEN_TTL:
        raise RuntimeError(
            f"MEMCISIVE_TOKEN_TTL must be between {MIN_TOKEN_TTL} and {MAX_TOKEN_TTL} seconds; got {ttl}."
        )
    return ttl


def token_strict_mode() -> bool:
    """Strict mode: also check on every request that the client and key are still valid.

    Default (stateless): tokens are checked cryptographically only, so a revoked
    key or disabled client keeps working until its current tokens expire.
    """
    return _bool("MEMCISIVE_TOKEN_STRICT", False)


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise RuntimeError(f"{name} must be true or false; got {raw!r}.")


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
    return _read_secret("MEMCISIVE_SIGNING_KEY")


def get_previous_signing_keys_pem() -> str | None:
    """PEM key(s), private or public, still accepted for tokens signed before a rotation."""
    return _read_secret("MEMCISIVE_PREVIOUS_SIGNING_KEYS")


LOG_FORMATS = ("json", "text")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def get_log_format() -> str:
    """MEMCISIVE_LOG_FORMAT: json or text; default text in development, json otherwise."""
    raw = os.getenv("MEMCISIVE_LOG_FORMAT", "").strip().lower()
    if not raw:
        return "text" if get_env() == "development" else "json"
    if raw not in LOG_FORMATS:
        raise RuntimeError(f"MEMCISIVE_LOG_FORMAT must be json or text; got {raw!r}.")
    return raw


def get_log_level() -> str:
    """MEMCISIVE_LOG_LEVEL: DEBUG, INFO (default), WARNING or ERROR."""
    raw = os.getenv("MEMCISIVE_LOG_LEVEL", "").strip().upper() or "INFO"
    if raw not in LOG_LEVELS:
        raise RuntimeError(
            f"MEMCISIVE_LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}; got {raw!r}.")
    return raw


def get_metrics_port() -> int | None:
    """MEMCISIVE_METRICS_PORT: where to serve Prometheus metrics; None (unset) = off."""
    raw = os.getenv("MEMCISIVE_METRICS_PORT", "").strip()
    if not raw:
        return None
    try:
        port = int(raw)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise RuntimeError(f"MEMCISIVE_METRICS_PORT must be a port number (1-65535); got {raw!r}.")
    return port


def get_metrics_host() -> str:
    """MEMCISIVE_METRICS_HOST: address the metrics listener binds to. Default 127.0.0.1
    (this machine only); 0.0.0.0 inside a container, on a private network."""
    return os.getenv("MEMCISIVE_METRICS_HOST", "").strip() or "127.0.0.1"


DEFAULT_RATE_LIMIT = 600  # requests per minute per client, every /v1 data endpoint
DEFAULT_CONTEXT_RATE_LIMIT = 60  # /v1/memories/context requests per minute per client


def _rate(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 <= value <= 1_000_000:
        raise RuntimeError(f"{name} must be a whole number of requests per minute "
                           f"(0 = no limit); got {raw!r}.")
    return value


def get_rate_limit() -> int:
    """MEMCISIVE_RATE_LIMIT: requests per minute per client (0 = no limit). Default 600."""
    return _rate("MEMCISIVE_RATE_LIMIT", DEFAULT_RATE_LIMIT)


def get_context_rate_limit() -> int:
    """MEMCISIVE_CONTEXT_RATE_LIMIT: /context requests per minute per client (0 = no limit).
    Default 60."""
    return _rate("MEMCISIVE_CONTEXT_RATE_LIMIT", DEFAULT_CONTEXT_RATE_LIMIT)


# ---- API server ---------------------------------------------------------------

DEFAULT_SERVER_THREADS = 100
DEFAULT_FORWARDED_ALLOW_IPS = "127.0.0.1,::1"


def get_server_threads() -> int:
    """MEMCISIVE_SERVER_THREADS: requests one `memcisive serve` process handles at the same time
    (its thread pool; each request holds a thread, /context for the LLM call too)."""
    raw = os.getenv("MEMCISIVE_SERVER_THREADS", "").strip()
    if not raw:
        return DEFAULT_SERVER_THREADS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= 1000:
        raise RuntimeError(f"MEMCISIVE_SERVER_THREADS must be a whole number between 1 and 1000; "
                           f"got {raw!r}.")
    return value


def get_forwarded_allow_ips() -> str:
    """MEMCISIVE_FORWARDED_ALLOW_IPS: proxies whose X-Forwarded-For / -Proto headers are
    trusted, as comma-separated addresses or networks, or * for any. Default: this machine."""
    raw = os.getenv("MEMCISIVE_FORWARDED_ALLOW_IPS", "").strip() or DEFAULT_FORWARDED_ALLOW_IPS
    if raw == "*":
        return raw
    entries = [entry.strip() for entry in raw.split(",")]
    for entry in entries:
        try:
            ipaddress.ip_network(entry, strict=False)
        except ValueError:
            raise RuntimeError(
                "MEMCISIVE_FORWARDED_ALLOW_IPS must be comma-separated IP addresses or networks "
                f"(e.g. 172.16.0.0/12), or *; got {entry!r}."
            ) from None
    return ",".join(entries)
