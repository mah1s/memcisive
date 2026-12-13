"""Embedding search queries, in the API server, while the request waits.

Search compares the query's vector with the stored chunk vectors, so the query
must be embedded with the same model, at request time. That gives API servers
Bedrock access too: give them their own Bedrock API key, separate from the
workers', so either can be rotated or revoked alone.

If embedding fails (Bedrock slow or down, key refused), embed() returns None
and search falls back to keyword matching instead of failing the request.
A short timeout keeps a slow Bedrock from making searches slow.

Each successful call is added to the calling client's usage as operation "search".
"""

import logging
import threading

from psycopg import errors
from psycopg_pool import ConnectionPool

from mem_ai import config, db
from mem_ai.embeddings import QUERY_TIMEOUT, BedrockEmbedder, Embedder, EmbeddingError, get_embedder
from mem_ai.usage import Usage, record_usage

logger = logging.getLogger(__name__)


class QueryEmbedder:
    def __init__(self, embedder: Embedder, pool: ConnectionPool) -> None:
        self._embedder = embedder
        self._pool = pool

    @property
    def model(self) -> str:
        """Search may only compare vectors made by this model."""
        return self._embedder.model

    def embed(self, client_id: str, text: str) -> list[float] | None:
        """The query's vector, or None if Bedrock couldn't provide one (use keyword search)."""
        try:
            embedding = self._embedder.embed(text)
        except EmbeddingError as exc:
            log = logger.error if exc.kind == "configuration" else logger.warning
            log("Search query of %s not embedded, using keyword search only: %s", client_id, exc)
            return None

        try:
            with self._pool.connection() as conn:
                conn.execute("SELECT set_config('memai.client_id', %s, true)", (client_id,))
                record_usage(conn, client_id, "search",
                             Usage(self.model, requests=1, input_tokens=embedding.input_tokens))
        except errors.ForeignKeyViolation:
            pass  # the client was just deleted; its search finds nothing anyway
        return embedding.vector


# One embedder (and HTTP connection pool) per process, like the database pool.
_lock = threading.Lock()
_embedders: dict[tuple[str, str, str], BedrockEmbedder] = {}


def get_query_embedder() -> QueryEmbedder | None:
    """The process's query embedder, or None when no Bedrock API key is configured
    (allowed only in development, where search is then keyword-only)."""
    if not config.bedrock_api_key_configured():
        return None
    key = (config.get_bedrock_api_key(), config.get_bedrock_region(), config.get_embedding_model())
    with _lock:
        embedder = _embedders.get(key)
        if embedder is None:
            embedder = _embedders[key] = get_embedder(timeout=QUERY_TIMEOUT)
    return QueryEmbedder(embedder, db.get_pool())


def close_query_embedders() -> None:
    with _lock:
        for embedder in _embedders.values():
            embedder.close()
        _embedders.clear()


def check_query_embedding() -> None:
    """Startup check: search needs Bedrock settings outside development (fail closed)."""
    config.get_bedrock_region()  # always validate what is set
    config.get_embedding_model()
    if config.bedrock_api_key_configured():
        config.get_bedrock_api_key()  # set: must also be readable (and not set twice)
        return
    if config.get_env() != "development":
        raise RuntimeError(
            "MEMAI_BEDROCK_API_KEY is not set. The API server needs a Bedrock API key to "
            "embed search queries; give API servers their own key, separate from the workers'."
        )
    logger.warning(
        "MEMAI_BEDROCK_API_KEY is not set: search will use keyword matching only. "
        "Allowed only because MEMAI_ENV=development."
    )
