"""Work done for a search request while it waits: embedding the query, reranking.

Search compares the query's vector with the stored chunk vectors, so the query
must be embedded with the same model, at request time. That gives API servers
Bedrock access too: give them their own Bedrock API key, separate from the
workers', so either can be rotated or revoked alone.

If embedding fails (Bedrock slow or down, key refused), embed() returns None
and search falls back to keyword matching instead of failing the request.
A short timeout keeps a slow Bedrock from making searches slow.

Each successful call is added to the calling client's usage as operation "search".

Reranking (on by default; `rerank: false` skips it): Cohere Rerank 3.5 reads the
query with each candidate's matching text and reorders them. If it fails,
rerank() returns None and the results keep search's order. Its cost is added to
the client's usage as operation "rerank" (requests = search units).
"""

import logging
import threading
from collections.abc import Sequence
from dataclasses import replace

from psycopg import errors
from psycopg_pool import ConnectionPool

from memcisive import config, db
from memcisive.embeddings import QUERY_TIMEOUT, BedrockEmbedder, Embedder, EmbeddingError, get_embedder
from memcisive.breaker import breaker_for
from memcisive.logs import throttled
from memcisive.memories.store import SearchHit
from memcisive.rerank import Ranking, Reranker, RerankError, get_process_reranker
from memcisive.usage import Usage, record_usage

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
        breaker = breaker_for("bedrock_embed")
        if not breaker.allow():
            return None
        try:
            embedding = self._embedder.embed(text)
        except EmbeddingError as exc:
            breaker.record(exc.kind)
            throttled(logger, logging.ERROR if exc.kind == "configuration" else logging.WARNING,
                      f"query-embedding-{exc.kind}",
                      "Search query of %s not embedded, using keyword search only: %s",
                      client_id, exc)
            return None
        except BaseException:
            breaker.record("other")
            raise
        breaker.record(None)

        record_usage_for(self._pool, client_id, "search",
                Usage(self.model, requests=1, input_tokens=embedding.input_tokens))
        return embedding.vector


class QueryReranker:
    def __init__(self, reranker: Reranker, pool: ConnectionPool) -> None:
        self._reranker = reranker
        self._pool = pool

    @property
    def model(self) -> str:
        return self._reranker.model

    def rerank(self, client_id: str, query: str, hits: Sequence[SearchHit],
               limit: int) -> list[SearchHit] | None:
        """The `limit` most relevant of `hits`, best first, scored by the reranker (0 to 1);
        None if reranking failed (keep search's order)."""
        if not hits:
            return []
        breaker = breaker_for("bedrock_rerank")
        if not breaker.allow():
            return None
        try:
            ranking = self._reranker.rerank(query, [hit.match for hit in hits], top_n=limit)
        except RerankError as exc:
            breaker.record(exc.kind)
            throttled(logger, logging.ERROR if exc.kind == "configuration" else logging.WARNING,
                      f"rerank-{exc.kind}", "Search results of %s not reranked: %s",
                      client_id, exc)
            return None
        except BaseException:
            breaker.record("other")
            raise
        breaker.record(None)
        if ranking.search_units:
            record_usage_for(self._pool, client_id, "rerank", ranking.usage(self.model))
        return apply_ranking(hits, ranking)


def apply_ranking(hits: Sequence[SearchHit], ranking: Ranking) -> list[SearchHit]:
    """`hits` in the ranking's order, with its relevance scores."""
    return [replace(hits[ranked.index], score=ranked.score) for ranked in ranking.results]


def record_usage_for(pool: ConnectionPool, client_id: str, operation: str,
                     usage: Usage) -> None:
    """Add a request-time Bedrock/Anthropic call to the client's usage, in its own transaction."""
    try:
        with pool.connection() as conn:
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
            record_usage(conn, client_id, operation, usage)
    except errors.ForeignKeyViolation:
        pass  # the client was just deleted; its search finds nothing anyway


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


def get_query_reranker() -> QueryReranker | None:
    """The process's reranker, or None when no Bedrock API key is configured
    (development only: rerank requests then return search's order)."""
    reranker = get_process_reranker()
    return QueryReranker(reranker, db.get_pool()) if reranker else None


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
            "MEMCISIVE_BEDROCK_API_KEY is not set. The API server needs a Bedrock API key to "
            "embed search queries; give API servers their own key, separate from the workers'."
        )
    logger.warning(
        "MEMCISIVE_BEDROCK_API_KEY is not set: search will use keyword matching only. "
        "Allowed only because MEMCISIVE_ENV=development."
    )
