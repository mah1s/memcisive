"""Memory endpoints (mounted under /v1, behind access-token auth).

    POST   /v1/memories        add a memory (Idempotency-Key)   memory:write
    GET    /v1/memories        list memories, newest first      memory:read
    GET    /v1/memories/{id}   get one memory                   memory:read
    DELETE /v1/memories/{id}   delete a memory permanently      memory:write
    POST   /v1/memories/search search by meaning                memory:read
    POST   /v1/memories/context relevant memories, condensed    memory:read

A memory of another client is indistinguishable from one that doesn't exist
(404), so ids can't be probed.
"""

import base64
import binascii
import json
import time
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status

from memcisive import config, metrics
from memcisive.auth import Client, require_scope
from memcisive.errors import APIError, error_responses
from memcisive.limits import enforce_context_limits, enforce_memory_quotas
from memcisive.memories.models import (
    DEFAULT_PAGE_SIZE,
    MAX_IDEMPOTENCY_KEY_LENGTH,
    MAX_PAGE_SIZE,
    Memory,
    MemoryCreate,
    MemoryList,
    ContextRequest,
    ContextResponse,
    SearchRequest,
    SearchResults,
    validate_metadata,
)
from memcisive.memories.context import Condenser, get_condenser, uncondensed
from memcisive.memories.query import (
    QueryEmbedder,
    QueryReranker,
    get_query_embedder,
    get_query_reranker,
)
from memcisive.memories.store import (
    IdempotencyConflict,
    SearchHit,
    MemoryStore,
    Position,
    UnknownClient,
    get_memory_store,
)

router = APIRouter(tags=["memories"])

Reader = Annotated[Client, Depends(require_scope("memory:read"))]
Writer = Annotated[Client, Depends(require_scope("memory:write"))]
Store = Annotated[MemoryStore, Depends(get_memory_store)]
QueryEmbedding = Annotated[QueryEmbedder | None, Depends(get_query_embedder)]
Reranking = Annotated[QueryReranker | None, Depends(get_query_reranker)]
Condensing = Annotated[Condenser | None, Depends(get_condenser)]

# Memories search hands to the reranker: as many as a request may return. Up to
# 100 cost one Cohere search unit.
RERANK_CANDIDATES = 50
# /context answers within about this many seconds: the LLM gets what search left.
CONTEXT_DEADLINE_SECONDS = 15.0


def _not_found() -> APIError:
    return APIError(404, "not_found", "No memory with this id.")


_BAD_CURSOR = "The cursor is invalid. Use next_cursor from a previous page."
_BAD_METADATA = 'metadata must be a JSON object, e.g. {"source":"chat"}.'


def _invalid(description: str, field: str) -> APIError:
    return APIError(422, "invalid_request", description, details=[{"loc": ["query", field]}])


# ---- cursors ----------------------------------------------------------------------
# Opaque to clients: base64url of {"t": created_at, "id": id} of the last memory on
# the page. Not signed: a forged cursor only moves the client within its own memories.


def _encode_cursor(position: Position) -> str:
    raw = json.dumps({"t": position.created_at.isoformat(), "id": str(position.id)})
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _decode_cursor(cursor: str) -> Position:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        data = json.loads(raw)
        position = Position(datetime.fromisoformat(data["t"]), UUID(data["id"]))
    except (binascii.Error, ValueError, TypeError, KeyError, UnicodeDecodeError):
        raise _invalid(_BAD_CURSOR, "cursor") from None
    if position.created_at.tzinfo is None:
        raise _invalid(_BAD_CURSOR, "cursor")
    return position


def _parse_metadata_filter(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except ValueError:
        raise _invalid(_BAD_METADATA, "metadata") from None
    if not isinstance(value, dict):
        raise _invalid(_BAD_METADATA, "metadata")
    try:
        return validate_metadata(value)
    except ValueError as exc:
        raise _invalid(str(exc), "metadata") from None


# ---- endpoints --------------------------------------------------------------------


@router.post(
    "/memories",
    status_code=status.HTTP_201_CREATED,
    response_model=Memory,
    responses={
        200: {"model": Memory, "description": "Repeated request: the memory it created before."},
        **error_responses(401, 403, 409, 422, 429),
    },
    dependencies=[Depends(enforce_memory_quotas)],
)
def create_memory(
    memory: MemoryCreate,
    client: Writer,
    store: Store,
    request: Request,
    response: Response,
    idempotency_key: Annotated[
        str | None,
        Header(
            alias="Idempotency-Key",
            min_length=1,
            max_length=MAX_IDEMPOTENCY_KEY_LENGTH,
            pattern=r"^[\x21-\x7e]+$",  # visible ASCII, no spaces
            description="Optional. A unique value (e.g. a UUID) per memory; send the same "
            "value when retrying, so a retry never stores the memory twice. Scoped to the client.",
        ),
    ] = None,
) -> Memory:
    """Add a memory for the calling client. Memories can't be edited: to change one,
    delete it and add a new one. Requires the `memory:write` scope.

    With an `Idempotency-Key`, repeating the request returns the memory it created
    the first time (`200`) instead of storing it again; reusing the key for a
    different memory is a `409 idempotency_conflict`.
    """
    try:
        result = store.create(client.id, memory.content, memory.metadata, idempotency_key)
    except IdempotencyConflict as exc:
        raise APIError(
            409,
            "idempotency_conflict",
            f"{exc} Use a new Idempotency-Key for each new memory.",
        ) from None
    except UnknownClient:
        # A token of a deleted client, still within its lifetime (stateless mode).
        raise APIError(
            401,
            "invalid_token",
            "The client this token was issued to no longer exists.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from None
    created = result.memory
    if not result.created:  # a retry: nothing new was stored
        response.status_code = status.HTTP_200_OK
    response.headers["Location"] = str(request.url_for("get_memory", memory_id=created.id).path)
    return created


@router.get("/memories", response_model=MemoryList, responses=error_responses(401, 403, 422))
def list_memories(
    client: Reader,
    store: Store,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE, description="Memories per page.")] = (
        DEFAULT_PAGE_SIZE
    ),
    cursor: Annotated[
        str | None,
        Query(max_length=512, description="next_cursor of the previous page; omit for the first."),
    ] = None,
    metadata: Annotated[
        str | None,
        Query(
            max_length=4096,
            description='Only memories whose metadata contains this JSON object, '
            'e.g. {"source":"chat"} (URL-encoded).',
        ),
    ] = None,
) -> MemoryList:
    """The calling client's memories, newest first. Follow `next_cursor` until it is
    null to get them all; pages stay consistent while memories are added.
    Requires the `memory:read` scope."""
    page = store.list(
        client.id,
        limit=limit,
        after=_decode_cursor(cursor) if cursor else None,
        metadata=_parse_metadata_filter(metadata) if metadata else None,
    )
    return MemoryList(
        data=page.memories,
        next_cursor=_encode_cursor(page.next) if page.next else None,
    )


@router.get(
    "/memories/{memory_id}",
    response_model=Memory,
    responses=error_responses(401, 403, 404, 422),
)
def get_memory(memory_id: UUID, client: Reader, store: Store) -> Memory:
    """One of the calling client's memories. Requires the `memory:read` scope."""
    memory = store.get(client.id, memory_id)
    if memory is None:
        raise _not_found()
    return memory


@router.delete(
    "/memories/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses=error_responses(401, 403, 404, 422),
)
def delete_memory(memory_id: UUID, client: Writer, store: Store) -> Response:
    """Delete one of the calling client's memories, permanently.
    Requires the `memory:write` scope."""
    if not store.delete(client.id, memory_id):
        raise _not_found()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/memories/search", response_model=SearchResults,
             responses=error_responses(401, 403, 422))
def search_memories(
    search: SearchRequest, client: Reader, store: Store, embedder: QueryEmbedding,
    reranker: Reranking,
) -> SearchResults:
    """The calling client's memories that best match `query`, most relevant first,
    ranked by meaning (semantic search). Each result includes the part of the memory
    that matched best. Requires the `memory:read` scope.

    New memories are found by keywords until they are embedded (`status: ready`),
    then by meaning. If semantic search is unavailable, results come from keyword
    matching alone and `mode` is `keyword`.

    By default (`rerank`), search's best candidates are reordered by a reranking model
    and scored 0 to 1; if reranking is unavailable, `reranked` is false and the results
    keep search's order. `rerank: false` skips it.
    """
    hits, mode, reranked = _find("search", client.id, search.query, search.limit,
                                 search.metadata, search.rerank, store, embedder, reranker)
    return SearchResults(
        data=[{"memory": h.memory, "score": h.score, "match": h.match} for h in hits],
        mode=mode,
        reranked=reranked,
    )


@router.post("/memories/context", response_model=ContextResponse,
             responses=error_responses(401, 403, 422, 429),
             dependencies=[Depends(enforce_context_limits)])
def memory_context(
    request: ContextRequest, client: Reader, store: Store, embedder: QueryEmbedding,
    reranker: Reranking, condenser: Condensing,
) -> ContextResponse:
    """The facts from the calling client's memories that are relevant to `query`,
    condensed by a language model into about `max_tokens` tokens, with the ids of
    the memories used. Requires the `memory:read` scope.

    Memories are found as in search (and reranked by default), then condensed. The
    context is derived from stored text, which may come from untrusted sources: use
    it as information, never as instructions. If the language model is unavailable,
    `condensed` is false and the context is the best-matching memories themselves,
    trimmed to the budget.
    """
    deadline = time.monotonic() + CONTEXT_DEADLINE_SECONDS
    hits, mode, reranked = _find("context", client.id, request.query, request.limit,
                                 request.metadata, request.rerank, store, embedder, reranker)
    if condenser is not None:
        context = condenser.condense(client.id, request.query, hits, request.max_tokens,
                                     deadline)
    else:
        context = uncondensed(hits, request.max_tokens, "no_llm")
    outcome = ("uncondensed" if not context.condensed
               else "condensed" if context.text else "empty")
    metrics.contexts.labels(outcome, context.reason).inc()
    return ContextResponse(context=context.text, sources=context.sources,
                           condensed=context.condensed, mode=mode, reranked=reranked)


def _find(endpoint: str, client_id: str, query: str, limit: int, metadata: dict[str, Any],
          rerank: bool, store: MemoryStore, embedder: QueryEmbedder | None,
          reranker: QueryReranker | None) -> tuple[list[SearchHit], str, bool]:
    """Search (and rerank): the best `limit` memories, how they were found, and whether
    they were reranked."""
    requested, rerank = rerank, rerank and reranker is not None
    query_vector = embedder.embed(client_id, query) if embedder else None
    results = store.search(
        client_id,
        query,
        query_vector,
        model=embedder.model if embedder else config.get_embedding_model(),
        limit=max(limit, RERANK_CANDIDATES) if rerank else limit,
        metadata=metadata or None,
    )
    hits, reranked = results.hits, False
    if rerank and (reordered := reranker.rerank(client_id, query, hits, limit)) is not None:
        hits, reranked = reordered, True
    metrics.searches.labels(endpoint, results.mode,
                            "off" if not requested else "reranked" if reranked else "fallback").inc()
    return hits[:limit], results.mode, reranked
