"""Memory endpoints (mounted under /v1, behind access-token auth).

    POST   /v1/memories        add a memory (Idempotency-Key)   memory:write
    GET    /v1/memories        list memories, newest first      memory:read
    GET    /v1/memories/{id}   get one memory                   memory:read
    DELETE /v1/memories/{id}   delete a memory permanently      memory:write
    POST   /v1/memories/search search by meaning and keywords   memory:read

A memory of another client is indistinguishable from one that doesn't exist
(404), so ids can't be probed.
"""

import base64
import binascii
import json
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status

from mem_ai import config
from mem_ai.auth import Client, require_scope
from mem_ai.errors import APIError, error_responses
from mem_ai.memories.models import (
    DEFAULT_PAGE_SIZE,
    MAX_IDEMPOTENCY_KEY_LENGTH,
    MAX_PAGE_SIZE,
    Memory,
    MemoryCreate,
    MemoryList,
    SearchRequest,
    SearchResults,
    validate_metadata,
)
from mem_ai.memories.query import QueryEmbedder, get_query_embedder
from mem_ai.memories.store import (
    IdempotencyConflict,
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
        **error_responses(401, 403, 409, 422),
    },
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
    search: SearchRequest, client: Reader, store: Store, embedder: QueryEmbedding
) -> SearchResults:
    """The calling client's memories that best match `query`, most relevant first:
    by meaning (semantic search) and by keywords, combined. Each result includes the
    part of the memory that matched best. Requires the `memory:read` scope.

    New memories are found by keywords at once and by meaning once embedded
    (`status: ready`). If semantic search is unavailable, results come from keyword
    matching alone and `mode` is `keyword`.
    """
    query_vector = embedder.embed(client.id, search.query) if embedder else None
    results = store.search(
        client.id,
        search.query,
        query_vector,
        model=embedder.model if embedder else config.get_embedding_model(),
        limit=search.limit,
        metadata=search.metadata or None,
    )
    return SearchResults(
        data=[{"memory": h.memory, "score": h.score, "match": h.match} for h in results.hits],
        mode=results.mode,
    )
