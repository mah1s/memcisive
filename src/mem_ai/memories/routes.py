"""Memory endpoints (mounted under /v1, behind access-token auth)."""

from fastapi import APIRouter, Depends, status

from mem_ai.auth import Client, require_scope
from mem_ai.errors import APIError, error_responses
from mem_ai.memories.models import Memory, MemoryCreate
from mem_ai.memories.store import MemoryStore, UnknownClient, get_memory_store

router = APIRouter(tags=["memories"])


@router.post(
    "/memories",
    status_code=status.HTTP_201_CREATED,
    response_model=Memory,
    responses=error_responses(401, 403, 422),
)
def create_memory(
    memory: MemoryCreate,
    client: Client = Depends(require_scope("memory:write")),
    store: MemoryStore = Depends(get_memory_store),
) -> Memory:
    """Add a memory for the calling client. Requires the `memory:write` scope."""
    try:
        return store.create(client.id, memory.content, memory.metadata).memory
    except UnknownClient:
        # A token of a deleted client, still within its lifetime (stateless mode).
        raise APIError(
            401,
            "invalid_token",
            "The client this token was issued to no longer exists.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from None
