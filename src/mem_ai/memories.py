"""Memory endpoints (mounted under /v1). Storage is not implemented yet:
accepted memories are printed to stdout."""

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field

from mem_ai.auth import Client, require_scope
from mem_ai.errors import error_responses

MAX_CONTENT_LENGTH = 100_000

router = APIRouter(tags=["memories"])


class MemoryCreate(BaseModel):
    # Unknown fields are rejected, so typos (e.g. "contnet") fail loudly.
    model_config = ConfigDict(extra="forbid")

    content: str = Field(
        min_length=1,
        max_length=MAX_CONTENT_LENGTH,
        description="The memory itself.",
        examples=["The user prefers concise answers."],
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional JSON object stored alongside the memory.",
        examples=[{"source": "chat", "session": "abc123"}],
    )


class Memory(BaseModel):
    id: str = Field(description="Unique id of the memory.")
    client_id: str = Field(description="The client that created it.")
    content: str
    metadata: dict[str, Any]
    created_at: datetime


@router.post(
    "/memories",
    status_code=status.HTTP_201_CREATED,
    response_model=Memory,
    responses=error_responses(401, 403, 422),
)
def create_memory(
    memory: MemoryCreate,
    client: Client = Depends(require_scope("memory:write")),
) -> Memory:
    """Add a memory for the calling client. Requires the `memory:write` scope."""
    created = Memory(
        id=str(uuid.uuid4()),
        client_id=client.id,
        content=memory.content,
        metadata=memory.metadata,
        created_at=datetime.now(UTC),
    )
    print(json.dumps(created.model_dump(mode="json"), indent=2), flush=True)
    return created
