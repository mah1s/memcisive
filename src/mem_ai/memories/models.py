"""Request and response models for the memory endpoints."""

import json
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_CONTENT_LENGTH = 100_000  # characters; also enforced by the database
MAX_METADATA_BYTES = 16_384  # as compact JSON
MAX_METADATA_DEPTH = 8  # nesting levels of objects/arrays
MAX_IDEMPOTENCY_KEY_LENGTH = 255  # also enforced by the database
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100


def _depth(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + max((_depth(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(v) for v in value), default=0)
    return 0


class MemoryCreate(BaseModel):
    # Unknown fields are rejected, so typos (e.g. "contnet") fail loudly.
    model_config = ConfigDict(extra="forbid")

    content: str = Field(
        min_length=1,
        max_length=MAX_CONTENT_LENGTH,
        description="The memory itself, in English. Stored as given; it cannot be edited later.",
        examples=["The user prefers concise answers."],
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            f"Optional JSON object stored alongside the memory, for filtering. "
            f"At most {MAX_METADATA_BYTES} bytes as JSON and {MAX_METADATA_DEPTH} levels deep."
        ),
        examples=[{"source": "chat", "session": "abc123"}],
    )

    @field_validator("content")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        if "\x00" in value:  # PostgreSQL text can't store NUL characters
            raise ValueError("content must not contain NUL characters")
        return value

    @field_validator("metadata")
    @classmethod
    def _limit_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return validate_metadata(value)


def validate_metadata(value: dict[str, Any]) -> dict[str, Any]:
    """Check stored metadata and metadata filters against the same limits."""
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    if len(encoded.encode()) > MAX_METADATA_BYTES:
        raise ValueError(f"metadata must be at most {MAX_METADATA_BYTES} bytes as JSON")
    if _depth(value) > MAX_METADATA_DEPTH:
        raise ValueError(f"metadata must be at most {MAX_METADATA_DEPTH} levels deep")
    if "\\u0000" in encoded:  # jsonb can't store NUL characters either
        raise ValueError("metadata must not contain NUL characters")
    return value


MemoryStatus = Literal["pending", "ready", "failed"]


class Memory(BaseModel):
    id: UUID = Field(description="Unique id of the memory.")
    client_id: str = Field(description="The client that created it.")
    content: str
    metadata: dict[str, Any]
    status: MemoryStatus = Field(
        description="Search indexing progress: pending until the memory is embedded for "
        "semantic search, then ready (or failed)."
    )
    created_at: datetime


class MemoryList(BaseModel):
    data: list[Memory] = Field(description="This page's memories, newest first.")
    next_cursor: str | None = Field(
        description="Pass as `cursor` to get the next page; null on the last page."
    )


MAX_QUERY_LENGTH = 1_000  # characters
DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 50  # the store fuses 50 candidates from each of vector and keyword search


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="What to look for, in English: a question or a few words.",
        examples=["What drinks does the user like?"],
    )
    limit: int = Field(
        default=DEFAULT_SEARCH_LIMIT, ge=1, le=MAX_SEARCH_LIMIT,
        description="Maximum number of memories to return.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description='Only memories whose metadata contains this JSON object, e.g. {"source":"chat"}.',
        examples=[{"source": "chat"}],
    )

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        if "\x00" in value:
            raise ValueError("query must not contain NUL characters")
        return value

    @field_validator("metadata")
    @classmethod
    def _limit_filter(cls, value: dict[str, Any]) -> dict[str, Any]:
        return validate_metadata(value)


class SearchHit(BaseModel):
    memory: Memory
    score: float = Field(
        description="Relevance, for ordering this response's results only: higher is better. "
        "Not comparable across queries."
    )
    match: str = Field(
        description="The part of the memory that matched best (the whole memory if it is short)."
    )


class SearchResults(BaseModel):
    data: list[SearchHit] = Field(description="Matching memories, most relevant first.")
    mode: Literal["semantic", "keyword"] = Field(
        description="semantic: ranked by meaning (memories not embedded yet are matched by "
        "keywords). keyword: matched by keywords only, because semantic search was "
        "unavailable for this request."
    )
