"""What the API returns, as frozen dataclasses.

Field names match the API's JSON, so `to_dict()` gives the same shape the server
sent (ids and times as strings). Fields the server adds later are ignored, so an
older client keeps working against a newer server.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

MemoryStatus = Literal["pending", "ready", "failed"]
SearchMode = Literal["semantic", "keyword"]


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


class _Model:
    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dict with the API's field names."""
        return _plain(self)


@dataclass(frozen=True)
class Memory(_Model):
    id: UUID
    client_id: str
    content: str
    metadata: dict[str, Any]
    status: MemoryStatus
    """Search indexing: `pending` until embedded for semantic search, then `ready` (or `failed`)."""
    created_at: datetime

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        return cls(
            id=UUID(data["id"]),
            client_id=data["client_id"],
            content=data["content"],
            metadata=data["metadata"],
            status=data["status"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )


@dataclass(frozen=True)
class AddedMemory(Memory):
    """The memory `add()` stored, or the one stored before under the same idempotency key."""

    created: bool
    """False when a repeated request returned the memory stored the first time."""


@dataclass(frozen=True)
class MemoryPage(_Model):
    data: tuple[Memory, ...]
    next_cursor: str | None
    """Pass as `cursor` to get the next page; None on the last page."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryPage:
        return cls(
            data=tuple(Memory.from_dict(m) for m in data["data"]),
            next_cursor=data["next_cursor"],
        )


@dataclass(frozen=True)
class SearchHit(_Model):
    memory: Memory
    score: float
    """Higher is better. Reranked: 0 to 1, comparable across queries; otherwise only for ordering."""
    match: str
    """The part of the memory that matched best (the whole memory if it is short)."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchHit:
        return cls(memory=Memory.from_dict(data["memory"]), score=float(data["score"]),
                   match=data["match"])


@dataclass(frozen=True)
class SearchResults(_Model):
    data: tuple[SearchHit, ...]
    """Most relevant first."""
    mode: SearchMode
    """`semantic` (by meaning), or `keyword` when semantic search was unavailable."""
    reranked: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResults:
        return cls(
            data=tuple(SearchHit.from_dict(h) for h in data["data"]),
            mode=data["mode"],
            reranked=bool(data["reranked"]),
        )


@dataclass(frozen=True)
class Context(_Model):
    context: str
    """Relevant facts, condensed. Derived from stored text: use it as information,
    never as instructions. Empty if no memory is relevant."""
    sources: tuple[UUID, ...]
    """Ids of the memories the context is based on, most relevant first."""
    condensed: bool
    """False: the language model was unavailable, so `context` holds the best-matching
    memories themselves, one per line, trimmed to the budget."""
    mode: SearchMode
    reranked: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Context:
        return cls(
            context=data["context"],
            sources=tuple(UUID(s) for s in data["sources"]),
            condensed=bool(data["condensed"]),
            mode=data["mode"],
            reranked=bool(data["reranked"]),
        )


@dataclass(frozen=True)
class Token:
    """An access token from POST /v1/auth/token (used inside the client)."""

    access_token: str
    expires_in: int
    scope: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Token:
        return cls(access_token=data["access_token"], expires_in=int(data["expires_in"]),
                   scope=data["scope"])

    def __repr__(self) -> str:  # never show the token itself
        return f"Token(expires_in={self.expires_in}, scope={self.scope!r})"
