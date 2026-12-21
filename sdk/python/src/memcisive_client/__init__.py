"""Python client for memcisive, memory for AI agents.

    from memcisive_client import Memcisive

    with Memcisive() as mc:  # MEMCISIVE_API_KEY and MEMCISIVE_BASE_URL
        mc.memories.add("The user is allergic to peanuts.")
        print(mc.memories.context("What should I cook for the user?").context)

`AsyncMemcisive` is the same for asyncio. Errors are in `memcisive_client.errors`
(also importable from here).
"""

from memcisive_client._async import AsyncMemcisive, AsyncMemories
from memcisive_client._sync import Memcisive, Memories
from memcisive_client._version import __version__
from memcisive_client.errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    ConflictError,
    IdempotencyConflictError,
    MemcisiveError,
    NotFoundError,
    PermissionDeniedError,
    QuotaExceededError,
    RateLimitError,
    ServerError,
    ServiceUnavailableError,
    UnexpectedResponseError,
    ValidationError,
)
from memcisive_client.models import (
    AddedMemory,
    Context,
    Memory,
    MemoryPage,
    SearchHit,
    SearchResults,
)

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AddedMemory",
    "AsyncMemcisive",
    "AsyncMemories",
    "AuthenticationError",
    "BadRequestError",
    "ConfigurationError",
    "ConflictError",
    "Context",
    "IdempotencyConflictError",
    "Memcisive",
    "MemcisiveError",
    "Memories",
    "Memory",
    "MemoryPage",
    "NotFoundError",
    "PermissionDeniedError",
    "QuotaExceededError",
    "RateLimitError",
    "SearchHit",
    "SearchResults",
    "ServerError",
    "ServiceUnavailableError",
    "UnexpectedResponseError",
    "ValidationError",
    "__version__",
]
