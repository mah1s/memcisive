"""Exceptions raised by the client.

    MemcisiveError                     base of everything below
    ├── ConfigurationError             missing or invalid client settings
    ├── APIConnectionError             no response (network, DNS, TLS)
    │   └── APITimeoutError            no response in time
    ├── UnexpectedResponseError        a response the client can't read
    └── APIStatusError                 an error response (status_code, code, description, details)
        ├── BadRequestError            400, 413 and other 4xx without their own class
        │   └── ValidationError        422 invalid_request (details: what is wrong where)
        ├── AuthenticationError        401 (invalid_client: the API key; invalid_token)
        ├── PermissionDeniedError      403 insufficient_scope
        ├── NotFoundError              404
        ├── ConflictError              409
        │   └── IdempotencyConflictError  409 idempotency_conflict
        ├── RateLimitError             429 rate_limited (retry_after)
        ├── QuotaExceededError         429 quota_exceeded (retry_after, or None)
        └── ServerError                5xx
            └── ServiceUnavailableError   503

Every error that reached the server carries `request_id`, which also appears in the
server's logs.
"""

from __future__ import annotations

from typing import Any


class MemcisiveError(Exception):
    """Base class for every error the client raises."""


class ConfigurationError(MemcisiveError):
    """The client's settings are missing or invalid."""


class APIConnectionError(MemcisiveError):
    """The request got no response: the server is unreachable or the connection broke."""

    def __init__(self, message: str, *, request_id: str) -> None:
        super().__init__(f"{message} (request id {request_id})")
        self.request_id = request_id


class APITimeoutError(APIConnectionError):
    """The request got no response in time."""


class UnexpectedResponseError(MemcisiveError):
    """The server's response doesn't have the expected shape (e.g. from a proxy)."""

    def __init__(self, message: str, *, status_code: int, request_id: str) -> None:
        super().__init__(f"{message} (HTTP {status_code}, request id {request_id})")
        self.status_code = status_code
        self.request_id = request_id


class APIStatusError(MemcisiveError):
    """The server answered with an error status."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        description: str,
        details: Any = None,
        request_id: str,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"{code}: {description} (HTTP {status_code}, request id {request_id})")
        self.status_code = status_code
        self.code = code
        """Machine-readable error code, e.g. `invalid_token`."""
        self.description = description
        self.details = details
        """Extra structured information, if the server sent any."""
        self.request_id = request_id
        self.retry_after = retry_after
        """Seconds the server asked to wait before trying again (Retry-After), if any."""


class BadRequestError(APIStatusError):
    pass


class ValidationError(BadRequestError):
    """The request's fields are invalid; `details` lists each problem with its location."""


class AuthenticationError(APIStatusError):
    """invalid_client: the API key is invalid, revoked or disabled.
    invalid_token: the access token was refused even after getting a new one."""


class PermissionDeniedError(APIStatusError):
    """The API key lacks the scope this call needs (`details["required_scope"]`)."""


class NotFoundError(APIStatusError):
    pass


class ConflictError(APIStatusError):
    pass


class IdempotencyConflictError(ConflictError):
    """The idempotency key was used before for a different memory."""


class RateLimitError(APIStatusError):
    """Too many requests; retried automatically while `retry_after` is short."""


class QuotaExceededError(APIStatusError):
    """A quota of the API key is used up. Never retried: `retry_after` says when the
    monthly quota resets (None for the stored-memories quota)."""


class ServerError(APIStatusError):
    pass


class ServiceUnavailableError(ServerError):
    pass
