"""The client's behaviour without I/O: settings, requests, responses, errors, retries
and token lifetimes. The sync and async clients only add transport, so both behave
the same and this module is tested once.
"""

from __future__ import annotations

import json
import os
import platform
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Generic, Literal, TypeVar
from urllib.parse import quote

from memcisive_client import errors
from memcisive_client._version import __version__
from memcisive_client.models import (
    AddedMemory,
    Context,
    Memory,
    MemoryPage,
    SearchResults,
    Token,
)

T = TypeVar("T")

API_KEY_PREFIX = "memcisive_"
_API_KEY_PATTERN = re.compile(r"memcisive_[A-Za-z0-9_-]+")  # the prefix + URL-safe base64
ENV_API_KEY = "MEMCISIVE_API_KEY"
ENV_BASE_URL = "MEMCISIVE_BASE_URL"

DEFAULT_TIMEOUT = 30.0  # seconds to wait for a response (/context answers within ~15 s)
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_MAX_RETRIES = 3  # retries after the first attempt
MAX_RETRY_AFTER = 60.0  # a longer Retry-After raises at once instead of waiting
BACKOFF_BASE = 0.5  # seconds before the first retry, doubled for each one
BACKOFF_CAP = 8.0
BACKOFF_JITTER = 0.25  # waits are shortened by up to this fraction, at random
RETRY_STATUSES = frozenset({502, 503, 504})
REFRESH_MARGIN = 60.0  # get a new token this long before it expires (or 10% of its lifetime)

USER_AGENT = f"memcisive-client/{__version__} python/{platform.python_version()}"


# ---- settings ---------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    base_url: str
    scopes: tuple[str, ...] | None
    timeout: float
    connect_timeout: float
    max_retries: int


def resolve_settings(
    api_key: str | None,
    base_url: str | None,
    scopes: list[str] | tuple[str, ...] | str | None,
    timeout: float,
    connect_timeout: float,
    max_retries: int,
    environ: Mapping[str, str] = os.environ,
) -> Settings:
    """Arguments first, then MEMCISIVE_API_KEY / MEMCISIVE_BASE_URL; fail early and clearly."""
    api_key = api_key if api_key is not None else environ.get(ENV_API_KEY)
    if not api_key:
        raise errors.ConfigurationError(f"No API key: pass api_key= or set {ENV_API_KEY}.")
    api_key = api_key.strip()
    if not api_key.startswith(API_KEY_PREFIX):
        raise errors.ConfigurationError(
            f"The API key must start with {API_KEY_PREFIX!r}; create one with "
            "`memcisive create-client`. (Access tokens are obtained by the client itself.)"
        )
    if not _API_KEY_PATTERN.fullmatch(api_key):
        # Never echo the key: this message may end up in logs.
        raise errors.ConfigurationError(
            "The API key contains characters an API key never has (e.g. a space or a "
            "line break); check how it was copied."
        )

    base_url = base_url if base_url is not None else environ.get(ENV_BASE_URL)
    if not base_url:
        raise errors.ConfigurationError(
            f"No server address: pass base_url= or set {ENV_BASE_URL} "
            "(e.g. https://memcisive.example.com)."
        )
    base_url = base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise errors.ConfigurationError("base_url must start with https:// or http://.")
    if base_url.endswith("/v1"):
        raise errors.ConfigurationError(
            "base_url must not include /v1: the client adds the API version itself."
        )

    if isinstance(scopes, str):
        scopes = scopes.split()
    if scopes is not None:
        scopes = tuple(scopes)
        if not scopes:
            raise errors.ConfigurationError("scopes must not be empty; omit it for all scopes.")

    if timeout <= 0 or connect_timeout <= 0:
        raise errors.ConfigurationError("timeout and connect_timeout must be positive.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise errors.ConfigurationError("max_retries must be a whole number, 0 or more.")

    return Settings(api_key=api_key, base_url=base_url, scopes=scopes, timeout=timeout,
                    connect_timeout=connect_timeout, max_retries=max_retries)


# ---- calls ------------------------------------------------------------------------


@dataclass(frozen=True)
class Reply:
    """A response, independent of the HTTP library."""

    status: int
    headers: Mapping[str, str]  # names in lower case
    body: bytes
    request_id: str

    def json(self) -> Any:
        return json.loads(self.body)


@dataclass(frozen=True)
class Call(Generic[T]):
    """One API operation: the request to send, and how to read a successful reply."""

    method: str
    path: str
    parse: Callable[[Reply], T]
    params: dict[str, str] | None = None
    body: Any = None  # sent as JSON unless None
    headers: dict[str, str] = field(default_factory=dict)
    auth: Literal["token", "key"] = "token"  # access token, or the API key (token request)


def new_request_id() -> str:
    """One per call, kept across its retries, so the server's logs tie them together."""
    return uuid.uuid4().hex


def request_headers(call: Call[Any], credential: str, request_id: str) -> dict[str, str]:
    return {
        **call.headers,
        "Authorization": f"Bearer {credential}",
        "X-Request-ID": request_id,
        "Accept": "application/json",
    }


def _memory_path(memory_id: uuid.UUID | str) -> str:
    # Quoted, so an id can never point the request at another path.
    return "/v1/memories/" + quote(str(memory_id), safe="")


def _fields(**values: Any) -> dict[str, Any]:
    """Only the arguments given, so the server's defaults apply to the rest."""
    return {k: v for k, v in values.items() if v is not None}


def token_call(scopes: tuple[str, ...] | None) -> Call[Token]:
    return Call("POST", "/v1/auth/token", lambda r: Token.from_dict(r.json()),
                body={"scope": " ".join(scopes)} if scopes else None, auth="key")


def add_call(content: str, metadata: dict[str, Any] | None,
             idempotency_key: str | None) -> Call[AddedMemory]:
    def parse(reply: Reply) -> AddedMemory:
        memory = Memory.from_dict(reply.json())
        return AddedMemory(**vars(memory), created=reply.status == 201)

    # A key for every add, sent again on retries: a retry never stores the memory twice.
    key = idempotency_key if idempotency_key is not None else str(uuid.uuid4())
    return Call("POST", "/v1/memories", parse,
                body=_fields(content=content, metadata=metadata),
                headers={"Idempotency-Key": key})


def get_call(memory_id: uuid.UUID | str) -> Call[Memory]:
    return Call("GET", _memory_path(memory_id), lambda r: Memory.from_dict(r.json()))


def delete_call(memory_id: uuid.UUID | str) -> Call[None]:
    return Call("DELETE", _memory_path(memory_id), lambda r: None)


def list_call(limit: int | None, cursor: str | None,
              metadata: dict[str, Any] | None) -> Call[MemoryPage]:
    params = _fields(limit=None if limit is None else str(limit), cursor=cursor,
                     metadata=None if metadata is None else
                     json.dumps(metadata, separators=(",", ":"), ensure_ascii=False))
    return Call("GET", "/v1/memories", lambda r: MemoryPage.from_dict(r.json()),
                params=params or None)


def search_call(query: str, limit: int | None, metadata: dict[str, Any] | None,
                rerank: bool | None) -> Call[SearchResults]:
    return Call("POST", "/v1/memories/search", lambda r: SearchResults.from_dict(r.json()),
                body=_fields(query=query, limit=limit, metadata=metadata, rerank=rerank))


def context_call(query: str, max_tokens: int | None, limit: int | None,
                 metadata: dict[str, Any] | None, rerank: bool | None) -> Call[Context]:
    return Call("POST", "/v1/memories/context", lambda r: Context.from_dict(r.json()),
                body=_fields(query=query, max_tokens=max_tokens, limit=limit,
                             metadata=metadata, rerank=rerank))


# ---- replies and errors -----------------------------------------------------------


def parse_reply(call: Call[T], reply: Reply) -> T:
    """The call's result, or raise the error the reply stands for."""
    if not 200 <= reply.status < 300:
        raise error_from_reply(reply)
    try:
        return call.parse(reply)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise errors.UnexpectedResponseError(
            "The response does not look like a memcisive API response",
            status_code=reply.status, request_id=reply.request_id,
        ) from None


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds from a Retry-After header: a number of seconds, or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - (now or datetime.now(timezone.utc))).total_seconds()
    if seconds != seconds or seconds in (float("inf"), float("-inf")):  # NaN, infinity
        return None
    return max(0.0, seconds)


_CLASSES_BY_CODE: dict[str, type[errors.APIStatusError]] = {
    "idempotency_conflict": errors.IdempotencyConflictError,
    "rate_limited": errors.RateLimitError,
    "quota_exceeded": errors.QuotaExceededError,
}
_CLASSES_BY_STATUS: dict[int, type[errors.APIStatusError]] = {
    401: errors.AuthenticationError,
    403: errors.PermissionDeniedError,
    404: errors.NotFoundError,
    409: errors.ConflictError,
    422: errors.ValidationError,
    429: errors.RateLimitError,
    503: errors.ServiceUnavailableError,
}


def error_from_reply(reply: Reply) -> errors.APIStatusError:
    """The exception for an error response, also for bodies not in memcisive's format
    (e.g. a proxy's HTML page)."""
    code, description, details = "error", f"HTTP {reply.status}", None
    try:
        body = reply.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and isinstance(body.get("error"), str):
        code = body["error"]
        if isinstance(body.get("error_description"), str):
            description = body["error_description"]
        details = body.get("details")
    elif reply.status in _DEFAULT_CODES:
        code = _DEFAULT_CODES[reply.status]

    cls = _CLASSES_BY_CODE.get(code) or _CLASSES_BY_STATUS.get(reply.status)
    if cls is None:
        cls = errors.ServerError if reply.status >= 500 else errors.BadRequestError
    return cls(status_code=reply.status, code=code, description=description, details=details,
               request_id=reply.request_id,
               retry_after=parse_retry_after(reply.headers.get("retry-after")))


_DEFAULT_CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    422: "invalid_request",
    429: "rate_limited",
    500: "server_error",
    502: "bad_gateway",
    503: "service_unavailable",
    504: "gateway_timeout",
}


def connection_error(exc: Exception, request_id: str, timed_out: bool) -> errors.APIConnectionError:
    if timed_out:
        error: errors.APIConnectionError = errors.APITimeoutError(
            f"No response in time ({type(exc).__name__})", request_id=request_id)
    else:
        error = errors.APIConnectionError(
            f"Could not reach the server ({type(exc).__name__}: {exc})", request_id=request_id)
    error.__cause__ = exc
    return error


def unsendable_request(exc: Exception, request_id: str) -> errors.MemcisiveError:
    """The HTTP library refused to send the request (e.g. a line break in a header
    value). Not retried. Its message and the original exception are left out: they
    quote the header, which may be the API key."""
    return errors.MemcisiveError(
        f"The request could not be sent: a header value is invalid ({type(exc).__name__}, "
        f"request id {request_id}). Check the idempotency key and the API key."
    )


# ---- retries and tokens -----------------------------------------------------------


def should_refresh(call: Call[Any], error: errors.MemcisiveError) -> bool:
    """A refused access token (expired early, signing key rotated): get a new one and
    try once more. The token request itself is never refreshed."""
    return (call.auth == "token" and isinstance(error, errors.AuthenticationError)
            and error.code == "invalid_token")


def retry_wait(error: errors.MemcisiveError, attempt: int, max_retries: int,
               random: Callable[[], float]) -> float | None:
    """Seconds to wait before retrying after `attempt` retries so far, or None to raise.

    Retried: rate limits, 502/503/504, and no response. Every call is safe to repeat
    (adds carry their idempotency key). Never retried: quotas and other errors.
    """
    if attempt >= max_retries:
        return None
    if isinstance(error, errors.APIStatusError):
        retryable = (isinstance(error, errors.RateLimitError)
                     or error.status_code in RETRY_STATUSES)
        if not retryable:
            return None
        if error.retry_after is not None:
            return error.retry_after if error.retry_after <= MAX_RETRY_AFTER else None
    elif not isinstance(error, errors.APIConnectionError):
        return None
    wait = min(BACKOFF_CAP, BACKOFF_BASE * 2 ** attempt)
    return wait * (1 - BACKOFF_JITTER * random())


class TokenCache:
    """The current access token and when to replace it. The clients lock around
    refreshing, so concurrent calls get one new token, not one each."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._token: str | None = None
        self._refresh_at = 0.0

    def current(self) -> str | None:
        if self._token is not None and self._clock() < self._refresh_at:
            return self._token
        return None

    def store(self, token: Token, requested_at: float) -> None:
        """`requested_at`: the clock when the token was requested, so the time the
        request took counts against the token's lifetime."""
        margin = min(REFRESH_MARGIN, token.expires_in / 10)
        self._token = token.access_token
        self._refresh_at = requested_at + token.expires_in - margin

    def invalidate(self, token: str) -> None:
        """Forget `token` if it is still the current one (another call may have
        replaced it already)."""
        if self._token == token:
            self._token = None
