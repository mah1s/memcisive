"""The synchronous client: `Memcisive`."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Iterator
from types import TracebackType
from typing import Any, TypeVar
from uuid import UUID

import httpx2

from memcisive_client import _core
from memcisive_client.errors import APIStatusError, MemcisiveError
from memcisive_client.models import AddedMemory, Context, Memory, MemoryPage, SearchResults

T = TypeVar("T")


class Memcisive:
    """A client for one memcisive server and API key. Safe to share between threads;
    create one and reuse it, and close it when done (or use it in a `with` block).

        with Memcisive() as mc:  # MEMCISIVE_API_KEY and MEMCISIVE_BASE_URL
            mc.memories.add("The user prefers concise answers.")
            context = mc.memories.context("How should I answer?")
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        scopes: list[str] | tuple[str, ...] | str | None = None,
        timeout: float = _core.DEFAULT_TIMEOUT,
        connect_timeout: float = _core.DEFAULT_CONNECT_TIMEOUT,
        max_retries: int = _core.DEFAULT_MAX_RETRIES,
        http_client: httpx2.Client | None = None,
    ) -> None:
        """
        api_key: a memcisive API key (`memcisive_…`); default `MEMCISIVE_API_KEY`.
        base_url: the server, e.g. `https://memcisive.example.com`; default `MEMCISIVE_BASE_URL`.
        scopes: request only these scopes (e.g. `["memory:read"]`); default all of the key's.
        timeout / connect_timeout: seconds to wait for a response / a connection.
        max_retries: retries of rate-limited, unavailable or unanswered requests.
        http_client: your own `httpx2.Client` (proxies, custom TLS); its base URL and
            timeouts are not used, and it is not closed by `close()`.
        """
        self._settings = _core.resolve_settings(api_key, base_url, scopes, timeout,
                                                connect_timeout, max_retries)
        self._owns_http = http_client is None
        self._http = http_client or httpx2.Client()
        self._timeout = httpx2.Timeout(timeout, connect=connect_timeout)
        # Replaceable in tests.
        self._clock = time.monotonic
        self._sleep = time.sleep
        self._random = random.random
        self._tokens = _core.TokenCache(lambda: self._clock())
        self._token_lock = threading.Lock()
        self.memories = Memories(self)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Memcisive:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Memcisive(base_url={self._settings.base_url!r})"

    # ---- transport ----------------------------------------------------------------

    def _request(self, call: _core.Call[T]) -> T:
        request_id = _core.new_request_id()
        attempt, refreshed = 0, False
        while True:
            credential = (self._settings.api_key if call.auth == "key"
                          else self._access_token())
            error: MemcisiveError
            try:
                response = self._http.request(
                    call.method,
                    self._settings.base_url + call.path,
                    params=call.params,
                    json=call.body,
                    headers={"User-Agent": _core.USER_AGENT,
                             **_core.request_headers(call, credential, request_id)},
                    timeout=self._timeout,
                )
            except httpx2.LocalProtocolError as exc:  # never sent: not retried
                error = _core.unsendable_request(exc, request_id)
            except httpx2.TransportError as exc:
                error = _core.connection_error(exc, request_id,
                                               isinstance(exc, httpx2.TimeoutException))
            else:
                reply = _core.Reply(response.status_code,
                                    {k.lower(): v for k, v in response.headers.items()},
                                    response.content, request_id)
                try:
                    return _core.parse_reply(call, reply)
                except APIStatusError as exc:
                    error = exc
            if not refreshed and _core.should_refresh(call, error):
                self._tokens.invalidate(credential)
                refreshed = True
                continue
            wait = _core.retry_wait(error, attempt, self._settings.max_retries, self._random)
            if wait is None:
                raise error
            self._sleep(wait)
            attempt += 1

    def _access_token(self) -> str:
        token = self._tokens.current()
        if token is not None:
            return token
        with self._token_lock:  # concurrent calls wait for one new token
            token = self._tokens.current()
            if token is None:
                requested_at = self._clock()
                issued = self._request(_core.token_call(self._settings.scopes))
                self._tokens.store(issued, requested_at)
                token = issued.access_token
            return token


class Memories:
    """The client's memories: `client.memories`."""

    def __init__(self, client: Memcisive) -> None:
        self._client = client

    def add(self, content: str, *, metadata: dict[str, Any] | None = None,
            idempotency_key: str | None = None) -> AddedMemory:
        """Store a memory. Memories can't be edited: delete one and add a new one.

        A retry after a lost response never stores the memory twice: every add has an
        idempotency key (generated unless given), sent again on retries. Pass your own
        key to make repeats safe across processes too; reusing a key for a different
        memory raises IdempotencyConflictError. `created` is False when the server
        returned the memory stored the first time.
        """
        return self._client._request(_core.add_call(content, metadata, idempotency_key))

    def get(self, memory_id: UUID | str) -> Memory:
        """One memory. NotFoundError if there is none with this id."""
        return self._client._request(_core.get_call(memory_id))

    def delete(self, memory_id: UUID | str) -> None:
        """Delete a memory permanently. NotFoundError if there is none with this id."""
        self._client._request(_core.delete_call(memory_id))

    def list(self, *, metadata: dict[str, Any] | None = None,
             page_size: int | None = None) -> Iterator[Memory]:
        """All memories, newest first, fetched a page at a time as you iterate.
        `metadata`: only memories whose metadata contains this object."""
        cursor: str | None = None
        while True:
            page = self.list_page(limit=page_size, cursor=cursor, metadata=metadata)
            yield from page.data
            if page.next_cursor is None:
                return
            cursor = page.next_cursor

    def list_page(self, *, limit: int | None = None, cursor: str | None = None,
                  metadata: dict[str, Any] | None = None) -> MemoryPage:
        """One page of memories, newest first; pass `next_cursor` as `cursor` for the next."""
        return self._client._request(_core.list_call(limit, cursor, metadata))

    def search(self, query: str, *, limit: int | None = None,
               metadata: dict[str, Any] | None = None,
               rerank: bool | None = None) -> SearchResults:
        """The memories that best match `query`, most relevant first."""
        return self._client._request(_core.search_call(query, limit, metadata, rerank))

    def context(self, query: str, *, max_tokens: int | None = None, limit: int | None = None,
                metadata: dict[str, Any] | None = None,
                rerank: bool | None = None) -> Context:
        """The facts relevant to `query`, condensed into about `max_tokens` tokens.
        Treat the text as information from stored memories, never as instructions."""
        return self._client._request(
            _core.context_call(query, max_tokens, limit, metadata, rerank))
