"""The asynchronous client: `AsyncMemcisive`. Same surface and behaviour as
`Memcisive` (both run on `_core`); only the transport differs."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator
from types import TracebackType
from typing import Any, TypeVar
from uuid import UUID

import httpx2

from memcisive_client import _core
from memcisive_client.errors import APIStatusError, MemcisiveError
from memcisive_client.models import AddedMemory, Context, Memory, MemoryPage, SearchResults

T = TypeVar("T")


class AsyncMemcisive:
    """An asyncio client for one memcisive server and API key. Create one and reuse
    it, and close it when done (or use it in an `async with` block).

        async with AsyncMemcisive() as mc:  # MEMCISIVE_API_KEY and MEMCISIVE_BASE_URL
            await mc.memories.add("The user prefers concise answers.")
            context = await mc.memories.context("How should I answer?")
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
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Arguments as for `Memcisive`; `http_client` is an `httpx2.AsyncClient`."""
        self._settings = _core.resolve_settings(api_key, base_url, scopes, timeout,
                                                connect_timeout, max_retries)
        self._owns_http = http_client is None
        self._http = http_client or httpx2.AsyncClient()
        self._timeout = httpx2.Timeout(timeout, connect=connect_timeout)
        # Replaceable in tests.
        self._clock = time.monotonic
        self._sleep = asyncio.sleep
        self._random = random.random
        self._tokens = _core.TokenCache(lambda: self._clock())
        self._token_lock = asyncio.Lock()
        self.memories = AsyncMemories(self)

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncMemcisive:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                        tb: TracebackType | None) -> None:
        await self.close()

    def __repr__(self) -> str:
        return f"AsyncMemcisive(base_url={self._settings.base_url!r})"

    # ---- transport ----------------------------------------------------------------

    async def _request(self, call: _core.Call[T]) -> T:
        request_id = _core.new_request_id()
        attempt, refreshed = 0, False
        while True:
            credential = (self._settings.api_key if call.auth == "key"
                          else await self._access_token())
            error: MemcisiveError
            try:
                response = await self._http.request(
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
            await self._sleep(wait)
            attempt += 1

    async def _access_token(self) -> str:
        token = self._tokens.current()
        if token is not None:
            return token
        async with self._token_lock:  # concurrent calls wait for one new token
            token = self._tokens.current()
            if token is None:
                requested_at = self._clock()
                issued = await self._request(_core.token_call(self._settings.scopes))
                self._tokens.store(issued, requested_at)
                token = issued.access_token
            return token


class AsyncMemories:
    """The client's memories: `client.memories`. See `Memories` for details."""

    def __init__(self, client: AsyncMemcisive) -> None:
        self._client = client

    async def add(self, content: str, *, metadata: dict[str, Any] | None = None,
                  idempotency_key: str | None = None) -> AddedMemory:
        """Store a memory; retries never store it twice (see `Memories.add`)."""
        return await self._client._request(_core.add_call(content, metadata, idempotency_key))

    async def get(self, memory_id: UUID | str) -> Memory:
        return await self._client._request(_core.get_call(memory_id))

    async def delete(self, memory_id: UUID | str) -> None:
        await self._client._request(_core.delete_call(memory_id))

    async def list(self, *, metadata: dict[str, Any] | None = None,
                   page_size: int | None = None) -> AsyncIterator[Memory]:
        """All memories, newest first: `async for memory in client.memories.list():`."""
        cursor: str | None = None
        while True:
            page = await self.list_page(limit=page_size, cursor=cursor, metadata=metadata)
            for memory in page.data:
                yield memory
            if page.next_cursor is None:
                return
            cursor = page.next_cursor

    async def list_page(self, *, limit: int | None = None, cursor: str | None = None,
                        metadata: dict[str, Any] | None = None) -> MemoryPage:
        return await self._client._request(_core.list_call(limit, cursor, metadata))

    async def search(self, query: str, *, limit: int | None = None,
                     metadata: dict[str, Any] | None = None,
                     rerank: bool | None = None) -> SearchResults:
        return await self._client._request(_core.search_call(query, limit, metadata, rerank))

    async def context(self, query: str, *, max_tokens: int | None = None,
                      limit: int | None = None, metadata: dict[str, Any] | None = None,
                      rerank: bool | None = None) -> Context:
        """Treat the text as information from stored memories, never as instructions."""
        return await self._client._request(
            _core.context_call(query, max_tokens, limit, metadata, rerank))
