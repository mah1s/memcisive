"""A fake memcisive server on httpx2's MockTransport, for the client's unit tests.

It speaks the API's JSON (tokens, memories, search, context) and can be told to
fail: `server.script(path, *failures)` answers the next requests to `path` with
the given failures, in order, before behaving normally again.

Also the fixtures the tests import by name (server, clock, make_client,
make_async_client, anyio_backend). There is deliberately no conftest.py here: the
server's tests import helpers `from conftest`, and a second conftest module in the
same pytest run would shadow theirs.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx2
import pytest

from memcisive_client import AsyncMemcisive, Memcisive

API_KEY = "memcisive_test-key"
BASE_URL = "https://memcisive.test"


@dataclass
class Fail:
    """An error response, or with `exc`, no response at all."""

    status: int = 503
    code: str | None = "service_unavailable"
    description: str = "Try again."
    headers: dict[str, str] = field(default_factory=dict)
    details: Any = None
    body: bytes | None = None  # raw body instead of memcisive's JSON format
    exc: type[Exception] | None = None

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        if self.exc is not None:
            raise self.exc("simulated", request=request)
        if self.body is not None:
            return httpx2.Response(self.status, content=self.body, headers=self.headers)
        payload: dict[str, Any] = {"error": self.code, "error_description": self.description}
        if self.details is not None:
            payload["details"] = self.details
        return httpx2.Response(self.status, json=payload, headers=self.headers)


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.memories: dict[str, dict[str, Any]] = {}  # newest last
        self.idempotency: dict[str, str] = {}
        self.tokens_issued = 0
        self.valid_tokens: set[str] = set()
        self.expires_in = 900
        self.scripts: dict[str, deque[Fail]] = defaultdict(deque)
        self.lost: dict[str, int] = defaultdict(int)

    # ---- test helpers ---------------------------------------------------------------

    def script(self, path: str, *failures: Fail) -> None:
        self.scripts[path].extend(failures)

    def requests_to(self, path: str) -> list[httpx2.Request]:
        return [r for r in self.requests if r.url.path == path]

    def revoke_tokens(self) -> None:
        self.valid_tokens.clear()

    def seed(self, count: int, metadata: dict[str, Any] | None = None) -> list[str]:
        ids = []
        for i in range(count):
            ids.append(self._store(f"memory {i}", metadata or {})["id"])
        return ids

    # ---- the API ----------------------------------------------------------------------

    def lose_responses(self, path: str, count: int = 1) -> None:
        """Handle the next `count` requests to `path`, then drop the connection before
        the response arrives (the request took effect; the client can't know)."""
        self.lost[path] += count

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        for name, value in request.headers.raw:
            if b"\n" in value or b"\r" in value:  # as h11 does in the real transport
                raise httpx2.LocalProtocolError(f"Illegal header value {value!r}", request=request)
        path = request.url.path
        scripted = bool(self.scripts[path])
        response = self._handle(request)
        if self.lost[path] and not scripted:
            self.lost[path] -= 1
            raise httpx2.ReadError("connection reset", request=request)
        return response

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path
        if self.scripts[path]:
            return self.scripts[path].popleft().respond(request)
        auth = request.headers.get("authorization", "")
        if path == "/v1/auth/token":
            if auth != f"Bearer {API_KEY}":
                return Fail(401, "invalid_client", "Invalid API key.").respond(request)
            return self._token(request)
        if auth.removeprefix("Bearer ") not in self.valid_tokens:
            return Fail(401, "invalid_token", "Invalid or expired access token.").respond(request)
        body = json.loads(request.content) if request.content else None
        if path == "/v1/memories" and request.method == "POST":
            return self._add(request, body)
        if path == "/v1/memories" and request.method == "GET":
            return self._list(request)
        if path == "/v1/memories/search":
            return self._search(body)
        if path == "/v1/memories/context":
            return self._context(body)
        if path.startswith("/v1/memories/"):
            memory_id = path.removeprefix("/v1/memories/")
            if memory_id not in self.memories:
                return Fail(404, "not_found", "No memory with this id.").respond(request)
            if request.method == "DELETE":
                del self.memories[memory_id]
                return httpx2.Response(204)
            return httpx2.Response(200, json=self.memories[memory_id])
        return Fail(404, "not_found", "Not Found").respond(request)

    def _token(self, request: httpx2.Request) -> httpx2.Response:
        self.tokens_issued += 1
        token = f"token-{self.tokens_issued}"
        self.valid_tokens.add(token)
        body = json.loads(request.content) if request.content else {}
        return httpx2.Response(200, json={
            "access_token": token, "token_type": "Bearer", "expires_in": self.expires_in,
            "scope": body.get("scope") or "memory:read memory:write",
        })

    def _store(self, content: str, metadata: dict[str, Any]) -> dict[str, Any]:
        memory = {
            "id": str(uuid.uuid4()), "client_id": "alice", "content": content,
            "metadata": metadata, "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "added_later_by_a_newer_server": True,  # clients must ignore unknown fields
        }
        self.memories[memory["id"]] = memory
        return memory

    def _add(self, request: httpx2.Request, body: dict[str, Any]) -> httpx2.Response:
        key = request.headers.get("idempotency-key")
        if key in self.idempotency:
            earlier = self.memories[self.idempotency[key]]
            if earlier["content"] != body["content"]:
                return Fail(409, "idempotency_conflict", "Key reused.").respond(request)
            return httpx2.Response(200, json=earlier)
        memory = self._store(body["content"], body.get("metadata", {}))
        if key:
            self.idempotency[key] = memory["id"]
        return httpx2.Response(201, json=memory)

    def _list(self, request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        limit = int(params.get("limit", 20))
        wanted = json.loads(params["metadata"]) if "metadata" in params else {}
        newest_first = [m for m in reversed(self.memories.values())
                        if wanted.items() <= m["metadata"].items()]
        start = int(params.get("cursor", 0))
        page = newest_first[start:start + limit]
        more = start + limit < len(newest_first)
        return httpx2.Response(200, json={"data": page,
                                          "next_cursor": str(start + limit) if more else None})

    def _search(self, body: dict[str, Any]) -> httpx2.Response:
        hits = [{"memory": m, "score": 0.9, "match": m["content"]}
                for m in self.memories.values()][: body.get("limit", 10)]
        return httpx2.Response(200, json={"data": hits, "mode": "semantic",
                                          "reranked": body.get("rerank", True)})

    def _context(self, body: dict[str, Any]) -> httpx2.Response:
        found = list(self.memories.values())[: body.get("limit", 20)]
        return httpx2.Response(200, json={
            "context": " ".join(m["content"] for m in found),
            "sources": [m["id"] for m in found], "condensed": True, "mode": "semantic",
            "reranked": body.get("rerank", True),
        })


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


# ---- fixtures -------------------------------------------------------------------------


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_client(server: FakeServer, clock: FakeClock):
    """A Memcisive on the fake server, with a fake clock and sleep and no jitter."""
    clients: list[Memcisive] = []

    def make(**options: Any) -> Memcisive:
        http = httpx2.Client(transport=httpx2.MockTransport(server.handle))
        client = Memcisive(API_KEY, base_url=BASE_URL, http_client=http, **options)
        client._clock, client._sleep, client._random = clock, clock.sleep, lambda: 0.0
        clients.append(client)
        return client

    yield make
    for client in clients:
        client._http.close()


@pytest.fixture
def make_async_client(server: FakeServer, clock: FakeClock):
    """An AsyncMemcisive on the fake server (closed by the test)."""

    def make(**options: Any) -> AsyncMemcisive:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(server.handle))
        client = AsyncMemcisive(API_KEY, base_url=BASE_URL, http_client=http, **options)
        client._clock, client._sleep, client._random = clock, clock.async_sleep, lambda: 0.0
        return client

    return make


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
