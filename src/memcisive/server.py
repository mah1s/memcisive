"""How `memcisive serve` runs: request body limit, thread pool, uvicorn settings.

- Bodies over MAX_BODY_BYTES are refused with 413 payload_too_large before they
  are parsed: at once when Content-Length says so, else as soon as the bytes read
  pass the limit.
- Endpoints are synchronous and run in AnyIO's thread pool; MEMCISIVE_SERVER_THREADS
  sets its size, i.e. how many requests one process handles at the same time.
  Requests beyond it wait for a thread. Database connections are taken only for
  each query (never across a Bedrock or LLM call), so the pool can be smaller.
- Behind a reverse proxy, X-Forwarded-For / -Proto are trusted only from
  MEMCISIVE_FORWARDED_ALLOW_IPS, so access lines show the caller's address.
- On SIGTERM, uvicorn stops accepting connections and lets requests in progress
  finish for up to SHUTDOWN_SECONDS (longer than /context's deadline), then
  closes the database pools.
"""

import anyio.to_thread
import uvicorn

from memcisive import config
from memcisive.errors import APIError, error_response

MAX_BODY_BYTES = 2 * 1024 * 1024  # 100,000 characters JSON-escaped (\uXXXX) + metadata
SHUTDOWN_SECONDS = 20  # > CONTEXT_DEADLINE_SECONDS (15)
# Longer than a proxy's idle upstream connections (nginx: 60 s), so the proxy never
# reuses a connection the server is closing.
KEEP_ALIVE_SECONDS = 75

_TOO_LARGE = f"The request body is larger than {MAX_BODY_BYTES // (1024 * 1024)} MiB."


class BodySizeLimitMiddleware:
    """ASGI middleware: 413 for request bodies over `max_bytes`."""

    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = next((v for k, v in scope.get("headers", []) if k == b"content-length"), None)
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            response = error_response(413, "payload_too_large", _TOO_LARGE,
                                      details={"max_bytes": self.max_bytes})
            return await response(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:  # no or a false Content-Length
                    raise APIError(413, "payload_too_large", _TOO_LARGE,
                                   details={"max_bytes": self.max_bytes})
            return message

        await self.app(scope, limited_receive, send)


def set_thread_limit() -> int:
    """Size the thread pool sync endpoints run in (call inside the event loop)."""
    threads = config.get_server_threads()
    anyio.to_thread.current_default_thread_limiter().total_tokens = threads
    return threads


def server_config(app, host: str, port: int) -> uvicorn.Config:
    return uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,  # uvicorn's loggers go to memcisive's handler
        access_log=False,  # replaced by memcisive.access
        proxy_headers=True,
        forwarded_allow_ips=config.get_forwarded_allow_ips(),
        server_header=False,  # no "server: uvicorn"
        timeout_graceful_shutdown=SHUTDOWN_SECONDS,
        timeout_keep_alive=KEEP_ALIVE_SECONDS,
    )
