"""Logging for `memcisive serve` and `memcisive worker`: format, request ids, access lines.
(The request middleware here also records the HTTP metrics, see memcisive.metrics.)

Settings:
- MEMCISIVE_LOG_FORMAT: "json" (one JSON object per line, for log collectors) or
  "text" (for people). Default: text in development, json otherwise.
- MEMCISIVE_LOG_LEVEL: DEBUG, INFO (default), WARNING or ERROR.

Every request gets an id: the caller's X-Request-ID header if it is a short,
safe token (1-128 of A-Z a-z 0-9 . _ : -), otherwise a new one. It is returned
in the X-Request-ID response header and added to every log line written while
the request is handled, so one request's lines can be found together.

Each request is logged once, after it finishes (logger memcisive.access): method,
route template (e.g. /v1/memories/{memory_id}, never the actual id or query
string), status, duration and the calling client. Request and response bodies,
queries and memory text are never logged. /health and /ready are logged at
DEBUG, since health checks call them every few seconds.

`throttled()` limits a repeated warning (e.g. "Bedrock refused the key" on every
search) to one line per minute per kind, with a count of the ones left out.
"""

import json
import logging
import re
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from memcisive import config, metrics

REQUEST_ID_HEADER = "x-request-id"
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
QUIET_PATHS = frozenset({"/health", "/ready"})

request_id_var: ContextVar[str | None] = ContextVar("memcisive_request_id", default=None)
access_logger = logging.getLogger("memcisive.access")

# Attributes every LogRecord has; anything else was passed with `extra=` and is logged.
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message", "asctime", "request_id", "taskName",
    "color_message",  # uvicorn's copy of the message with terminal colours
}


# ---- formatting -----------------------------------------------------------------


def _install_record_factory() -> None:
    """Every log record gets `request_id` (None outside a request), whichever handler
    formats it. Installed once, on import."""
    previous = logging.getLogRecordFactory()
    if getattr(previous, "memcisive", False):
        return

    def factory(*args, **kwargs) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        record.request_id = request_id_var.get()
        return record

    factory.memcisive = True
    logging.setLogRecordFactory(factory)


_install_record_factory()


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time (UTC), level, logger, message, request_id when
    handling a request, fields passed with `extra=`, and error (traceback) if any."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if request_id := getattr(record, "request_id", None):
            entry["request_id"] = request_id
        entry |= {key: value for key, value in vars(record).items() if key not in _STANDARD}
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        if request_id := getattr(record, "request_id", None):
            line = line.replace(": ", f" [{request_id}]: ", 1)
        return line


def configure(log_format: str | None = None, level: str | None = None) -> None:
    """Send all logs to stderr in the configured format (replacing memcisive's earlier handler)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if (log_format or config.get_log_format()) == "json"
                         else TextFormatter())
    handler.memcisive = True  # replaced, not added to, when configured again
    root = logging.getLogger()
    remove_handlers()
    root.addHandler(handler)
    root.setLevel(level or config.get_log_level())
    # Libraries that would log every outgoing request; their failures surface as ours.
    for name in ("httpx", "httpx2", "httpcore", "anthropic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # uvicorn's own access log is replaced by memcisive.access.
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True


def remove_handlers() -> None:
    """Remove the handler configure() installed (tests, reconfiguring)."""
    root = logging.getLogger()
    for old in [h for h in root.handlers if getattr(h, "memcisive", False)]:
        root.removeHandler(old)


# ---- requests -------------------------------------------------------------------


def request_id_from(value: str | None) -> str:
    """The caller's request id if it is safe to log and echo, otherwise a new one."""
    if value and _VALID_REQUEST_ID.fullmatch(value):
        return value
    return uuid.uuid4().hex


def route_template(scope) -> str:
    """The matched route with the router prefixes it was included under, e.g.
    /v1/memories/{memory_id}; "unmatched" if no route matched. The route only knows
    its path within its router, so the prefix is taken from the request path (memcisive's
    prefixes are fixed strings, and no path parameter contains a slash)."""
    relative = getattr(scope.get("route"), "path", None)
    if not relative:
        return "unmatched"
    depth = relative.rstrip("/").count("/")  # segments the route itself matched
    if not depth:  # the route is its router's root
        return scope["path"]
    segments = scope["path"].rstrip("/").split("/")
    return "/".join(segments[:-depth]) + relative


class RequestLogMiddleware:
    """ASGI middleware: request id (header + log context) and one access line per request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = next((v.decode("latin-1") for k, v in scope.get("headers", [])
                         if k == REQUEST_ID_HEADER.encode()), None)
        request_id = request_id_from(incoming)
        request_id_var.set(request_id)  # this request's task only
        started = time.perf_counter()
        status = 500
        metrics.http_in_progress.inc()

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [(k, v) for k, v in message.get("headers", [])
                           if k.lower() != REQUEST_ID_HEADER.encode()]
                headers.append((REQUEST_ID_HEADER.encode(), request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            metrics.http_in_progress.dec()
            self._log(scope, status, time.perf_counter() - started)

    @staticmethod
    def _log(scope, status: int, seconds: float) -> None:
        route = route_template(scope)
        metrics.observe_request(scope["method"], route, status, seconds)
        client_id = (scope.get("state") or {}).get("client_id")
        client_ip = (scope.get("client") or (None,))[0]  # the caller's, behind a trusted proxy
        level = logging.DEBUG if scope["path"] in QUIET_PATHS else logging.INFO
        access_logger.log(
            level, "%s %s %d %.1f ms", scope["method"], route, status, seconds * 1000,
            extra={"method": scope["method"], "route": route, "status": status,
                   "duration_ms": round(seconds * 1000, 1), "client_id": client_id,
                   "client_ip": client_ip},
        )


# ---- repeated warnings ------------------------------------------------------------


THROTTLE_SECONDS = 60.0
_throttle_lock = threading.Lock()
_throttled: dict[str, tuple[float, int]] = {}  # kind -> (last logged, left out since)


def throttled(logger: logging.Logger, level: int, kind: str, message: str, *args) -> None:
    """Log `message` unless a message of the same `kind` was logged in the last
    THROTTLE_SECONDS; the next one logged says how many were left out."""
    now = time.monotonic()
    with _throttle_lock:
        last, skipped = _throttled.get(kind, (None, 0))
        if last is not None and now - last < THROTTLE_SECONDS:
            _throttled[kind] = (last, skipped + 1)
            return
        _throttled[kind] = (now, 0)
    if skipped:
        message += f" ({skipped} more like this in the last {THROTTLE_SECONDS:.0f} s)"
    logger.log(level, message, *args)


def reset_throttle() -> None:
    """Forget throttled kinds (tests)."""
    with _throttle_lock:
        _throttled.clear()
