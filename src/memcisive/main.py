"""The memcisive FastAPI application.

    GET  /health                   liveness: the process is up      (public, unversioned)
    GET  /ready                    readiness: the database is usable (public, unversioned)
    GET  /.well-known/jwks.json    public signing keys              (public, unversioned)
    POST   /v1/auth/token          API key -> access token
    POST   /v1/memories            add a memory                     (access token)
    GET    /v1/memories            list memories                    (access token)
    GET    /v1/memories/{id}       get a memory                     (access token)
    DELETE /v1/memories/{id}       delete a memory                  (access token)
    POST   /v1/memories/search     search memories                  (access token)
    POST   /v1/memories/context    condensed context for a query    (access token)

Versioned endpoints live under /v1, so the API can change in a /v2 without
breaking existing clients. /health, /ready and /.well-known stay at fixed paths.
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI
from pydantic import BaseModel

from memcisive import db, logs, metrics, server
from memcisive.auth import (
    get_client_store,
    get_keyring,
    require_client,
    token_router,
    well_known_router,
)
from memcisive.config import (
    docs_enabled,
    get_context_rate_limit,
    get_rate_limit,
    get_forwarded_allow_ips,
    get_rerank_model,
    get_server_threads,
    get_token_ttl,
    token_strict_mode,
)
from memcisive.errors import APIError, error_responses, install_error_handlers
from memcisive.limits import enforce_rate_limit
from memcisive.logs import RequestLogMiddleware, throttled
from memcisive.memories.query import check_query_embedding, close_query_embedders
from memcisive.memories.routes import router as memories_router
from memcisive.llm import check_llm_settings, close_process_llms
from memcisive.rerank import close_process_rerankers

logger = logging.getLogger(__name__)

API_PREFIX = "/v1"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"


# Open endpoints: no auth required.
public_router = APIRouter(tags=["health"])


@public_router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness: the process is running. Does not touch the database, so a
    database outage doesn't make orchestrators restart healthy processes."""
    return HealthResponse()


@public_router.get("/ready", response_model=ReadyResponse, responses=error_responses(503))
def ready() -> ReadyResponse:
    """Readiness: this instance can serve requests (database reachable).
    Load balancers should route traffic only to instances returning 200."""
    try:
        db.ping()
    except Exception as exc:  # any failure means "not ready"
        throttled(logger, logging.WARNING, "readiness", "Readiness check failed: %s", exc)
        raise APIError(503, "service_unavailable", "Database is not reachable.") from None
    return ReadyResponse()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    server.set_thread_limit()
    yield
    # After uvicorn's graceful shutdown: requests in progress have finished.
    close_query_embedders()
    close_process_rerankers()
    close_process_llms()
    db.close_pools()


def create_app() -> FastAPI:
    show_docs = docs_enabled()
    app = FastAPI(
        title="memcisive",
        version="1",
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
        openapi_url="/openapi.json" if show_docs else None,
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.add_middleware(server.BodySizeLimitMiddleware)  # 413 before parsing
    app.add_middleware(RequestLogMiddleware)  # outermost: request ids and access lines

    # Protected endpoints: every route added here requires a valid access token.
    protected = APIRouter(dependencies=[Depends(require_client), Depends(enforce_rate_limit)],
                          responses=error_responses(429))
    protected.include_router(memories_router)

    v1 = APIRouter(prefix=API_PREFIX, responses=error_responses(422))
    v1.include_router(token_router)
    v1.include_router(protected)

    app.include_router(public_router)
    app.include_router(well_known_router)
    app.include_router(v1)
    return app


app = create_app()


def check_startup() -> None:
    """Fail closed: raise unless the database is ready and tokens can be signed.
    Having no active client yet is only a warning."""
    get_keyring()  # signing key present and valid
    get_token_ttl()
    token_strict_mode()
    get_rate_limit()  # rate-limit settings are valid
    get_context_rate_limit()
    get_server_threads()  # server settings are valid
    get_forwarded_allow_ips()
    db.check_schema()  # reachable and fully migrated
    db.check_role()  # row-level security applies to the role memcisive connects as
    check_query_embedding()  # Bedrock settings for embedding search queries
    get_rerank_model()  # and for reranking (same key)
    check_llm_settings()  # Anthropic API settings for condensing
    if not any(c.active for c in get_client_store().all()):
        # Not fatal: the server is usable as soon as a client is created, without a
        # restart (e.g. `docker compose run --rm api create-client ID` after first start).
        logger.warning(
            "No active clients yet: every token request will fail until one is created "
            "with: memcisive create-client <client-id>"
        )


def serve(host: str = "127.0.0.1", port: int = 8282) -> None:
    logs.configure()  # first, so startup problems are logged in the configured format
    check_startup()
    metrics.start("serve")  # if MEMCISIVE_METRICS_PORT is set
    uvicorn.Server(server.server_config(app, host, port)).run()
