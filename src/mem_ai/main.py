"""The memai FastAPI application.

    GET  /health                   liveness check            (public, unversioned)
    GET  /.well-known/jwks.json    public signing keys       (public, unversioned)
    POST /v1/auth/token            API key -> access token
    POST /v1/addmemory             add a memory              (access token)

Versioned endpoints live under /v1, so the API can change in a /v2 without
breaking existing clients. /health and /.well-known stay at fixed, standard paths.
"""

from typing import Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI
from pydantic import BaseModel

from mem_ai import memories
from mem_ai.auth import (
    get_client_store,
    get_keyring,
    require_client,
    token_router,
    well_known_router,
)
from mem_ai.config import docs_enabled, get_auth_db, get_token_ttl, token_strict_mode
from mem_ai.errors import error_responses, install_error_handlers

API_PREFIX = "/v1"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


# Open endpoints: no auth required.
public_router = APIRouter(tags=["health"])


@public_router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check for nginx / uptime monitors."""
    return HealthResponse()


def create_app() -> FastAPI:
    show_docs = docs_enabled()
    app = FastAPI(
        title="mem-ai",
        version="1",
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
        openapi_url="/openapi.json" if show_docs else None,
    )
    install_error_handlers(app)

    # Protected endpoints: every route added here requires a valid access token.
    protected = APIRouter(dependencies=[Depends(require_client)])
    protected.include_router(memories.router)

    v1 = APIRouter(prefix=API_PREFIX, responses=error_responses(422))
    v1.include_router(token_router)
    v1.include_router(protected)

    app.include_router(public_router)
    app.include_router(well_known_router)
    app.include_router(v1)
    return app


app = create_app()


def check_auth_config() -> None:
    """Fail closed: raise unless tokens can be issued and verified."""
    get_keyring()  # signing key present and valid
    get_token_ttl()
    token_strict_mode()
    if not any(c.active for c in get_client_store().all()):
        raise RuntimeError(
            f"No active clients in {get_auth_db()}. "
            "Create one with: memai create-client <client-id>"
        )


def serve(host: str = "127.0.0.1", port: int = 8282) -> None:
    check_auth_config()
    uvicorn.run(app, host=host, port=port, log_level="info")
