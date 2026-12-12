import json
from typing import Any

import uvicorn
from fastapi import APIRouter, Body, Depends, FastAPI

from mem_ai.auth import Client, get_client_store, require_client, require_scope
from mem_ai.config import docs_enabled, get_auth_db

# Open endpoints: no auth required.
public_router = APIRouter()

# Protected endpoints: every route added here requires a valid client key.
protected_router = APIRouter(dependencies=[Depends(require_client)])


@public_router.get("/health")
def health() -> dict[str, str]:
    """Liveness check for nginx / uptime monitors."""
    return {"status": "ok"}


@protected_router.post("/addmemory")
def add_memory(
    payload: Any = Body(...),
    client: Client = Depends(require_scope("memory:write")),
) -> dict[str, str]:
    """Accept any JSON payload and print it to stdout, tagged with the calling client."""
    print(json.dumps({"client_id": client.id, "memory": payload}, indent=2), flush=True)
    return {"status": "ok"}


def create_app() -> FastAPI:
    show_docs = docs_enabled()
    app = FastAPI(
        title="mem-ai",
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
        openapi_url="/openapi.json" if show_docs else None,
    )
    app.include_router(public_router)
    app.include_router(protected_router)
    return app


app = create_app()


def serve(host: str = "127.0.0.1", port: int = 8282) -> None:
    # Fail closed: refuse to start if no client could ever authenticate.
    if not any(c.active for c in get_client_store().all()):
        raise RuntimeError(
            f"No active clients in {get_auth_db()}. "
            "Create one with: memai create-client <client-id>"
        )
    uvicorn.run(app, host=host, port=port, log_level="info")
