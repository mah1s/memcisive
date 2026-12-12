"""Bearer-token authentication against per-client API keys."""

from collections.abc import Callable

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mem_ai.auth.clients import Client, ClientStore, get_client_store

# auto_error=False so we return a consistent 401 (HTTPBearer's default is 403).
_bearer = HTTPBearer(auto_error=False, description="Client API key as a bearer token")


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_client(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    store: ClientStore = Depends(get_client_store),
) -> Client:
    """FastAPI dependency: return the calling client, or reject with 401."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()
    client = store.authenticate(credentials.credentials)
    if client is None:
        raise _unauthorized()
    return client


def require_scope(scope: str) -> Callable[..., Client]:
    """Build a dependency that also requires the client to hold `scope` (else 403)."""

    def dependency(client: Client = Depends(require_client)) -> Client:
        if scope not in client.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing required scope: {scope}",
            )
        return client

    return dependency
