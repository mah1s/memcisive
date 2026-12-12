"""FastAPI dependencies for the two kinds of credential.

    require_api_key_client   API key (memai_…)  only on POST /auth/token
    require_client           access token (JWT)  on every other protected endpoint

API keys are rejected on API endpoints: clients exchange them for tokens first.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mem_ai.auth.clients import KEY_PREFIX, Client, ClientStore, get_client_store, hash_key
from mem_ai.auth.signing_keys import Keyring, get_keyring
from mem_ai.auth.tokens import verify_token
from mem_ai.config import token_strict_mode

logger = logging.getLogger(__name__)

# auto_error=False so we return a consistent 401 (HTTPBearer's default is 403).
_api_key_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="APIKey",
    description="A memai API key (memai_…). Only accepted by POST /auth/token.",
)
_token_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="AccessToken",
    description="An access token from POST /auth/token.",
)


def _unauthorized(detail: str, token_presented: bool = True) -> HTTPException:
    # RFC 6750: include an error code only when a credential was actually sent.
    challenge = 'Bearer error="invalid_token"' if token_presented else "Bearer"
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": challenge},
    )


def _bearer_token(credentials: HTTPAuthorizationCredentials | None) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Missing bearer credentials", token_presented=False)
    return credentials.credentials


@dataclass(frozen=True)
class ApiKeyCaller:
    client: Client
    key_hash: str


def require_api_key_client(
    credentials: HTTPAuthorizationCredentials | None = Depends(_api_key_bearer),
    store: ClientStore = Depends(get_client_store),
) -> ApiKeyCaller:
    """For POST /auth/token: the client owning a valid API key, or 401."""
    key = _bearer_token(credentials)
    client = store.authenticate(key) if key.startswith(KEY_PREFIX) else None
    if client is None:
        raise _unauthorized("Invalid API key")
    return ApiKeyCaller(client=client, key_hash=hash_key(key))


def require_client(
    credentials: HTTPAuthorizationCredentials | None = Depends(_token_bearer),
    keyring: Keyring = Depends(get_keyring),
    store: ClientStore = Depends(get_client_store),
) -> Client:
    """For API endpoints: the client a valid access token was issued to, or 401."""
    token = _bearer_token(credentials)
    if token.startswith(KEY_PREFIX):
        raise _unauthorized("API keys are not accepted here; exchange one at POST /auth/token")

    verified = verify_token(keyring, token)
    if verified is None:
        raise _unauthorized("Invalid or expired access token")

    if token_strict_mode() and not store.key_still_valid(verified.client.id, verified.key_ref):
        logger.info("Rejected token %s: key or client revoked", verified.token_id)
        raise _unauthorized("Access token has been revoked")
    return verified.client


def require_scope(scope: str) -> Callable[..., Client]:
    """Build a dependency that also requires the client to hold `scope` (else 403)."""

    def dependency(client: Client = Depends(require_client)) -> Client:
        if scope not in client.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing required scope: {scope}",
                headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{scope}"'},
            )
        return client

    return dependency
