"""FastAPI dependencies for the two kinds of credential.

    require_api_key_client   API key (memcisive_…)  only on POST /v1/auth/token
    require_client           access token (JWT)  on every other protected endpoint

API keys are rejected on API endpoints: clients exchange them for tokens first.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from memcisive.auth.clients import KEY_PREFIX, Client, ClientStore, get_client_store, hash_key
from memcisive.auth.signing_keys import Keyring, get_keyring
from memcisive.auth.tokens import verify_token
from memcisive.config import token_strict_mode
from memcisive.errors import APIError

logger = logging.getLogger(__name__)

# auto_error=False so we return a consistent 401 (HTTPBearer's default is 403).
_api_key_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="APIKey",
    description="A memcisive API key (memcisive_…). Only accepted by POST /v1/auth/token.",
)
_token_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="AccessToken",
    description="An access token from POST /v1/auth/token.",
)


def _unauthorized(error: str, description: str, credential_presented: bool = True) -> APIError:
    # RFC 6750: include an error code in the challenge only when a credential was sent.
    challenge = f'Bearer error="{error}"' if credential_presented else "Bearer"
    return APIError(
        status.HTTP_401_UNAUTHORIZED,
        error,
        description,
        headers={"WWW-Authenticate": challenge},
    )


def _bearer_credential(credentials: HTTPAuthorizationCredentials | None, error: str) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized(error, "Missing bearer credentials.", credential_presented=False)
    return credentials.credentials


@dataclass(frozen=True)
class ApiKeyCaller:
    client: Client
    key_hash: str


def require_api_key_client(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_api_key_bearer),
    store: ClientStore = Depends(get_client_store),
) -> ApiKeyCaller:
    """For the token endpoint: the client owning a valid API key, or 401 invalid_client."""
    key = _bearer_credential(credentials, "invalid_client")
    client = store.authenticate(key) if key.startswith(KEY_PREFIX) else None
    if client is None:
        raise _unauthorized("invalid_client", "Invalid, revoked or disabled API key.")
    request.state.client_id = client.id  # for the access log line
    return ApiKeyCaller(client=client, key_hash=hash_key(key))


def require_client(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_token_bearer),
    keyring: Keyring = Depends(get_keyring),
    store: ClientStore = Depends(get_client_store),
) -> Client:
    """For API endpoints: the client a valid access token was issued to, or 401 invalid_token."""
    token = _bearer_credential(credentials, "invalid_token")
    if token.startswith(KEY_PREFIX):
        raise _unauthorized(
            "invalid_token",
            "API keys are not accepted here; exchange one at POST /v1/auth/token.",
        )

    verified = verify_token(keyring, token)
    if verified is None:
        raise _unauthorized("invalid_token", "Invalid or expired access token.")

    if token_strict_mode() and not store.key_still_valid(verified.client.id, verified.key_ref):
        logger.info("Rejected token %s: key or client revoked", verified.token_id)
        raise _unauthorized("invalid_token", "Access token has been revoked.")
    request.state.client_id = verified.client.id  # for the access log line
    return verified.client


def require_scope(scope: str) -> Callable[..., Client]:
    """Build a dependency that also requires the client to hold `scope` (else 403)."""

    def dependency(client: Client = Depends(require_client)) -> Client:
        if scope not in client.scopes:
            raise APIError(
                status.HTTP_403_FORBIDDEN,
                "insufficient_scope",
                f"This endpoint requires the {scope!r} scope.",
                details={"required_scope": scope},
                headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{scope}"'},
            )
        return client

    return dependency
