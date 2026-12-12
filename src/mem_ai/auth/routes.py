"""Public authentication endpoints: token exchange and the public signing keys."""

from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from mem_ai.auth.dependencies import ApiKeyCaller, require_api_key_client
from mem_ai.auth.signing_keys import Keyring, get_keyring
from mem_ai.auth.tokens import issue_token

router = APIRouter()


class TokenRequest(BaseModel):
    scope: str | None = Field(
        default=None,
        description="Space-separated scopes to request. Must be a subset of the API key's "
        "scopes. Omit to receive all of them.",
        examples=["memory:read"],
    )


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    expires_in: int
    scope: str


@router.post("/auth/token", response_model=TokenResponse, tags=["auth"])
def create_token(
    response: Response,
    caller: ApiKeyCaller = Depends(require_api_key_client),
    keyring: Keyring = Depends(get_keyring),
    request: TokenRequest | None = Body(default=None),
) -> TokenResponse:
    """Exchange an API key (`Authorization: Bearer memai_…`) for a short-lived access token."""
    granted = caller.client.scopes
    if request is not None and request.scope is not None:
        wanted = request.scope.split()
        extra = sorted(set(wanted) - set(granted))
        if not wanted or extra:
            # RFC 6749 section 5.2: invalid_scope is a 400.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "invalid_scope", "unavailable": extra},
            )
        granted = [s for s in granted if s in wanted]

    issued = issue_token(keyring, caller.client, caller.key_hash, granted)
    # RFC 6749 section 5.1: token responses must not be cached.
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return TokenResponse(
        access_token=issued.access_token,
        expires_in=issued.expires_in,
        scope=" ".join(issued.scopes),
    )


@router.get("/.well-known/jwks.json", tags=["auth"])
def jwks(response: Response, keyring: Keyring = Depends(get_keyring)) -> dict[str, Any]:
    """memai's public signing keys, for services that verify memai tokens themselves."""
    response.headers["Cache-Control"] = "public, max-age=300"
    return keyring.jwks()
