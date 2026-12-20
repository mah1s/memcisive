"""Authentication endpoints.

    token_router      POST /auth/token           mounted under /v1
    well_known_router GET  /.well-known/jwks.json  unversioned: a standard location
"""

from typing import Literal

from fastapi import APIRouter, Body, Depends, Response, status
from pydantic import BaseModel, ConfigDict, Field

from memcisive.auth.dependencies import ApiKeyCaller, require_api_key_client
from memcisive.auth.signing_keys import Keyring, get_keyring
from memcisive.auth.tokens import issue_token
from memcisive.errors import APIError, error_responses

token_router = APIRouter(tags=["auth"])
well_known_router = APIRouter(tags=["auth"])


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: str | None = Field(
        default=None,
        description="Space-separated scopes to request. Must be a subset of the API key's "
        "scopes. Omit to receive all of them.",
        examples=["memory:read"],
    )


class TokenResponse(BaseModel):
    access_token: str = Field(description="Send as `Authorization: Bearer <access_token>`.")
    token_type: Literal["Bearer"] = "Bearer"
    expires_in: int = Field(description="Seconds until the token expires.", examples=[900])
    scope: str = Field(description="Space-separated scopes granted.", examples=["memory:read memory:write"])


class JWK(BaseModel):
    kty: Literal["RSA"]
    use: Literal["sig"]
    alg: Literal["RS256"]
    kid: str
    n: str
    e: str


class JWKS(BaseModel):
    keys: list[JWK]


@token_router.post(
    "/auth/token",
    response_model=TokenResponse,
    responses=error_responses(400, 401, 422),
)
def create_token(
    response: Response,
    caller: ApiKeyCaller = Depends(require_api_key_client),
    keyring: Keyring = Depends(get_keyring),
    request: TokenRequest | None = Body(default=None),
) -> TokenResponse:
    """Exchange an API key (`Authorization: Bearer memcisive_…`) for a short-lived access token."""
    granted = caller.client.scopes
    if request is not None and request.scope is not None:
        wanted = request.scope.split()
        unavailable = sorted(set(wanted) - set(granted))
        if not wanted or unavailable:
            # RFC 6749 section 5.2: invalid_scope is a 400.
            raise APIError(
                status.HTTP_400_BAD_REQUEST,
                "invalid_scope",
                "Requested scopes are empty or not available to this API key.",
                details={"unavailable_scopes": unavailable},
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


@well_known_router.get("/.well-known/jwks.json", response_model=JWKS)
def jwks(response: Response, keyring: Keyring = Depends(get_keyring)) -> JWKS:
    """memcisive's public signing keys, for services that verify memcisive tokens themselves."""
    response.headers["Cache-Control"] = "public, max-age=300"
    return JWKS.model_validate(keyring.jwks())
