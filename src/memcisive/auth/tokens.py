"""Issue and verify memcisive access tokens (JWTs signed with memcisive's own RSA keys)."""

import logging
import secrets
import time
from dataclasses import dataclass

import jwt

from memcisive.auth.clients import KEY_REF_LENGTH, Client
from memcisive.auth.signing_keys import ALGORITHM, Keyring
from memcisive.config import get_token_audience, get_token_issuer, get_token_ttl

logger = logging.getLogger(__name__)

# Tolerated clock difference between memcisive servers, in seconds.
LEEWAY_SECONDS = 10
_REQUIRED_CLAIMS = ["iss", "aud", "sub", "iat", "nbf", "exp", "jti", "kh"]


@dataclass(frozen=True)
class IssuedToken:
    access_token: str
    expires_in: int
    scopes: list[str]


@dataclass(frozen=True)
class VerifiedToken:
    client: Client
    key_ref: str  # "kh" claim: which API key the token was issued from
    token_id: str  # "jti" claim, for logs


def issue_token(keyring: Keyring, client: Client, key_hash: str, scopes: list[str]) -> IssuedToken:
    """Sign a short-lived access token for `client` with the active key."""
    ttl = get_token_ttl()
    now = int(time.time())
    claims = {
        "iss": get_token_issuer(),
        "aud": get_token_audience(),
        "sub": client.id,
        "scope": " ".join(scopes),
        "iat": now,
        "nbf": now,
        "exp": now + ttl,
        "jti": secrets.token_urlsafe(16),
        "kh": key_hash[:KEY_REF_LENGTH],
    }
    token = jwt.encode(
        claims,
        keyring.active.private_key,
        algorithm=ALGORITHM,
        headers={"kid": keyring.active.kid},
    )
    logger.info("Issued token %s to %s (scope=%s)", claims["jti"], client.id, claims["scope"])
    return IssuedToken(access_token=token, expires_in=ttl, scopes=scopes)


def verify_token(keyring: Keyring, token: str) -> VerifiedToken | None:
    """Return the verified token's contents, or None if it must be rejected."""
    try:
        kid = jwt.get_unverified_header(token).get("kid")
    except jwt.PyJWTError:
        return None
    key = keyring.keys.get(kid) if isinstance(kid, str) else None
    if key is None:
        return None  # signed with a key we don't know (or retired)

    try:
        claims = jwt.decode(
            token,
            key.public_key,
            # Fixed here, never taken from the token: blocks "alg: none" and
            # HS256 tokens forged with the public key as the HMAC secret.
            algorithms=[ALGORITHM],
            audience=get_token_audience(),
            issuer=get_token_issuer(),
            leeway=LEEWAY_SECONDS,
            options={"require": _REQUIRED_CLAIMS},
        )
    except jwt.PyJWTError as exc:
        logger.info("Rejected token: %s", type(exc).__name__)
        return None

    subject, scope, key_ref = claims["sub"], claims.get("scope", ""), claims["kh"]
    if not (isinstance(subject, str) and subject and isinstance(key_ref, str)):
        return None
    return VerifiedToken(
        client=Client(id=subject, scopes=scope.split() if isinstance(scope, str) else []),
        key_ref=key_ref,
        token_id=str(claims["jti"]),
    )
