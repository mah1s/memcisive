"""RSA keys memcisive uses to sign and verify its access tokens.

Keys come from the environment or a secrets manager (see config.py), never
from the database or the repository:

    MEMCISIVE_SIGNING_KEY            private key that signs new tokens
    MEMCISIVE_PREVIOUS_SIGNING_KEYS  older key(s) still accepted for verification

Rotation: generate a new key, move the current one to
MEMCISIVE_PREVIOUS_SIGNING_KEYS, set the new one as MEMCISIVE_SIGNING_KEY, restart.
Once the token TTL has passed, drop the previous key.
"""

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from memcisive.config import get_previous_signing_keys_pem, get_signing_key_pem

ALGORITHM = "RS256"
MIN_KEY_SIZE = 2048
GENERATED_KEY_SIZE = 3072

_PEM_BLOCK_RE = re.compile(r"-----BEGIN ([A-Z ]+)-----.+?-----END \1-----", re.DOTALL)


def _b64url_uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@dataclass(frozen=True)
class SigningKey:
    kid: str
    public_key: rsa.RSAPublicKey
    private_key: rsa.RSAPrivateKey | None = field(default=None, repr=False)

    @classmethod
    def from_public_key(
        cls, public_key: rsa.RSAPublicKey, private_key: rsa.RSAPrivateKey | None = None
    ) -> "SigningKey":
        if public_key.key_size < MIN_KEY_SIZE:
            raise RuntimeError(
                f"RSA signing keys must be at least {MIN_KEY_SIZE} bits; got {public_key.key_size}."
            )
        return cls(kid=_thumbprint(public_key), public_key=public_key, private_key=private_key)

    def public_jwk(self) -> dict[str, str]:
        numbers = self.public_key.public_numbers()
        return {
            "kty": "RSA",
            "use": "sig",
            "alg": ALGORITHM,
            "kid": self.kid,
            "n": _b64url_uint(numbers.n),
            "e": _b64url_uint(numbers.e),
        }


def _thumbprint(public_key: rsa.RSAPublicKey) -> str:
    """RFC 7638 JWK thumbprint: a stable key id derived from the public key."""
    numbers = public_key.public_numbers()
    canonical = json.dumps(
        {"e": _b64url_uint(numbers.e), "kty": "RSA", "n": _b64url_uint(numbers.n)},
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _parse_pem_blocks(pem: str, source: str) -> list[SigningKey]:
    keys = []
    for match in _PEM_BLOCK_RE.finditer(pem):
        block, label = match.group(0).encode(), match.group(1)
        try:
            if "PRIVATE" in label:
                private_key = serialization.load_pem_private_key(block, password=None)
                if not isinstance(private_key, rsa.RSAPrivateKey):
                    raise ValueError("not an RSA key")
                keys.append(SigningKey.from_public_key(private_key.public_key(), private_key))
            else:
                public_key = serialization.load_pem_public_key(block)
                if not isinstance(public_key, rsa.RSAPublicKey):
                    raise ValueError("not an RSA key")
                keys.append(SigningKey.from_public_key(public_key))
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"{source} contains an invalid key: {exc}") from None
    return keys


@dataclass(frozen=True)
class Keyring:
    active: SigningKey  # signs new tokens
    keys: dict[str, SigningKey]  # every key accepted for verification, by kid

    def jwks(self) -> dict[str, list[dict[str, str]]]:
        """Public keys in JWKS format; the active key first."""
        ordered = [self.active] + [k for k in self.keys.values() if k.kid != self.active.kid]
        return {"keys": [k.public_jwk() for k in ordered]}


@lru_cache(maxsize=4)
def _build_keyring(signing_pem: str | None, previous_pem: str | None) -> Keyring:
    if not signing_pem:
        raise RuntimeError(
            "No signing key configured. Generate one with `memcisive signing-key generate` "
            "and set it as MEMCISIVE_SIGNING_KEY (or MEMCISIVE_SIGNING_KEY_FILE)."
        )
    signing = _parse_pem_blocks(signing_pem, "MEMCISIVE_SIGNING_KEY")
    if len(signing) != 1 or signing[0].private_key is None:
        raise RuntimeError("MEMCISIVE_SIGNING_KEY must contain exactly one RSA private key.")
    active = signing[0]

    keys = {active.kid: active}
    for key in _parse_pem_blocks(previous_pem or "", "MEMCISIVE_PREVIOUS_SIGNING_KEYS"):
        keys.setdefault(key.kid, key)
    return Keyring(active=active, keys=keys)


def get_keyring() -> Keyring:
    """Return the configured keys. Parsed once per distinct configuration."""
    return _build_keyring(get_signing_key_pem(), get_previous_signing_keys_pem())


def generate_private_key_pem() -> str:
    """Return a new RSA private key as PEM (PKCS#8, unencrypted)."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=GENERATED_KEY_SIZE)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
