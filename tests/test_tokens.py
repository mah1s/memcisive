"""Token security, signing-key configuration and key rotation."""

import base64
import hashlib
import hmac
import json
import time

import jwt
import pytest
from conftest import add_memory, bearer, get_token, private_pem, public_pem
from cryptography.hazmat.primitives.asymmetric import rsa

from memcisive.auth.signing_keys import get_keyring
from memcisive.config import get_token_ttl, token_strict_mode


@pytest.fixture
def api_key(store):
    return store.create("agent")


def sign(key, kid=None, **overrides):
    """Build a token the way an attacker or a misconfigured server might."""
    now = int(time.time())
    claims = {
        "iss": "memcisive", "aud": "memcisive-api", "sub": "agent", "scope": "memory:write",
        "iat": now, "nbf": now, "exp": now + 600, "jti": "test", "kh": "0" * 16,
    }
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    kid = kid or get_keyring().active.kid
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})


# ---- what a valid token needs ---------------------------------------------------


def test_well_formed_token_signed_by_active_key_is_accepted(client, signing_key, api_key):
    assert add_memory(client, sign(signing_key)).status_code == 201


def test_valid_token_of_a_deleted_client_is_401(client, signing_key):
    # Stateless mode accepts the token, but the client is gone (or never existed).
    r = add_memory(client, sign(signing_key, sub="deleted-agent"))
    assert r.status_code == 401
    assert r.json()["error"] == "invalid_token"
    assert r.headers["www-authenticate"] == 'Bearer error="invalid_token"'


@pytest.mark.parametrize(
    "overrides",
    [
        {"exp": int(time.time()) - 60},  # expired (beyond the 10s leeway)
        {"nbf": int(time.time()) + 60},  # not valid yet
        {"iss": "someone-else"},
        {"aud": "another-api"},
        {"sub": ""},
        *({claim: None} for claim in ("iss", "aud", "sub", "iat", "nbf", "exp", "jti", "kh")),
    ],
    ids=["expired", "not-yet-valid", "issuer", "audience", "empty-sub",
         *(f"missing-{c}" for c in ("iss", "aud", "sub", "iat", "nbf", "exp", "jti", "kh"))],
)
def test_invalid_claims_are_401(client, signing_key, overrides):
    r = add_memory(client, sign(signing_key, **overrides))
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == 'Bearer error="invalid_token"'


def test_issuer_and_audience_are_configurable(client, store, api_key, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_TOKEN_ISSUER", "https://memcisive.example.com")
    monkeypatch.setenv("MEMCISIVE_TOKEN_AUDIENCE", "memcisive-prod")
    token = get_token(client, api_key)
    claims = jwt.decode(token, options={"verify_signature": False})
    assert (claims["iss"], claims["aud"]) == ("https://memcisive.example.com", "memcisive-prod")
    assert add_memory(client, token).status_code == 201

    # A token from a server with different settings is rejected here.
    monkeypatch.setenv("MEMCISIVE_TOKEN_AUDIENCE", "memcisive-staging")
    assert add_memory(client, token).status_code == 401


# ---- forgery attempts -------------------------------------------------------------


def test_token_signed_with_unknown_key_is_401(client, other_key):
    # Claims the active key id, but signed by a key memcisive never had.
    assert add_memory(client, sign(other_key)).status_code == 401


def test_unknown_or_missing_kid_is_401(client, signing_key):
    assert add_memory(client, sign(signing_key, kid="not-a-key")).status_code == 401
    now = int(time.time())
    no_kid = jwt.encode({"sub": "agent", "exp": now + 60}, signing_key, algorithm="RS256")
    assert add_memory(client, no_kid).status_code == 401


def test_alg_none_is_401(client):
    now = int(time.time())
    claims = {"iss": "memcisive", "aud": "memcisive-api", "sub": "agent", "scope": "memory:write",
              "iat": now, "nbf": now, "exp": now + 600, "jti": "x", "kh": "0" * 16}
    token = jwt.encode(claims, None, algorithm="none", headers={"kid": get_keyring().active.kid})
    assert add_memory(client, token).status_code == 401
    assert add_memory(client, token + "c2ln").status_code == 401  # with a fake signature


def test_hs256_forged_with_public_key_is_401(client, signing_key):
    """Classic attack: HMAC-sign using the RSA public key (which is public) as the secret."""
    def b64(data: bytes) -> bytes:
        return base64.urlsafe_b64encode(data).rstrip(b"=")

    now = int(time.time())
    header = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": get_keyring().active.kid}).encode())
    payload = b64(json.dumps({
        "iss": "memcisive", "aud": "memcisive-api", "sub": "agent", "scope": "memory:write",
        "iat": now, "nbf": now, "exp": now + 600, "jti": "x", "kh": "0" * 16,
    }).encode())
    secret = public_pem(signing_key).encode()
    signature = b64(hmac.new(secret, header + b"." + payload, hashlib.sha256).digest())
    assert add_memory(client, (header + b"." + payload + b"." + signature).decode()).status_code == 401


def test_garbage_tokens_are_401(client):
    for token in ("abc", "a.b.c", "....", "eyJ.eyJ.sig"):
        assert add_memory(client, token).status_code == 401


# ---- JWKS -------------------------------------------------------------------------


def test_jwks_publishes_public_keys_only(client, signing_key, other_key, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_PREVIOUS_SIGNING_KEYS", public_pem(other_key))
    r = client.get("/.well-known/jwks.json")
    assert r.status_code == 200
    keys = r.json()["keys"]
    assert [k["kid"] for k in keys] == [k.kid for k in get_keyring().keys.values()]
    for k in keys:
        assert k["kty"] == "RSA" and k["alg"] == "RS256" and k["use"] == "sig"
        assert set(k) == {"kty", "use", "alg", "kid", "n", "e"}  # no private parts

    # The published key really verifies memcisive tokens (as another service would).
    jwk = jwt.PyJWK(keys[0])
    jwt.decode(sign(signing_key), jwk.key, algorithms=["RS256"], audience="memcisive-api")


# ---- rotation ---------------------------------------------------------------------


def test_rotation_keeps_old_tokens_valid_until_key_is_dropped(client, api_key, signing_key, monkeypatch):
    old_token = get_token(client, api_key)
    old_kid = get_keyring().active.kid

    # Rotate: new active key, old key moves to MEMCISIVE_PREVIOUS_SIGNING_KEYS.
    new_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv("MEMCISIVE_SIGNING_KEY", private_pem(new_key))
    monkeypatch.setenv("MEMCISIVE_PREVIOUS_SIGNING_KEYS", private_pem(signing_key))

    new_token = get_token(client, api_key)
    assert jwt.get_unverified_header(new_token)["kid"] != old_kid
    assert add_memory(client, old_token).status_code == 201
    assert add_memory(client, new_token).status_code == 201

    # Drop the previous key: tokens it signed stop working.
    monkeypatch.delenv("MEMCISIVE_PREVIOUS_SIGNING_KEYS")
    assert add_memory(client, old_token).status_code == 401
    assert add_memory(client, new_token).status_code == 201


def test_previous_keys_accept_several_pem_blocks(other_key, monkeypatch):
    third = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv("MEMCISIVE_PREVIOUS_SIGNING_KEYS", public_pem(other_key) + private_pem(third))
    assert len(get_keyring().keys) == 3


# ---- signing-key configuration ------------------------------------------------------


def test_signing_key_from_file(client, api_key, signing_key, tmp_path, monkeypatch):
    path = tmp_path / "signing.pem"
    path.write_text(private_pem(signing_key))
    monkeypatch.delenv("MEMCISIVE_SIGNING_KEY")
    monkeypatch.setenv("MEMCISIVE_SIGNING_KEY_FILE", str(path))
    assert add_memory(client, get_token(client, api_key)).status_code == 201


def test_signing_key_with_escaped_newlines(client, api_key, signing_key, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_SIGNING_KEY", private_pem(signing_key).replace("\n", "\\n"))
    assert add_memory(client, get_token(client, api_key)).status_code == 201


@pytest.mark.parametrize(
    "setup, message",
    [
        (lambda m, k, o, p: m.delenv("MEMCISIVE_SIGNING_KEY"), "No signing key configured"),
        (lambda m, k, o, p: m.setenv("MEMCISIVE_SIGNING_KEY_FILE", str(p)), "not both"),
        (lambda m, k, o, p: m.setenv("MEMCISIVE_SIGNING_KEY", public_pem(k)), "exactly one RSA private key"),
        (lambda m, k, o, p: m.setenv("MEMCISIVE_SIGNING_KEY", private_pem(k) + private_pem(o)),
         "exactly one RSA private key"),
        (lambda m, k, o, p: m.setenv("MEMCISIVE_SIGNING_KEY", "not a pem"), "No signing key|exactly one"),
        (lambda m, k, o, p: m.setenv("MEMCISIVE_PREVIOUS_SIGNING_KEYS",
                                     "-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----"),
         "invalid key"),
        (lambda m, k, o, p: m.setenv(
            "MEMCISIVE_SIGNING_KEY",
            private_pem(rsa.generate_private_key(public_exponent=65537, key_size=1024))),
         "at least 2048 bits"),
    ],
    ids=["missing", "env-and-file", "public-key", "two-keys", "garbage", "bad-previous", "too-small"],
)
def test_invalid_signing_key_config_is_an_error(monkeypatch, signing_key, other_key, tmp_path, setup, message):
    setup(monkeypatch, signing_key, other_key, tmp_path / "key.pem")
    with pytest.raises(RuntimeError, match=message):
        get_keyring()


def test_missing_signing_key_makes_token_endpoint_fail_closed(client, api_key, monkeypatch):
    monkeypatch.delenv("MEMCISIVE_SIGNING_KEY")
    with pytest.raises(RuntimeError):
        client.post("/v1/auth/token", headers=bearer(api_key))


# ---- other settings ------------------------------------------------------------------


@pytest.mark.parametrize("value", ["abc", "59", "86401", "-5"])
def test_invalid_ttl_is_an_error(monkeypatch, value):
    monkeypatch.setenv("MEMCISIVE_TOKEN_TTL", value)
    with pytest.raises(RuntimeError, match="MEMCISIVE_TOKEN_TTL"):
        get_token_ttl()


@pytest.mark.parametrize("value, expected", [("", False), ("false", False), ("0", False),
                                             ("true", True), ("YES", True), ("1", True)])
def test_strict_mode_values(monkeypatch, value, expected):
    monkeypatch.setenv("MEMCISIVE_TOKEN_STRICT", value)
    assert token_strict_mode() is expected


def test_invalid_strict_value_is_an_error(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_TOKEN_STRICT", "maybe")
    with pytest.raises(RuntimeError, match="MEMCISIVE_TOKEN_STRICT"):
        token_strict_mode()
