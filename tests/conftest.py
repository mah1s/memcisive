import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from mem_ai.auth import clients, get_client_store
from mem_ai.main import create_app

# config.py loads .env at import time. Clear memai settings so a developer's
# real .env (e.g. a real signing key) never leaks into tests.
_MEMAI_VARS = (
    "MEMAI_AUTH_DB",
    "MEMAI_ENV",
    "MEMAI_TOKEN_ISSUER",
    "MEMAI_TOKEN_AUDIENCE",
    "MEMAI_TOKEN_TTL",
    "MEMAI_TOKEN_STRICT",
    "MEMAI_SIGNING_KEY",
    "MEMAI_SIGNING_KEY_FILE",
    "MEMAI_PREVIOUS_SIGNING_KEYS",
    "MEMAI_PREVIOUS_SIGNING_KEYS_FILE",
)


def _new_private_key(bits: int = 2048) -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=bits)


def private_pem(key: rsa.RSAPrivateKey) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def public_pem(key: rsa.RSAPrivateKey) -> str:
    return (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )


@pytest.fixture(scope="session")
def signing_key() -> rsa.RSAPrivateKey:
    return _new_private_key()


@pytest.fixture(scope="session")
def other_key() -> rsa.RSAPrivateKey:
    return _new_private_key()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path, signing_key):
    for name in _MEMAI_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(clients, "_stores", {})
    monkeypatch.setenv("MEMAI_AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setenv("MEMAI_ENV", "development")
    monkeypatch.setenv("MEMAI_SIGNING_KEY", private_pem(signing_key))


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "auth.db"


@pytest.fixture
def store():
    return get_client_store()


@pytest.fixture
def client():
    return TestClient(create_app())


def bearer(credential: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {credential}"}


def get_token(client, api_key: str, scope: str | None = None) -> str:
    body = {"scope": scope} if scope is not None else None
    r = client.post("/v1/auth/token", headers=bearer(api_key), json=body)
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def add_memory(client, token: str, payload=None):
    return client.post("/v1/addmemory", json=payload or {"content": "hello"}, headers=bearer(token))
