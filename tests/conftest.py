"""Shared test fixtures.

Tests run against a real PostgreSQL (with pgvector), started once per test run
in Docker via testcontainers. To use an existing database instead (faster
locally, or in CI with a Postgres service), set MEMAI_TEST_DATABASE_URL.
Every table is emptied before each test, so tests never see each other's data.
"""

import os
from collections.abc import Iterator

import psycopg
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from mem_ai import db
from mem_ai.auth import get_client_store
from mem_ai.main import create_app

POSTGRES_IMAGE = "pgvector/pgvector:pg17"

# config.py loads .env at import time. Clear memai settings so a developer's
# real .env (a real database or signing key) never leaks into tests.
_MEMAI_VARS = (
    "MEMAI_DATABASE_URL",
    "MEMAI_DATABASE_URL_FILE",
    "MEMAI_DB_POOL_SIZE",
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


# ---- database -------------------------------------------------------------------


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A migrated test database for the whole test run."""
    url = os.getenv("MEMAI_TEST_DATABASE_URL")
    if url:
        yield url
        return

    # testcontainers' cleanup container mounts the Docker socket. Docker Desktop,
    # Rancher Desktop and Colima expose it on the host at different paths, but
    # inside their VM it is always /var/run/docker.sock.
    os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(POSTGRES_IMAGE, driver=None) as postgres:
        yield postgres.get_connection_url()


@pytest.fixture(scope="session")
def migrated_database(database_url) -> str:
    previous = os.environ.get("MEMAI_DATABASE_URL")
    os.environ["MEMAI_DATABASE_URL"] = database_url
    try:
        db.upgrade()
    finally:
        db.close_pools()
        if previous is None:
            os.environ.pop("MEMAI_DATABASE_URL", None)
        else:
            os.environ["MEMAI_DATABASE_URL"] = previous
    return database_url


def truncate_all(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' "
                "AND tablename <> 'alembic_version'"
            )
        ]
        if tables:
            conn.execute(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE")


# ---- per-test environment ----------------------------------------------------------


@pytest.fixture(scope="session")
def signing_key() -> rsa.RSAPrivateKey:
    return _new_private_key()


@pytest.fixture(scope="session")
def other_key() -> rsa.RSAPrivateKey:
    return _new_private_key()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, signing_key, migrated_database):
    for name in _MEMAI_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MEMAI_DATABASE_URL", migrated_database)
    monkeypatch.setenv("MEMAI_ENV", "development")
    monkeypatch.setenv("MEMAI_SIGNING_KEY", private_pem(signing_key))
    truncate_all(migrated_database)
    yield
    db.close_pools()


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
    return client.post("/v1/memories", json=payload or {"content": "hello"}, headers=bearer(token))
