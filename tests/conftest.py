"""Shared test fixtures.

Tests run against a real PostgreSQL (with pgvector), started once per test run
in Docker via testcontainers. As in production, memai connects as a normal role
(not a superuser), so row-level security applies.

To use an existing database instead (faster locally, or in CI with a Postgres
service), set MEMAI_TEST_DATABASE_URL to a normal role that owns the database.
Optionally set MEMAI_TEST_ADMIN_DATABASE_URL to a superuser on the same
database; tests that need one are skipped without it.

Every table is emptied before each test, so tests never see each other's data.
"""

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

import psycopg
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from mem_ai import db, limits, logs
from mem_ai.breaker import reset_breakers
from mem_ai.llm import close_process_llms
from mem_ai.memories.query import close_query_embedders
from mem_ai.rerank import close_process_rerankers
from mem_ai.auth import get_client_store
from mem_ai.main import create_app

POSTGRES_IMAGE = "pgvector/pgvector:pg17"
TEST_APP_ROLE = "memai_app"
TEST_APP_PASSWORD = "memai_app"
TEST_APP_DB = "memai_test"

# config.py loads .env at import time. Clear memai settings so a developer's
# real .env (a real database or signing key) never leaks into tests.
_MEMAI_VARS = (
    "MEMAI_SERVER_THREADS",
    "MEMAI_FORWARDED_ALLOW_IPS",
    "MEMAI_RATE_LIMIT",
    "MEMAI_CONTEXT_RATE_LIMIT",
    "MEMAI_METRICS_PORT",
    "MEMAI_METRICS_HOST",
    "MEMAI_LOG_FORMAT",
    "MEMAI_LOG_LEVEL",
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
    "MEMAI_BEDROCK_API_KEY",
    "MEMAI_BEDROCK_API_KEY_FILE",
    "MEMAI_BEDROCK_REGION",
    "MEMAI_EMBEDDING_MODEL",
    "MEMAI_ANTHROPIC_API_KEY",
    "MEMAI_ANTHROPIC_API_KEY_FILE",
    "MEMAI_LLM_MODEL",
    "MEMAI_LLM_INFERENCE_GEO",
    "MEMAI_RERANK_MODEL",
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


@dataclass(frozen=True)
class DatabaseUrls:
    url: str  # a normal role (as in production), which memai connects as
    admin_url: str | None  # a superuser on the same database, if available


def replace_url(url: str, *, user: str | None = None, password: str | None = None,
                dbname: str | None = None) -> str:
    """Return a copy of a postgresql:// URL with some parts replaced."""
    parts = urlsplit(url)
    user = quote(user, safe="") if user is not None else parts.username
    password = quote(password, safe="") if password is not None else parts.password
    netloc = f"{user}:{password}@{parts.hostname}" if password else f"{user}@{parts.hostname}"
    if parts.port:
        netloc += f":{parts.port}"
    path = f"/{dbname}" if dbname is not None else parts.path
    return urlunsplit((parts.scheme, netloc, path, parts.query, parts.fragment))


@pytest.fixture(scope="session")
def test_database() -> Iterator[DatabaseUrls]:
    """The test server: Docker by default, or MEMAI_TEST_DATABASE_URL (a normal role)
    plus, optionally, MEMAI_TEST_ADMIN_DATABASE_URL (a superuser, for tests that need one)."""
    url = os.getenv("MEMAI_TEST_DATABASE_URL")
    if url:
        yield DatabaseUrls(url, os.getenv("MEMAI_TEST_ADMIN_DATABASE_URL") or None)
        return

    # testcontainers' cleanup container mounts the Docker socket. Docker Desktop,
    # Rancher Desktop and Colima expose it on the host at different paths, but
    # inside their VM it is always /var/run/docker.sock.
    os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(POSTGRES_IMAGE, driver=None) as postgres:
        superuser_url = postgres.get_connection_url()
        # Same setup as docker/postgres-init: a normal role owning the database,
        # and the pgvector extension (only a superuser can create it).
        admin_url = replace_url(superuser_url, dbname=TEST_APP_DB)
        with psycopg.connect(superuser_url, autocommit=True) as conn:
            conn.execute(
                f"CREATE ROLE {TEST_APP_ROLE} LOGIN PASSWORD '{TEST_APP_PASSWORD}' "
                "NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE"
            )
            conn.execute(f"CREATE DATABASE {TEST_APP_DB} OWNER {TEST_APP_ROLE}")
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        yield DatabaseUrls(
            url=replace_url(
                superuser_url, user=TEST_APP_ROLE, password=TEST_APP_PASSWORD, dbname=TEST_APP_DB
            ),
            admin_url=admin_url,
        )


@pytest.fixture(scope="session")
def database_url(test_database) -> str:
    return test_database.url


@pytest.fixture
def admin_database_url(test_database) -> str:
    """A superuser connection to the test database; skips the test if there is none."""
    if test_database.admin_url is None:
        pytest.skip("needs MEMAI_TEST_ADMIN_DATABASE_URL (a superuser)")
    return test_database.admin_url


@pytest.fixture(scope="session")
def migrated_database(database_url) -> str:
    with psycopg.connect(database_url) as conn:
        name, superuser, bypass_rls = conn.execute(
            "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if superuser or bypass_rls:
        pytest.fail(
            f"The test database role {name!r} skips row-level security (superuser or "
            "BYPASSRLS). MEMAI_TEST_DATABASE_URL must use a normal role.",
            pytrace=False,
        )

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


@pytest.fixture
def empty_database(migrated_database, admin_database_url, monkeypatch):
    """A brand-new, never-migrated database on the same server, owned by memai's role."""
    name = "memai_empty"
    with psycopg.connect(migrated_database) as conn:
        role = conn.execute("SELECT current_user").fetchone()[0]
    with psycopg.connect(admin_database_url, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        conn.execute(f'CREATE DATABASE {name} OWNER "{role}"')
    # As at setup: a superuser installs pgvector, which memai's role can't.
    with psycopg.connect(replace_url(admin_database_url, dbname=name), autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    url = replace_url(migrated_database, dbname=name)
    monkeypatch.setenv("MEMAI_DATABASE_URL", url)
    yield url
    db.close_pools()
    with psycopg.connect(admin_database_url, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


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
    logs.reset_throttle()  # a warning throttled in one test must not hide it in the next
    reset_breakers()  # nor an open breaker skip calls in the next
    limits.reset()  # nor one test's requests count against the next one's rate limit
    root_level = logging.getLogger().level
    yield
    logs.remove_handlers()
    logging.getLogger().setLevel(root_level)
    close_query_embedders()
    close_process_rerankers()
    close_process_llms()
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
