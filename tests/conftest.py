"""Shared test fixtures.

Tests run against a real PostgreSQL (with pgvector), started once per test run
in Docker via testcontainers. As in production, migrations run as a normal role
owning the database, and memcisive connects as a separate runtime role that may only
read and write rows; row-level security applies to both.

To use an existing database instead (faster locally, or in CI with a Postgres
service), set MEMCISIVE_TEST_DATABASE_URL to the runtime role and
MEMCISIVE_TEST_MIGRATION_DATABASE_URL to the normal role owning the database (unset:
one role does both). Optionally set MEMCISIVE_TEST_ADMIN_DATABASE_URL to a superuser
on the same database; tests that need one are skipped without it.

Every table is emptied before each test, so tests never see each other's data.
"""

import logging
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

import psycopg
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import uvicorn
from fastapi.testclient import TestClient

from memcisive import db, limits, logs
from memcisive.breaker import reset_breakers
from memcisive.llm import close_process_llms
from memcisive.memories.query import close_query_embedders
from memcisive.rerank import close_process_rerankers
from memcisive.auth import get_client_store
from memcisive.main import create_app
from memcisive.server import server_config

POSTGRES_IMAGE = "pgvector/pgvector:pg17"
TEST_OWNER_ROLE = "memcisive_owner"  # owns the database; runs migrations
TEST_APP_ROLE = "memcisive_app"  # runtime role: rows only
TEST_APP_DB = "memcisive_test"

# config.py loads .env at import time. Clear memcisive settings so a developer's
# real .env (a real database or signing key) never leaks into tests.
_MEMCISIVE_VARS = (
    "MEMCISIVE_MIGRATION_DATABASE_URL",
    "MEMCISIVE_MIGRATION_DATABASE_URL_FILE",
    "MEMCISIVE_DB_PREPARED_STATEMENTS",
    "MEMCISIVE_SERVER_THREADS",
    "MEMCISIVE_FORWARDED_ALLOW_IPS",
    "MEMCISIVE_RATE_LIMIT",
    "MEMCISIVE_CONTEXT_RATE_LIMIT",
    "MEMCISIVE_METRICS_PORT",
    "MEMCISIVE_METRICS_HOST",
    "MEMCISIVE_LOG_FORMAT",
    "MEMCISIVE_LOG_LEVEL",
    "MEMCISIVE_DATABASE_URL",
    "MEMCISIVE_DATABASE_URL_FILE",
    "MEMCISIVE_DB_POOL_SIZE",
    "MEMCISIVE_ENV",
    "MEMCISIVE_TOKEN_ISSUER",
    "MEMCISIVE_TOKEN_AUDIENCE",
    "MEMCISIVE_TOKEN_TTL",
    "MEMCISIVE_TOKEN_STRICT",
    "MEMCISIVE_SIGNING_KEY",
    "MEMCISIVE_SIGNING_KEY_FILE",
    "MEMCISIVE_PREVIOUS_SIGNING_KEYS",
    "MEMCISIVE_PREVIOUS_SIGNING_KEYS_FILE",
    "MEMCISIVE_BEDROCK_API_KEY",
    "MEMCISIVE_BEDROCK_API_KEY_FILE",
    "MEMCISIVE_BEDROCK_REGION",
    "MEMCISIVE_EMBEDDING_MODEL",
    "MEMCISIVE_ANTHROPIC_API_KEY",
    "MEMCISIVE_ANTHROPIC_API_KEY_FILE",
    "MEMCISIVE_LLM_MODEL",
    "MEMCISIVE_LLM_INFERENCE_GEO",
    "MEMCISIVE_RERANK_MODEL",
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
    url: str  # the runtime role (as in production), which memcisive connects as
    owner_url: str  # the normal role owning the database, for migrations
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
    """The test server: Docker by default, or MEMCISIVE_TEST_DATABASE_URL (a normal role)
    plus, optionally, MEMCISIVE_TEST_ADMIN_DATABASE_URL (a superuser, for tests that need one)."""
    url = os.getenv("MEMCISIVE_TEST_DATABASE_URL")
    if url:
        yield DatabaseUrls(url, os.getenv("MEMCISIVE_TEST_MIGRATION_DATABASE_URL") or url,
                           os.getenv("MEMCISIVE_TEST_ADMIN_DATABASE_URL") or None)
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
            for role in (TEST_OWNER_ROLE, TEST_APP_ROLE):
                conn.execute(
                    f"CREATE ROLE {role} LOGIN PASSWORD '{role}' "
                    "NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE"
                )
            conn.execute(f"CREATE DATABASE {TEST_APP_DB} OWNER {TEST_OWNER_ROLE}")
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        def as_role(role: str) -> str:
            return replace_url(superuser_url, user=role, password=role, dbname=TEST_APP_DB)

        yield DatabaseUrls(url=as_role(TEST_APP_ROLE), owner_url=as_role(TEST_OWNER_ROLE),
                           admin_url=admin_url)


@pytest.fixture(scope="session")
def database_url(test_database) -> str:
    return test_database.url


@pytest.fixture(scope="session")
def owner_database_url(test_database) -> str:
    return test_database.owner_url


@pytest.fixture
def admin_database_url(test_database) -> str:
    """A superuser connection to the test database; skips the test if there is none."""
    if test_database.admin_url is None:
        pytest.skip("needs MEMCISIVE_TEST_ADMIN_DATABASE_URL (a superuser)")
    return test_database.admin_url


@pytest.fixture(scope="session")
def migrated_database(database_url, owner_database_url) -> str:
    """The runtime role's URL, after migrating as the owner (which grants it access)."""
    for url in {database_url, owner_database_url}:
        with psycopg.connect(url) as conn:
            name, superuser, bypass_rls = conn.execute(
                "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles "
                "WHERE rolname = current_user"
            ).fetchone()
        if superuser or bypass_rls:
            pytest.fail(
                f"The test database role {name!r} skips row-level security (superuser or "
                "BYPASSRLS). The test database URLs must use normal roles.",
                pytrace=False,
            )

    settings = {"MEMCISIVE_DATABASE_URL": database_url,
                "MEMCISIVE_MIGRATION_DATABASE_URL": owner_database_url}
    previous = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        db.upgrade()
    finally:
        db.close_pools()
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return database_url


@pytest.fixture
def empty_database(migrated_database, owner_database_url, admin_database_url, monkeypatch):
    """A brand-new, never-migrated database on the same server, owned by memcisive's owner role;
    MEMCISIVE_DATABASE_URL and MEMCISIVE_MIGRATION_DATABASE_URL point at it."""
    name = "memcisive_empty"
    with psycopg.connect(owner_database_url) as conn:
        role = conn.execute("SELECT current_user").fetchone()[0]
    with psycopg.connect(admin_database_url, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        conn.execute(f'CREATE DATABASE {name} OWNER "{role}"')
    # As at setup: a superuser installs pgvector, which memcisive's role can't.
    with psycopg.connect(replace_url(admin_database_url, dbname=name), autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    url = replace_url(migrated_database, dbname=name)
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", url)
    monkeypatch.setenv("MEMCISIVE_MIGRATION_DATABASE_URL", replace_url(owner_database_url, dbname=name))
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
def isolated_env(monkeypatch, signing_key, migrated_database, owner_database_url):
    for name in _MEMCISIVE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", migrated_database)
    monkeypatch.setenv("MEMCISIVE_MIGRATION_DATABASE_URL", owner_database_url)
    monkeypatch.setenv("MEMCISIVE_ENV", "development")
    monkeypatch.setenv("MEMCISIVE_SIGNING_KEY", private_pem(signing_key))
    truncate_all(owner_database_url)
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


class RunningServer:
    """The app on a real uvicorn server in a thread, on a free port."""

    def __init__(self, app) -> None:
        self.server = uvicorn.Server(server_config(app, "127.0.0.1", 0))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.02)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        self.server.should_exit = True  # what SIGTERM does
        self.thread.join(timeout=30)
