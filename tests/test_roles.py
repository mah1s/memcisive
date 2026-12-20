"""Database roles (owner for migrations, runtime role for the rest), connection-pooler
settings and usage retention."""

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg import sql

from memcisive import config, db
from memcisive.cli import run
from memcisive.main import check_startup
from memcisive.usage import MIN_KEEP_DAYS, prune_usage, usage_report

# ---- settings -----------------------------------------------------------------------------


def test_migration_url_falls_back_to_the_runtime_url(monkeypatch, migrated_database):
    monkeypatch.delenv("MEMCISIVE_MIGRATION_DATABASE_URL")
    assert config.get_migration_database_url() == migrated_database


def test_migration_url_from_file_and_validation(monkeypatch, tmp_path, owner_database_url):
    monkeypatch.delenv("MEMCISIVE_MIGRATION_DATABASE_URL")
    path = tmp_path / "owner-url"
    path.write_text(owner_database_url + "\n")
    monkeypatch.setenv("MEMCISIVE_MIGRATION_DATABASE_URL_FILE", str(path))
    assert config.get_migration_database_url() == owner_database_url
    monkeypatch.delenv("MEMCISIVE_MIGRATION_DATABASE_URL_FILE")
    monkeypatch.setenv("MEMCISIVE_MIGRATION_DATABASE_URL", "mysql://nope")
    with pytest.raises(RuntimeError, match="MEMCISIVE_MIGRATION_DATABASE_URL must start with"):
        config.get_migration_database_url()


# ---- what the runtime role may do -----------------------------------------------------------


@pytest.fixture
def runtime(migrated_database):
    with psycopg.connect(migrated_database, autocommit=True) as conn:
        yield conn


@pytest.mark.parametrize("statement", [
    "ALTER TABLE memories DISABLE ROW LEVEL SECURITY",
    "ALTER TABLE memories NO FORCE ROW LEVEL SECURITY",
    "DROP POLICY memories_client_isolation ON memories",
    "DROP TABLE client_usage",
    "TRUNCATE memories",
    "CREATE TABLE scratch (id int)",
    "UPDATE alembic_version SET version_num = '0001'",
    "CREATE INDEX scratch ON memories (content)",
])
def test_runtime_role_can_only_read_and_write_rows(runtime, statement):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        runtime.execute(statement)


def test_runtime_role_reads_the_schema_version(runtime):
    assert runtime.execute("SELECT version_num FROM alembic_version").fetchone()[0] == \
        db.head_revision()


def test_runtime_role_is_not_the_owner(store):
    role = db.current_role()
    assert (role.name, role.owns_tables) == ("memcisive_app", False)


# ---- the owner at runtime -------------------------------------------------------------------


@pytest.fixture
def as_owner(monkeypatch, owner_database_url, store):
    store.create("agent")
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", owner_database_url)
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", "api-server-key")
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", "anthropic-key")


@pytest.mark.parametrize("env", ["production", "staging"])
def test_owner_is_refused_outside_development(as_owner, monkeypatch, env):
    monkeypatch.setenv("MEMCISIVE_ENV", env)
    assert db.current_role().owns_tables
    with pytest.raises(RuntimeError, match="owns memcisive's tables"):
        check_startup()


def test_owner_only_warns_in_development(as_owner, caplog):
    check_startup()
    assert "owns memcisive's tables" in caplog.text and "MEMCISIVE_ENV=development" in caplog.text


def test_a_member_of_the_owner_role_counts_as_the_owner(admin_database_url, migrated_database):
    with psycopg.connect(admin_database_url, autocommit=True) as admin:
        admin.execute("GRANT memcisive_owner TO memcisive_app")
        try:
            assert db.current_role().owns_tables
        finally:
            admin.execute("REVOKE memcisive_owner FROM memcisive_app")
    db.close_pools()
    assert not db.current_role().owns_tables


# ---- grants ---------------------------------------------------------------------------------


def test_upgrade_restores_the_runtime_roles_access(owner_database_url, runtime, store):
    with psycopg.connect(owner_database_url, autocommit=True) as owner:
        owner.execute("REVOKE ALL ON client_limits FROM memcisive_app")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        runtime.execute("SELECT count(*) FROM client_limits")
    assert db.upgrade() == "memcisive_app"
    assert runtime.execute("SELECT count(*) FROM client_limits").fetchone() == (0,)


def test_one_role_needs_no_grants(monkeypatch, owner_database_url):
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", owner_database_url)
    assert db.grant_runtime_access() is None


def test_a_missing_runtime_role_is_explained(monkeypatch, owner_database_url):
    missing = owner_database_url.replace("memcisive_owner:memcisive_owner@", "nobody:x@")
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", missing)
    with pytest.raises(RuntimeError, match="runtime role 'nobody'.*doesn't exist"):
        db.upgrade()


def test_db_upgrade_says_which_role_got_access(capsys):
    assert run(["db", "upgrade"]) == 0
    assert "Runtime role 'memcisive_app' may read and write rows" in capsys.readouterr().out


# ---- connection poolers ---------------------------------------------------------------------


def test_prepared_statements_setting(monkeypatch):
    assert config.db_prepared_statements() is True
    with db.get_pool().connection() as conn:
        assert conn.prepare_threshold == 5  # psycopg's default
    monkeypatch.setenv("MEMCISIVE_DB_PREPARED_STATEMENTS", "false")
    assert config.db_prepared_statements() is False
    with db.get_pool().connection() as conn:  # a pool of its own
        assert conn.prepare_threshold is None
    monkeypatch.setenv("MEMCISIVE_DB_PREPARED_STATEMENTS", "sometimes")
    with pytest.raises(RuntimeError, match="MEMCISIVE_DB_PREPARED_STATEMENTS must be true or false"):
        config.db_prepared_statements()


def test_memcisive_works_without_prepared_statements(monkeypatch, client, store):
    from conftest import add_memory, bearer, get_token

    monkeypatch.setenv("MEMCISIVE_DB_PREPARED_STATEMENTS", "false")
    token = get_token(client, store.create("alice"))
    for i in range(8):  # psycopg would prepare from the 6th run on
        assert add_memory(client, token, {"content": f"m{i}"}).status_code == 201
        assert client.get("/v1/memories", headers=bearer(token)).status_code == 200


# ---- usage retention ------------------------------------------------------------------------


def add_usage(owner_url: str, client_id: str, days_ago: int, requests: int = 1) -> None:
    with psycopg.connect(owner_url, autocommit=True) as conn:
        with conn.transaction():
            conn.execute("SELECT set_config('memcisive.client_id', %s, true)", (client_id,))
            conn.execute(
                "INSERT INTO client_usage (client_id, day, operation, model, requests) "
                "VALUES (%s, (now() AT TIME ZONE 'utc')::date - %s, 'embed', 'm', %s)",
                (client_id, days_ago, requests))


@pytest.fixture
def usage(store, owner_database_url):
    for client_id in ("alice", "bob"):
        store.create(client_id)
        for days_ago in (0, 61, 399, 400, 401, 900):
            add_usage(owner_database_url, client_id, days_ago)


def today():
    return datetime.now(UTC).date()


def remaining(client_id: str) -> int:
    rows = usage_report(today() - timedelta(days=1000), today(), client_id, daily=True)
    return len(rows)


def test_prune_usage_keeps_the_last_days_of_every_client(usage):
    assert prune_usage(400, dry_run=True).rows == 4  # 401 and 900 days ago, two clients
    assert remaining("alice") == 6
    pruned = prune_usage(400)
    assert (pruned.rows, pruned.cutoff) == (4, today() - timedelta(days=400))
    assert remaining("alice") == remaining("bob") == 4
    assert prune_usage(400).rows == 0


def test_prune_usage_keeps_at_least_two_months(usage):
    with pytest.raises(ValueError, match=f"at least {MIN_KEEP_DAYS}"):
        prune_usage(MIN_KEEP_DAYS - 1)
    assert prune_usage(MIN_KEEP_DAYS).rows == 8  # all but today and 61 days ago
    assert remaining("alice") == 2


def test_prune_usage_command(usage, capsys):
    assert run(["prune-usage", "--dry-run"]) == 0
    assert capsys.readouterr().out.startswith(
        f"Would delete 4 usage record(s) of days before {today() - timedelta(days=400)} (UTC)")
    assert run(["prune-usage", "--keep-days", "100"]) == 0
    assert capsys.readouterr().out.startswith("Deleted 8 usage record(s)")  # 4 per client
    assert run(["prune-usage", "--keep-days", "10"]) == 1
    assert "at least 62" in capsys.readouterr().err
