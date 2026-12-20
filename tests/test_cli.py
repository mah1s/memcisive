from memcisive import db
from memcisive.auth import get_client_store
from memcisive.cli import run
from memcisive.memories.store import get_memory_store


def _printed_key(out: str) -> str:
    return next(w for w in out.split() if w.startswith("memcisive_") and not w.endswith("..."))


def test_create_client_prints_working_key(capsys):
    assert run(["create-client", "agent", "--scopes", "memory:read"]) == 0
    key = _printed_key(capsys.readouterr().out)
    client = get_client_store().authenticate(key)
    assert client is not None
    assert client.id == "agent"
    assert client.scopes == ["memory:read"]


def test_duplicate_client_is_an_error(capsys):
    run(["create-client", "agent"])
    assert run(["create-client", "agent"]) == 1
    assert "already exists" in capsys.readouterr().err


def test_list_disable_enable(capsys):
    run(["create-client", "agent"])
    capsys.readouterr()

    assert run(["disable-client", "agent"]) == 0
    run(["list-clients"])
    out = capsys.readouterr().out
    assert "disabled" in out and "keys=1" in out and "last_used=never" in out

    assert run(["enable-client", "agent"]) == 0
    run(["list-clients"])
    assert "active" in capsys.readouterr().out


def test_rotate_and_revoke(capsys):
    run(["create-client", "agent"])
    old = _printed_key(capsys.readouterr().out)
    assert run(["rotate-key", "agent"]) == 0
    new = _printed_key(capsys.readouterr().out)

    assert run(["revoke-old-keys", "agent"]) == 0
    assert "Revoked 1" in capsys.readouterr().out
    store = get_client_store()
    assert store.authenticate(old) is None
    assert store.authenticate(new) is not None


def test_unknown_client_is_an_error(capsys):
    assert run(["rotate-key", "nobody"]) == 1
    assert "No client" in capsys.readouterr().err
    assert run(["delete-client", "nobody", "--yes"]) == 1
    assert "No client" in capsys.readouterr().err


def test_delete_client_needs_confirmation_and_removes_everything(capsys):
    run(["create-client", "agent"])
    key = _printed_key(capsys.readouterr().out)
    run(["create-client", "other"])
    get_memory_store().create("agent", "one")
    get_memory_store().create("agent", "two")
    get_memory_store().create("other", "kept")

    assert run(["delete-client", "agent"]) == 1  # without --yes: nothing happens
    assert "--yes" in capsys.readouterr().err
    assert get_client_store().authenticate(key) is not None

    assert run(["delete-client", "agent", "--yes"]) == 0
    assert "and 2 memories" in capsys.readouterr().out
    store = get_client_store()
    assert [c.id for c in store.all()] == ["other"]
    assert store.authenticate(key) is None
    assert get_memory_store().list("agent", limit=10).memories == []
    assert len(get_memory_store().list("other", limit=10).memories) == 1
    # The id is never reused: the deleted client's tokens may still be valid.
    assert run(["create-client", "agent"]) == 1
    assert "can't be reused" in capsys.readouterr().err
    assert [c.id for c in get_client_store().all()] == ["other"]


def test_serve_starts_without_clients(monkeypatch, caplog):
    started = []
    monkeypatch.setattr("memcisive.main.uvicorn.Server.run",
                        lambda self: started.append((self.config.host, self.config.port)))
    with caplog.at_level("WARNING", logger="memcisive.main"):
        assert run([]) == 0
    assert started == [("127.0.0.1", 8282)]
    assert "No active clients yet" in caplog.text


def test_signing_key_generate_prints_usable_pem(capsys, monkeypatch):
    from memcisive.auth.signing_keys import get_keyring

    assert run(["signing-key", "generate"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("-----BEGIN PRIVATE KEY-----")
    assert "MEMCISIVE_SIGNING_KEY" in captured.err  # guidance on stderr, PEM alone on stdout

    monkeypatch.setenv("MEMCISIVE_SIGNING_KEY", captured.out)
    assert get_keyring().active.public_key.key_size == 3072


def test_signing_key_info(capsys, monkeypatch):
    from memcisive.auth.signing_keys import get_keyring

    assert run(["signing-key", "info"]) == 0
    assert capsys.readouterr().out.split() == ["active", get_keyring().active.kid]

    monkeypatch.delenv("MEMCISIVE_SIGNING_KEY")
    assert run(["signing-key", "info"]) == 1
    assert "No signing key" in capsys.readouterr().err


def test_db_status_and_upgrade(capsys):
    assert run(["db", "status"]) == 0
    out = capsys.readouterr().out
    assert f"current  {db.head_revision()}" in out and "Run:" not in out
    assert "memcisive_app (superuser: no, bypass RLS: no, owns the tables: no)" in out
    assert "warning" not in out

    assert run(["db", "upgrade"]) == 0
    out = capsys.readouterr().out
    assert "latest schema revision" in out
    assert "Runtime role 'memcisive_app' may read and write rows of every table." in out


def test_db_status_warns_about_the_owner(capsys, monkeypatch, owner_database_url):
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", owner_database_url)
    assert run(["db", "status"]) == 0
    out = capsys.readouterr().out
    assert "owns the tables: yes" in out and "warning:" in out
    assert "MEMCISIVE_MIGRATION_DATABASE_URL" in out


def test_db_status_warns_about_a_superuser(capsys, monkeypatch, admin_database_url):
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", admin_database_url)
    assert run(["db", "status"]) == 0
    out = capsys.readouterr().out
    assert "superuser: yes" in out and "warning:" in out


def test_unreachable_database_is_a_clear_error(capsys, monkeypatch):
    monkeypatch.setenv("MEMCISIVE_DATABASE_URL", "postgresql://memcisive:memcisive@127.0.0.1:1/memcisive")
    monkeypatch.setattr(db, "POOL_TIMEOUT_SECONDS", 1)
    assert run(["list-clients"]) == 1
    assert "cannot reach the database" in capsys.readouterr().err


def test_signing_key_commands_need_no_database(capsys, monkeypatch):
    monkeypatch.delenv("MEMCISIVE_DATABASE_URL")
    assert run(["signing-key", "info"]) == 0
