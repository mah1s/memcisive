import pytest

from mem_ai.auth import ClientStore
from mem_ai.cli import run


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "auth.db"
    monkeypatch.setenv("MEMAI_AUTH_DB", str(path))
    return path


def _printed_key(out: str) -> str:
    return next(w for w in out.split() if w.startswith("memai_") and not w.endswith("..."))


def test_create_client_prints_working_key(db_path, capsys):
    assert run(["create-client", "agent", "--scopes", "memory:read"]) == 0
    key = _printed_key(capsys.readouterr().out)
    client = ClientStore(db_path).authenticate(key)
    assert client is not None
    assert client.id == "agent"
    assert client.scopes == ["memory:read"]


def test_duplicate_client_is_an_error(db_path, capsys):
    run(["create-client", "agent"])
    assert run(["create-client", "agent"]) == 1
    assert "already exists" in capsys.readouterr().err


def test_list_disable_enable(db_path, capsys):
    run(["create-client", "agent"])
    capsys.readouterr()

    assert run(["disable-client", "agent"]) == 0
    run(["list-clients"])
    out = capsys.readouterr().out
    assert "disabled" in out and "keys=1" in out and "last_used=never" in out

    assert run(["enable-client", "agent"]) == 0
    run(["list-clients"])
    assert "active" in capsys.readouterr().out


def test_rotate_and_revoke(db_path, capsys):
    run(["create-client", "agent"])
    old = _printed_key(capsys.readouterr().out)
    assert run(["rotate-key", "agent"]) == 0
    new = _printed_key(capsys.readouterr().out)

    assert run(["revoke-old-keys", "agent"]) == 0
    assert "Revoked 1" in capsys.readouterr().out
    store = ClientStore(db_path)
    assert store.authenticate(old) is None
    assert store.authenticate(new) is not None


def test_unknown_client_is_an_error(db_path, capsys):
    assert run(["rotate-key", "nobody"]) == 1
    assert "No client" in capsys.readouterr().err


def test_serve_without_clients_is_an_error(db_path, capsys):
    assert run([]) == 1
    assert "No active clients" in capsys.readouterr().err


def test_signing_key_generate_prints_usable_pem(capsys, monkeypatch):
    from mem_ai.auth.signing_keys import get_keyring

    assert run(["signing-key", "generate"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("-----BEGIN PRIVATE KEY-----")
    assert "MEMAI_SIGNING_KEY" in captured.err  # guidance on stderr, PEM alone on stdout

    monkeypatch.setenv("MEMAI_SIGNING_KEY", captured.out)
    assert get_keyring().active.public_key.key_size == 3072


def test_signing_key_info(capsys, monkeypatch):
    from mem_ai.auth.signing_keys import get_keyring

    assert run(["signing-key", "info"]) == 0
    assert capsys.readouterr().out.split() == ["active", get_keyring().active.kid]

    monkeypatch.delenv("MEMAI_SIGNING_KEY")
    assert run(["signing-key", "info"]) == 1
    assert "No signing key" in capsys.readouterr().err
