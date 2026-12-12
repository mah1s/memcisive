"""Command line interface: run the server and manage API clients.

    memai                         run the server (same as `memai serve`)
    memai create-client ID        add a client and print its key once
    memai list-clients            show clients (never keys)
    memai rotate-key ID           add a new key; the old one keeps working
    memai revoke-old-keys ID      revoke all but the newest key
    memai disable-client ID       reject the client's keys
    memai enable-client ID        accept them again

    memai signing-key generate    print a new token-signing private key (PEM)
    memai signing-key info        show the configured signing keys' ids

Clients live in a SQLite database (MEMAI_AUTH_DB, default auth.db); changes
apply to new token requests immediately. Already-issued tokens stay valid until
they expire, unless MEMAI_TOKEN_STRICT is on.
"""

import argparse
import sqlite3
import sys

from mem_ai.auth import get_client_store
from mem_ai.auth.signing_keys import generate_private_key_pem, get_keyring


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memai", description="Memory for AI agents.")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the API server (default)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8282)

    create = sub.add_parser("create-client", help="add a client and print its key")
    create.add_argument("client_id")
    create.add_argument(
        "--scopes",
        help="comma-separated scopes (default: memory:read,memory:write)",
    )

    sub.add_parser("list-clients", help="list clients")

    for name, help_text in [
        ("rotate-key", "add a new key to a client; old keys keep working"),
        ("revoke-old-keys", "revoke all but a client's newest key"),
        ("disable-client", "reject a client's keys"),
        ("enable-client", "accept a client's keys again"),
    ]:
        sub.add_parser(name, help=help_text).add_argument("client_id")

    signing = sub.add_parser("signing-key", help="manage token-signing keys")
    signing_sub = signing.add_subparsers(dest="signing_command", required=True)
    signing_sub.add_parser(
        "generate",
        help="print a new RSA private key (PEM) to stdout; store it in your secrets manager",
    )
    signing_sub.add_parser("info", help="show the ids of the configured signing keys")

    return parser


def _print_key(client_id: str, key: str) -> None:
    print(f"API key for {client_id!r} (shown once, store it securely):\n")
    print(f"  {key}\n")
    print("Exchange it for an access token with:")
    print(f"  curl -X POST <memai-url>/v1/auth/token -H 'Authorization: Bearer {key[:10]}...'")


def _signing_key_command(command: str) -> None:
    if command == "generate":
        # Only the PEM goes to stdout, so `memai signing-key generate > key.pem` works.
        print(generate_private_key_pem(), end="")
        print(
            "Store this as MEMAI_SIGNING_KEY (or a file referenced by MEMAI_SIGNING_KEY_FILE). "
            "Do not commit it.",
            file=sys.stderr,
        )
    elif command == "info":
        keyring = get_keyring()
        print(f"active    {keyring.active.kid}")
        for kid in keyring.keys:
            if kid != keyring.active.kid:
                print(f"previous  {kid}")


def run(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    store = get_client_store()

    try:
        match args.command:
            case None | "serve":
                from mem_ai.main import serve

                serve(
                    host=getattr(args, "host", "127.0.0.1"),
                    port=getattr(args, "port", 8282),
                )
            case "create-client":
                scopes = (
                    [s.strip() for s in args.scopes.split(",") if s.strip()]
                    if args.scopes
                    else None
                )
                _print_key(args.client_id, store.create(args.client_id, scopes))
            case "list-clients":
                clients = store.all()
                if not clients:
                    print(f"No clients in {store.path}")
                for c in clients:
                    state = "active" if c.active else "disabled"
                    n_keys, last_used = store.key_summary(c.id)
                    print(
                        f"{c.id:<24} {state:<9} keys={n_keys} "
                        f"scopes={','.join(c.scopes)} created={c.created_at} "
                        f"last_used={last_used or 'never'}"
                    )
            case "rotate-key":
                _print_key(args.client_id, store.rotate_key(args.client_id))
                print("\nOld keys still work. After the client switches, run:")
                print(f"  memai revoke-old-keys {args.client_id}")
            case "revoke-old-keys":
                n = store.revoke_old_keys(args.client_id)
                print(f"Revoked {n} old key(s) of {args.client_id!r}.")
            case "disable-client":
                store.set_active(args.client_id, False)
                print(f"Disabled {args.client_id!r}.")
            case "enable-client":
                store.set_active(args.client_id, True)
                print(f"Enabled {args.client_id!r}.")
            case "signing-key":
                _signing_key_command(args.signing_command)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    sys.exit(run())
