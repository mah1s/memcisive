"""Command line interface: run the server and manage API clients.

    memai                         run the server (same as `memai serve`)
    memai create-client ID        add a client and print its key once
    memai list-clients            show clients (never keys)
    memai rotate-key ID           add a new key; the old one keeps working
    memai revoke-old-keys ID      revoke all but the newest key
    memai disable-client ID       reject the client's keys
    memai enable-client ID        accept them again
    memai delete-client ID --yes  delete a client, its keys and all its memories

    memai signing-key generate    print a new token-signing private key (PEM)
    memai signing-key info        show the configured signing keys' ids

    memai db upgrade              apply database migrations
    memai db status               show the schema revision, role and embedding queue

    memai worker                  embed new memories with Bedrock (runs until stopped)
    memai reembed --failed        queue failed memories again (or --other-model)
    memai usage                   Bedrock usage per client (--client, --since, --daily)
    memai bedrock check           embed one sentence to test the Bedrock settings
    memai eval                    measure search quality on a data set (calls Bedrock)

Clients live in PostgreSQL (MEMAI_DATABASE_URL), shared by every memai server;
changes apply to new token requests immediately. Already-issued tokens stay
valid until they expire, unless MEMAI_TOKEN_STRICT is on.
"""

import argparse
import logging
from datetime import UTC, date, datetime
import signal
import sys
import threading

import psycopg
from psycopg_pool import PoolTimeout

from mem_ai import db
from mem_ai.auth import get_client_store
from mem_ai.auth.signing_keys import generate_private_key_pem, get_keyring
from mem_ai.config import get_embedding_model, get_worker_concurrency
from mem_ai.memories.jobs import JobAdmin
from mem_ai.usage import usage_report
from mem_ai.embeddings import EmbeddingError, check, get_embedder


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

    delete = sub.add_parser(
        "delete-client", help="permanently delete a client, its keys and all its memories"
    )
    delete.add_argument("client_id")
    delete.add_argument(
        "--yes", action="store_true", help="confirm; required, since this can't be undone"
    )

    signing = sub.add_parser("signing-key", help="manage token-signing keys")
    signing_sub = signing.add_subparsers(dest="signing_command", required=True)
    signing_sub.add_parser(
        "generate",
        help="print a new RSA private key (PEM) to stdout; store it in your secrets manager",
    )
    signing_sub.add_parser("info", help="show the ids of the configured signing keys")

    database = sub.add_parser("db", help="manage the database schema")
    database_sub = database.add_subparsers(dest="db_command", required=True)
    database_sub.add_parser("upgrade", help="apply all pending migrations")
    database_sub.add_parser("status", help="show the schema revision and the connected role")

    worker = sub.add_parser("worker", help="embed new memories with Bedrock (runs until stopped)")
    worker.add_argument(
        "--concurrency", type=int, default=None,
        help="memories embedded at the same time (default: MEMAI_WORKER_CONCURRENCY or 4)",
    )

    reembed = sub.add_parser("reembed", help="queue memories to be embedded again")
    which = reembed.add_mutually_exclusive_group(required=True)
    which.add_argument("--failed", action="store_true",
                       help="memories whose embedding failed, with fresh attempts")
    which.add_argument("--other-model", action="store_true",
                       help="memories embedded with a model other than MEMAI_EMBEDDING_MODEL")
    reembed.add_argument("--client", metavar="ID", help="only this client's memories")

    usage = sub.add_parser("usage", help="show Bedrock usage per client")
    usage.add_argument("--client", metavar="ID", help="only this client")
    usage.add_argument("--since", type=_date, metavar="YYYY-MM-DD",
                       help="first day, UTC (default: first day of this month)")
    usage.add_argument("--until", type=_date, metavar="YYYY-MM-DD",
                       help="last day, UTC (default: today)")
    usage.add_argument("--daily", action="store_true", help="one line per day")

    bedrock = sub.add_parser("bedrock", help="check the Amazon Bedrock connection")
    bedrock_sub = bedrock.add_subparsers(dest="bedrock_command", required=True)
    bedrock_check = bedrock_sub.add_parser(
        "check", help="embed one sentence to test the API key, region and model access"
    )
    bedrock_check.add_argument("--text", default=_CHECK_TEXT, help="text to embed")

    evaluate = sub.add_parser(
        "eval", help="measure search quality on a data set, live (calls Bedrock, billed)"
    )
    evaluate.add_argument("--set", dest="eval_set", metavar="PATH",
                          help="data set (JSON; default: the built-in set)")
    evaluate.add_argument("--limit", type=int, default=10,
                          help="results per query (default 10)")

    return parser


def _db_command(command: str) -> None:
    if command == "upgrade":
        db.upgrade()
        print(f"Database is at the latest schema revision ({db.head_revision()}).")
    elif command == "status":
        current, head = db.current_revision(), db.head_revision()
        role = db.current_role()
        print(f"current  {current or '(not migrated)'}")
        print(f"latest   {head}")
        print(
            f"role     {role.name} (superuser: {_yes_no(role.superuser)}, "
            f"bypass RLS: {_yes_no(role.bypass_rls)})"
        )
        if current != head:
            print("Run: memai db upgrade")
        else:
            _print_queue()
        if problem := db.role_problem(role):
            print(f"warning: {problem}")


# A job nobody has picked up for this long suggests that no worker is running.
_STALE_QUEUE_SECONDS = 300


def _print_queue() -> None:
    stats = JobAdmin(db.get_pool()).stats()
    line = f"queue    {stats.waiting} waiting ({stats.due} due now), {stats.failed} failed"
    if stats.oldest_unclaimed_seconds is not None:
        line += f"; oldest unclaimed {_duration(stats.oldest_unclaimed_seconds)}"
    print(line)
    if (stats.oldest_unclaimed_seconds or 0) > _STALE_QUEUE_SECONDS:
        print("warning: memories have waited over 5 minutes for embedding. "
              "Is `memai worker` running?")
    if stats.failed:
        print("Failed memories can be queued again with: memai reembed --failed")


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date (YYYY-MM-DD): {value!r}") from None


def _reembed(failed: bool, client_id: str | None) -> None:
    if client_id is not None:
        get_client_store().get(client_id)  # fail clearly if it doesn't exist
    admin = JobAdmin(db.get_pool())
    if failed:
        n = admin.retry_failed(client_id)
        what = "failed"
    else:
        model = get_embedding_model()
        n = admin.queue_other_models(model, client_id)
        what = f"embedded with a model other than {model}"
    noun = "memory" if n == 1 else "memories"
    print(f"Queued {n} {noun} ({what}) for embedding.")
    if n:
        print("`memai worker` will embed them; check progress with: memai db status")


def _print_usage(client_id: str | None, since: date | None, until: date | None,
                 daily: bool) -> None:
    today = datetime.now(UTC).date()
    until = until or today
    since = since or until.replace(day=1)
    rows = usage_report(since, until, client_id, daily)
    print(f"Usage {since} to {until} (UTC)")
    if not rows:
        print("No usage in this period.")
        return
    header = ["client", *(["day"] if daily else []), "operation", "model",
              "requests", "input tokens", "output tokens"]
    table = [
        [r.client_id, *([str(r.day)] if daily else []), r.operation, r.model,
         f"{r.requests:,}", f"{r.input_tokens:,}", f"{r.output_tokens:,}"]
        for r in rows
    ]
    blanks = [""] * (len(header) - 4)
    table.append(["total", *blanks, f"{sum(r.requests for r in rows):,}",
                  f"{sum(r.input_tokens for r in rows):,}", f"{sum(r.output_tokens for r in rows):,}"])
    widths = [max(len(row[i]) for row in [header, *table]) for i in range(len(header))]
    numeric = range(len(header) - 3, len(header))
    for row in [header, *table]:
        print("  ".join(
            cell.rjust(widths[i]) if i in numeric else cell.ljust(widths[i])
            for i, cell in enumerate(row)
        ).rstrip())


def _run_worker(concurrency: int | None) -> int:
    from mem_ai.worker import Worker, check_startup, get_embedding_jobs

    if concurrency is None:
        concurrency = get_worker_concurrency()
    if not 1 <= concurrency <= 32:
        raise ValueError(f"--concurrency must be between 1 and 32; got {concurrency}.")
    embedder = get_embedder()  # Bedrock settings first: no need to wait for the database
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # not one line per Bedrock call
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with embedder:
        check_startup()
        print(
            f"memai worker: {embedder.model} in {embedder.region}, concurrency {concurrency}. "
            "Ctrl+C to stop.",
            flush=True,
        )
        Worker(get_embedding_jobs(), embedder, concurrency).run(stop)
    print("memai worker stopped.")
    return 0


_CHECK_TEXT = "memai connection check: the user prefers green tea."


def _bedrock_check(text: str) -> int:
    with get_embedder() as embedder:
        print(f"region   {embedder.region}")
        print(f"model    {embedder.model}", flush=True)  # before any error on stderr
        try:
            embedding, seconds = check(embedder, text)
        except EmbeddingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            if exc.kind == "configuration":
                print(
                    "Check MEMAI_BEDROCK_API_KEY (not expired), MEMAI_BEDROCK_REGION, and that "
                    "the key's account has access to this model in this region.",
                    file=sys.stderr,
                )
            return 1
    print(f"vector   {len(embedding.vector)} dimensions")
    print(f"tokens   {embedding.input_tokens}")
    print(f"time     {seconds:.2f} s")
    print("Bedrock is reachable and can embed text.")
    return 0


def _run_eval(path: str | None, limit: int) -> int:
    from mem_ai.evals.search import read_eval_set, run_search_eval

    eval_set = read_eval_set(path)  # before Bedrock: a broken set costs nothing
    with get_embedder() as embedder:
        print(f"eval set  {path or 'built-in'}: {len(eval_set.memories)} memories, "
              f"{len(eval_set.queries)} queries")
        print(f"model     {embedder.model} in {embedder.region}", flush=True)
        try:
            embedder.embed(_CHECK_TEXT)  # fail fast and clearly, before storing anything
            report = run_search_eval(eval_set, embedder, limit)
        except EmbeddingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("Check the settings with: memai bedrock check", file=sys.stderr)
            return 1
    print(f"embedded  {report.memories} memories in {report.embed_seconds:.1f} s\n")

    print(f"{'kind':<11} {'queries':>7}  {'hit@1':>7}  {'hit@3':>7}  {'MRR':>5}")
    for kind, s in report.scores().items():
        print(f"{kind:<11} {s.queries:>7}  {f'{s.hit1}/{s.queries}':>7}  "
              f"{f'{s.hit3}/{s.queries}':>7}  {s.mrr:>5.2f}")

    if report.misses:
        print(f"\nNot first ({len(report.misses)}):")
        for r in report.misses:
            where = f"#{r.rank}" if r.rank else f"not in top {limit}"
            first = r.found[0] if r.found else "nothing"
            print(f"  {where:<14} {r.query.query!r}: expected {', '.join(sorted(r.query.expect))}; "
                  f"first {first}")
    if keyword := sum(1 for r in report.results if r.mode == "keyword"):
        print(f"\nwarning: {keyword} queries could not be embedded and used keyword search.")
    cost = "; ".join(f"{u.operation} {u.requests} requests, {u.input_tokens:,} tokens"
                     for u in report.usage)
    print(f"\nusage     {cost or 'none'} (not kept: deleted with the eval client)")
    return 0


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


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

    try:
        match args.command:
            case "signing-key":  # needs no database
                _signing_key_command(args.signing_command)
                return 0
            case "db":
                _db_command(args.db_command)
                return 0
            case "bedrock":  # needs no database
                return _bedrock_check(args.text)
            case "eval":
                return _run_eval(args.eval_set, args.limit)
            case "worker":
                return _run_worker(args.concurrency)
            case "reembed":
                _reembed(args.failed, args.client)
                return 0
            case "usage":
                _print_usage(args.client, args.since, args.until, args.daily)
                return 0
        store = get_client_store()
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
                    print("No clients yet. Create one with: memai create-client <client-id>")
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
            case "delete-client":
                store.get(args.client_id)  # fail clearly if it doesn't exist
                if not args.yes:
                    print(
                        f"error: this permanently deletes {args.client_id!r}, its keys and all "
                        "its memories. Run again with --yes to confirm.",
                        file=sys.stderr,
                    )
                    return 1
                n = store.delete(args.client_id)
                noun = "memory" if n == 1 else "memories"
                print(f"Deleted {args.client_id!r}, its keys and {n} {noun}.")
                print(
                    "Access tokens already issued to it stay valid until they expire, "
                    "but can no longer read or add memories. The id can't be reused."
                )
    except (psycopg.OperationalError, PoolTimeout) as exc:
        print(f"error: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, OSError, psycopg.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close_pools()
    return 0


def main() -> None:
    sys.exit(run())
