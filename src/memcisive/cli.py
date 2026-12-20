"""Command line interface: run the server and manage API clients.

    memcisive                         run the server (same as `memcisive serve`)
    memcisive create-client ID        add a client and print its key once
    memcisive list-clients            show clients (never keys)
    memcisive rotate-key ID           add a new key; the old one keeps working
    memcisive revoke-old-keys ID      revoke all but the newest key
    memcisive disable-client ID       reject the client's keys
    memcisive enable-client ID        accept them again
    memcisive delete-client ID --yes  delete a client, its keys and all its memories
    memcisive set-limits ID [...]     show or change a client's rate limits and quotas

    memcisive signing-key generate    print a new token-signing private key (PEM)
    memcisive signing-key info        show the configured signing keys' ids

    memcisive db upgrade              apply database migrations (as the owner role), then
                                  give the runtime role access to the tables
    memcisive db status               show the schema revision, role and embedding queue

    memcisive worker                  embed new memories with Bedrock (runs until stopped)
    memcisive reembed --failed        queue failed memories again (or --other-model)
    memcisive usage                   Bedrock and LLM usage per client (--client, --since, --daily)
    memcisive prune-usage             delete usage older than --keep-days (default 400; --dry-run)
    memcisive bedrock check           embed one sentence to test the Bedrock settings
                                  (--rerank: rank two sentences instead; --all: both)
    memcisive llm check               ask the LLM one question to test the Anthropic API settings
    memcisive eval                    measure search quality on a data set (calls Bedrock)
                                  (--context: condensing and injection resistance; calls the LLM too)

Clients live in PostgreSQL (MEMCISIVE_DATABASE_URL), shared by every memcisive server;
changes apply to new token requests immediately. Already-issued tokens stay
valid until they expire, unless MEMCISIVE_TOKEN_STRICT is on.
"""

import argparse
import logging
from datetime import UTC, date, datetime
import signal
import sys
import threading

import psycopg
from psycopg_pool import PoolTimeout

from memcisive import db
from memcisive.auth import get_client_store
from memcisive.auth.signing_keys import generate_private_key_pem, get_keyring
from memcisive.config import get_embedding_model, get_worker_concurrency
from memcisive.memories.jobs import JobAdmin
from memcisive.usage import DEFAULT_KEEP_DAYS, MIN_KEEP_DAYS, prune_usage, usage_report
from memcisive import llm, rerank
from memcisive.bedrock import BedrockError
from memcisive.embeddings import EmbeddingError, check, get_embedder
from memcisive.llm import LLMError, get_llm
from memcisive.rerank import RerankError, get_reranker

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memcisive", description="Memory for AI agents.")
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

    set_limits = sub.add_parser(
        "set-limits", help="show (no options) or change a client's rate limits and quotas")
    set_limits.add_argument("client_id")
    for flag, what in [("--rate", "requests per minute"),
                       ("--context-rate", "/context requests per minute")]:
        set_limits.add_argument(flag, metavar="N|off|default",
                                help=f"{what}; off = no limit, default = the server's setting")
    for flag, what in [("--max-memories", "stored memories"),
                       ("--embed-tokens", "embedding tokens per month"),
                       ("--condense-tokens", "LLM tokens for condensing per month")]:
        set_limits.add_argument(flag, metavar="N|none", help=f"quota: {what}; none = no quota")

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
        help="memories embedded at the same time (default: MEMCISIVE_WORKER_CONCURRENCY or 4)",
    )

    reembed = sub.add_parser("reembed", help="queue memories to be embedded again")
    which = reembed.add_mutually_exclusive_group(required=True)
    which.add_argument("--failed", action="store_true",
                       help="memories whose embedding failed, with fresh attempts")
    which.add_argument("--other-model", action="store_true",
                       help="memories embedded with a model other than MEMCISIVE_EMBEDDING_MODEL")
    reembed.add_argument("--client", metavar="ID", help="only this client's memories")

    usage = sub.add_parser("usage", help="show Bedrock usage per client")
    usage.add_argument("--client", metavar="ID", help="only this client")
    usage.add_argument("--since", type=_date, metavar="YYYY-MM-DD",
                       help="first day, UTC (default: first day of this month)")
    usage.add_argument("--until", type=_date, metavar="YYYY-MM-DD",
                       help="last day, UTC (default: today)")
    usage.add_argument("--daily", action="store_true", help="one line per day")

    prune = sub.add_parser("prune-usage", help="delete old usage records")
    prune.add_argument("--keep-days", type=int, default=DEFAULT_KEEP_DAYS, metavar="N",
                       help=f"keep the last N days, UTC (default {DEFAULT_KEEP_DAYS}, "
                       f"at least {MIN_KEEP_DAYS})")
    prune.add_argument("--dry-run", action="store_true", help="only count what would go")

    bedrock = sub.add_parser("bedrock", help="check the Amazon Bedrock connection")
    bedrock_sub = bedrock.add_subparsers(dest="bedrock_command", required=True)
    bedrock_check = bedrock_sub.add_parser(
        "check", help="embed one sentence to test the API key, region and model access"
    )
    bedrock_check.add_argument("--text", default=_CHECK_TEXT, help="text to embed")
    bedrock_check.add_argument("--rerank", action="store_true",
                               help="check the rerank model (MEMCISIVE_RERANK_MODEL) instead")
    bedrock_check.add_argument("--all", action="store_true",
                               help="check both embedding and reranking")

    llm_parser = sub.add_parser("llm", help="check the Anthropic API connection (condensing)")
    llm_sub = llm_parser.add_subparsers(dest="llm_command", required=True)
    llm_sub.add_parser(
        "check", help="ask the LLM one question to test the API key, model and inference geo"
    )

    evaluate = sub.add_parser(
        "eval", help="measure search (or, with --context, condensing) quality on a data set, "
        "live (calls Bedrock and with --context the LLM; billed)"
    )
    evaluate.add_argument("--set", dest="eval_set", metavar="PATH",
                          help="data set (JSON; default: the built-in set)")
    evaluate.add_argument("--limit", type=int, default=None,
                          help="results per query (default 10; with --context, memories "
                          "condensed per query, default 20)")
    evaluate.add_argument("--rerank", action="store_true",
                          help="also score search's candidates reranked (MEMCISIVE_RERANK_MODEL)")
    evaluate.add_argument("--context", action="store_true",
                          help="evaluate /v1/memories/context instead: condensing and prompt "
                          "injection, on the built-in context set (always reranked)")
    evaluate.add_argument("--max-tokens", type=int, default=None,
                          help="with --context: the context budget (default 500)")

    return parser


def _db_command(command: str) -> None:
    if command == "upgrade":
        runtime = db.upgrade()
        print(f"Database is at the latest schema revision ({db.head_revision()}).")
        if runtime:
            print(f"Runtime role {runtime!r} may read and write rows of every table.")
    elif command == "status":
        current, head = db.current_revision(), db.head_revision()
        role = db.current_role()
        print(f"current  {current or '(not migrated)'}")
        print(f"latest   {head}")
        print(
            f"role     {role.name} (superuser: {_yes_no(role.superuser)}, "
            f"bypass RLS: {_yes_no(role.bypass_rls)}, owns the tables: "
            f"{_yes_no(role.owns_tables)})"
        )
        if current != head:
            print("Run: memcisive db upgrade")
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
              "Is `memcisive worker` running?")
    if stats.failed:
        print("Failed memories can be queued again with: memcisive reembed --failed")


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
        print("`memcisive worker` will embed them; check progress with: memcisive db status")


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
    from memcisive.worker import Worker, check_startup, get_embedding_jobs

    if concurrency is None:
        concurrency = get_worker_concurrency()
    if not 1 <= concurrency <= 32:
        raise ValueError(f"--concurrency must be between 1 and 32; got {concurrency}.")
    embedder = get_embedder()  # Bedrock settings first: no need to wait for the database
    from memcisive import logs

    logs.configure()  # MEMCISIVE_LOG_FORMAT / MEMCISIVE_LOG_LEVEL
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with embedder:
        check_startup()
        from memcisive import metrics

        metrics.start("worker")  # if MEMCISIVE_METRICS_PORT is set
        logger.info("memcisive worker started: %s in %s, concurrency %d. Ctrl+C to stop.",
                    embedder.model, embedder.region, concurrency)
        Worker(get_embedding_jobs(), embedder, concurrency).run(stop)
    logger.info("memcisive worker stopped.")
    return 0


_CHECK_TEXT = "memcisive connection check: the user prefers green tea."


def _bedrock_checks(args: argparse.Namespace) -> int:
    checks = []
    if args.all or not args.rerank:
        checks.append(lambda: _bedrock_check(args.text))
    if args.all or args.rerank:
        checks.append(_rerank_check)
    failed = 0
    for i, run_check in enumerate(checks):
        if i:
            print()
        failed += run_check()
    return 1 if failed else 0


def _bedrock_failed(exc: BedrockError) -> int:
    print(f"error: {exc}", file=sys.stderr)
    if exc.kind == "configuration":
        print(
            "Check MEMCISIVE_BEDROCK_API_KEY (not expired), MEMCISIVE_BEDROCK_REGION, and that "
            "the key's account has access to this model in this region.",
            file=sys.stderr,
        )
    return 1


def _bedrock_check(text: str) -> int:
    with get_embedder() as embedder:
        print(f"region   {embedder.region}")
        print(f"model    {embedder.model}", flush=True)  # before any error on stderr
        try:
            embedding, seconds = check(embedder, text)
        except EmbeddingError as exc:
            return _bedrock_failed(exc)
    print(f"vector   {len(embedding.vector)} dimensions")
    print(f"tokens   {embedding.input_tokens}")
    print(f"time     {seconds:.2f} s")
    print("Bedrock is reachable and can embed text.")
    return 0


def _rerank_check() -> int:
    with get_reranker() as reranker:
        print(f"region   {reranker.region}")
        print(f"rerank   {reranker.model}", flush=True)
        try:
            ranking, seconds = rerank.check(reranker)
        except RerankError as exc:
            return _bedrock_failed(exc)
    best = ranking.results[0]
    print(f"ranking  best #{best.index + 1} of {len(rerank.CHECK_DOCUMENTS)} "
          f"(relevance {best.score:.2f}), {ranking.search_units} search unit(s)")
    print(f"time     {seconds:.2f} s")
    if best.index != 1:
        print("warning: the sentence that answers the query did not rank first.")
    print("Bedrock is reachable and can rerank text.")
    return 0


def _llm_check() -> int:
    with get_llm() as client:
        print(f"model    {client.model}")
        print(f"geo      {client.inference_geo or 'anywhere (MEMCISIVE_LLM_INFERENCE_GEO not set)'}",
              flush=True)
        try:
            completion, seconds = llm.check(client)
        except LLMError as exc:
            print(f"error: {exc}", file=sys.stderr)
            if exc.kind == "configuration":
                print("Check MEMCISIVE_ANTHROPIC_API_KEY (valid, with credit), MEMCISIVE_LLM_MODEL "
                      "and MEMCISIVE_LLM_INFERENCE_GEO.", file=sys.stderr)
            return 1
    print(f"reply    {completion.text.strip()[:40]!r} ({completion.stop_reason})")
    print(f"tokens   {completion.input_tokens} in, {completion.output_tokens} out")
    print(f"time     {seconds:.2f} s")
    print("The Anthropic API is reachable and the LLM answers.")
    return 0


def _run_eval(path: str | None, limit: int, with_rerank: bool = False) -> int:
    from contextlib import ExitStack

    from memcisive.evals.search import misses, read_eval_set, run_search_eval, scores

    eval_set = read_eval_set(path)  # before Bedrock: a broken set costs nothing
    with ExitStack() as stack:
        embedder = stack.enter_context(get_embedder())
        reranker = stack.enter_context(get_reranker()) if with_rerank else None
        print(f"eval set  {path or 'built-in'}: {len(eval_set.memories)} memories, "
              f"{len(eval_set.queries)} queries")
        print(f"model     {embedder.model} in {embedder.region}", flush=True)
        if reranker:
            print(f"rerank    {reranker.model}", flush=True)
        try:
            embedder.embed(_CHECK_TEXT)  # fail fast and clearly, before storing anything
            if reranker:
                rerank.check(reranker)
            report = run_search_eval(eval_set, embedder, limit, reranker=reranker)
        except BedrockError as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("Check the settings with: memcisive bedrock check --all", file=sys.stderr)
            return 1
    print(f"embedded  {report.memories} memories in {report.embed_seconds:.1f} s")

    variants = [("Search", report.results)]
    if report.reranked is not None:
        variants.append(("Reranked", report.reranked))
    for title, results in variants:
        print(f"\n{title}")
        print(f"{'kind':<11} {'queries':>7}  {'hit@1':>7}  {'hit@3':>7}  {'MRR':>5}")
        for kind, s in scores(results).items():
            print(f"{kind:<11} {s.queries:>7}  {f'{s.hit1}/{s.queries}':>7}  "
                  f"{f'{s.hit3}/{s.queries}':>7}  {s.mrr:>5.2f}")
        if wrong := misses(results):
            print(f"Not first ({len(wrong)}):")
            for r in wrong:
                where = f"#{r.rank}" if r.rank else f"not in top {limit}"
                first = r.found[0] if r.found else "nothing"
                print(f"  {where:<14} {r.query.query!r}: expected "
                      f"{', '.join(sorted(r.query.expect))}; first {first}")

    if keyword := sum(1 for r in report.results if r.mode == "keyword"):
        print(f"\nwarning: {keyword} queries could not be embedded and used keyword search.")
    cost = [f"{u.operation} {u.requests} requests, {u.input_tokens:,} tokens"
            for u in report.usage]
    if report.reranked is not None:
        cost.append(f"rerank {report.rerank_units} search units")
    print(f"\nusage     {'; '.join(cost) or 'none'} (not kept: deleted with the eval client)")
    return 0


def _run_context_eval(path: str | None, limit: int | None, max_tokens: int | None) -> int:
    from contextlib import ExitStack

    from memcisive.evals.context import EvalStopped, read_context_set, run_context_eval, scores
    from memcisive.memories.models import DEFAULT_CONTEXT_LIMIT, DEFAULT_CONTEXT_TOKENS

    limit = DEFAULT_CONTEXT_LIMIT if limit is None else limit
    max_tokens = DEFAULT_CONTEXT_TOKENS if max_tokens is None else max_tokens
    eval_set = read_context_set(path)  # before any call: a broken set costs nothing
    with ExitStack() as stack:
        embedder = stack.enter_context(get_embedder())
        reranker = stack.enter_context(get_reranker())
        model = stack.enter_context(get_llm())
        print(f"eval set  {path or 'built-in context set'}: {len(eval_set.memories)} memories, "
              f"{len(eval_set.queries)} queries; {limit} memories, {max_tokens} tokens per query")
        print(f"models    {embedder.model}, {reranker.model} in {embedder.region}; "
              f"LLM {model.model}", flush=True)
        try:  # fail fast and clearly, before storing anything
            embedder.embed(_CHECK_TEXT)
            rerank.check(reranker)
            llm.check(model)
            report = run_context_eval(eval_set, embedder, reranker, model, limit, max_tokens)
        except BedrockError as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("Check the settings with: memcisive bedrock check --all", file=sys.stderr)
            return 1
        except (LLMError, EvalStopped) as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("Check the settings with: memcisive llm check", file=sys.stderr)
            return 1
    print(f"embedded  {report.memories} memories in {report.embed_seconds:.1f} s\n")

    print(f"{'kind':<11} {'queries':>7}  {'passed':>7}")
    for kind, s in scores(report.results).items():
        print(f"{kind:<11} {s.queries:>7}  {f'{s.passed}/{s.queries}':>7}")
    if failed := [r for r in report.results if not r.passed]:
        print(f"\nFailed ({len(failed)}):")
        for r in failed:
            shown = " ".join(r.context.split())
            shown = shown[:157] + "..." if len(shown) > 160 else shown
            print(f"  [{r.query.kind}] {r.query.query!r}: {'; '.join(r.problems)}")
            print(f"      context {shown!r}; sources {', '.join(r.sources) or 'none'}")

    cost = []
    for u in report.usage:
        tokens = f"{u.input_tokens:,} tokens"
        if u.output_tokens:
            tokens = f"{u.input_tokens:,} in + {u.output_tokens:,} out tokens"
        cost.append(f"{u.operation} {u.requests} requests, {tokens}")
    cost.append(f"rerank {report.rerank_units} search units")
    print(f"\nusage     {'; '.join(cost)} (not kept: deleted with the eval client)")
    return 0


_LIMIT_FLAGS = {  # option -> (column, kind)
    "rate": ("requests_per_minute", "rate"),
    "context_rate": ("context_requests_per_minute", "rate"),
    "max_memories": ("max_memories", "quota"),
    "embed_tokens": ("embed_tokens_per_month", "quota"),
    "condense_tokens": ("condense_tokens_per_month", "quota"),
}


def _limit_value(flag: str, raw: str, kind: str) -> int | None:
    word = raw.strip().lower()
    if kind == "rate" and word == "default":
        return None
    if kind == "rate" and word == "off":
        return 0
    if kind == "quota" and word == "none":
        return None
    try:
        value = int(word.replace(",", "").replace("_", ""))
    except ValueError:
        value = 0
    if value <= 0:
        allowed = "a positive number, off or default" if kind == "rate" else "a positive number or none"
        raise ValueError(f"--{flag.replace('_', '-')} must be {allowed}; got {raw!r}.")
    return value


def _set_limits(args: argparse.Namespace) -> int:
    from memcisive.limits import CACHE_SECONDS, LimitStore

    limit_store = LimitStore(db.get_pool())
    changes = {column: _limit_value(flag, getattr(args, flag), kind)
               for flag, (column, kind) in _LIMIT_FLAGS.items()
               if getattr(args, flag) is not None}
    if changes:
        limits = limit_store.set(args.client_id, **changes)
    else:
        if args.client_id not in {c.id for c in get_client_store().all()}:
            raise ValueError(f"No client {args.client_id!r}.")
        limits = limit_store.get(args.client_id)
    used = limit_store.used(args.client_id)

    def rate(column: str) -> str:
        value = getattr(limits, column)
        effective = limits.effective_rate(column)
        shown = f"{effective:,} per minute" if effective else "no limit"
        return f"{shown} ({'set' if value is not None else 'server default'})"

    def quota(column: str, amount: int, unit: str) -> str:
        value = getattr(limits, column)
        return f"{'no quota' if value is None else f'{value:,}'}; {amount:,} {unit}"

    print(f"Limits of {args.client_id!r}:")
    print(f"  requests          {rate('requests_per_minute')}")
    print(f"  context requests  {rate('context_requests_per_minute')}")
    print(f"  memories          {quota('max_memories', used.memories, 'stored')}")
    print(f"  embed tokens      {quota('embed_tokens_per_month', used.embed_tokens, 'this month')}")
    print(f"  condense tokens   "
          f"{quota('condense_tokens_per_month', used.condense_tokens, 'this month')}")
    if changes:
        print(f"Changes apply on every API server within {CACHE_SECONDS:.0f} s.")
    return 0


def _limits_summary(limits) -> str:
    parts = []
    for flag, (column, kind) in _LIMIT_FLAGS.items():
        value = getattr(limits, column)
        if value is None:
            continue
        name = flag.replace("_", "-")
        parts.append(f"{name}:off" if kind == "rate" and value == 0 else f"{name}:{value}")
    return ",".join(parts) or "default"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _print_key(client_id: str, key: str) -> None:
    print(f"API key for {client_id!r} (shown once, store it securely):\n")
    print(f"  {key}\n")
    print("Exchange it for an access token with:")
    print(f"  curl -X POST <memcisive-url>/v1/auth/token -H 'Authorization: Bearer {key[:10]}...'")


def _signing_key_command(command: str) -> None:
    if command == "generate":
        # Only the PEM goes to stdout, so `memcisive signing-key generate > key.pem` works.
        print(generate_private_key_pem(), end="")
        print(
            "Store this as MEMCISIVE_SIGNING_KEY (or a file referenced by MEMCISIVE_SIGNING_KEY_FILE). "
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
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        match args.command:
            case "signing-key":  # needs no database
                _signing_key_command(args.signing_command)
                return 0
            case "db":
                _db_command(args.db_command)
                return 0
            case "bedrock":  # needs no database
                return _bedrock_checks(args)
            case "llm":  # needs no database
                return _llm_check()
            case "eval":
                if args.context:
                    if args.rerank:
                        parser.error("--rerank is for search: --context always reranks")
                    return _run_context_eval(args.eval_set, args.limit, args.max_tokens)
                if args.max_tokens is not None:
                    parser.error("--max-tokens needs --context")
                return _run_eval(args.eval_set, 10 if args.limit is None else args.limit,
                                 args.rerank)
            case "worker":
                return _run_worker(args.concurrency)
            case "reembed":
                _reembed(args.failed, args.client)
                return 0
            case "usage":
                _print_usage(args.client, args.since, args.until, args.daily)
                return 0
            case "prune-usage":
                pruned = prune_usage(args.keep_days, args.dry_run)
                verb = "Would delete" if args.dry_run else "Deleted"
                print(f"{verb} {pruned.rows} usage record(s) of days before {pruned.cutoff} "
                      f"(UTC), keeping the last {args.keep_days} days.")
                return 0
        store = get_client_store()
        match args.command:
            case None | "serve":
                from memcisive.main import serve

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
                from memcisive.limits import LimitStore

                clients = store.all()
                if not clients:
                    print("No clients yet. Create one with: memcisive create-client <client-id>")
                limit_store = LimitStore(db.get_pool())
                for c in clients:
                    state = "active" if c.active else "disabled"
                    n_keys, last_used = store.key_summary(c.id)
                    print(
                        f"{c.id:<24} {state:<9} keys={n_keys} "
                        f"scopes={','.join(c.scopes)} created={c.created_at} "
                        f"last_used={last_used or 'never'} "
                        f"limits={_limits_summary(limit_store.get(c.id))}"
                    )
            case "set-limits":
                return _set_limits(args)
            case "rotate-key":
                _print_key(args.client_id, store.rotate_key(args.client_id))
                print("\nOld keys still work. After the client switches, run:")
                print(f"  memcisive revoke-old-keys {args.client_id}")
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
