"""Load test for one `memcisive serve` process, with Bedrock and the LLM faked at set latencies.

Measures throughput and latency of an endpoint at a given concurrency, and whether
requests waited for a thread or a database connection, to size MEMCISIVE_SERVER_THREADS
and MEMCISIVE_DB_POOL_SIZE. Makes no Bedrock or Anthropic calls (nothing is billed).

    uv run python scripts/loadtest.py --endpoint context --concurrency 60 --threads 40

By default it starts a throwaway PostgreSQL in Docker (like the tests) and removes it
afterwards. With --database-url it uses that database instead (memcisive's runtime role;
--migration-database-url: the owner, if another role), adding a client named
loadtest-<random> with --memories memories, and deleting it at the end. Point
--database-url at a connection pooler such as PgBouncer to measure through it.

The server runs in a child process (real uvicorn, real HTTP, real thread pool and
database pool); this process sends the requests. Run it on a machine like the one
you deploy to: the numbers depend on CPU and database speed.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter

import httpx2 as httpx

ENDPOINTS = ("search", "context", "list", "add")
MODEL = "loadtest-embed"
TOPICS = ["tea", "coffee", "hiking", "running", "paris", "pasta", "cats", "dogs", "jazz",
          "chess", "python", "gardening", "cycling", "sushi", "tennis", "piano"]
POSTGRES_IMAGE = "pgvector/pgvector:pg17"


# ---- fake outside services (used in the server process) ---------------------------------


def _vector(text: str) -> list[float]:
    from memcisive.embeddings import EMBEDDING_DIMENSIONS

    seed = hashlib.sha256(text.encode()).digest()
    raw = [seed[i % 32] - 127.5 + i % 5 for i in range(EMBEDDING_DIMENSIONS)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class SlowEmbedder:
    model = MODEL

    def __init__(self, latency: float) -> None:
        self.latency = latency

    def embed(self, text: str):
        from memcisive.embeddings import Embedding

        time.sleep(self.latency)
        return Embedding(_vector(text), len(text.split()))


class SlowReranker:
    model = "loadtest-rerank"

    def __init__(self, latency: float) -> None:
        self.latency = latency

    def rerank(self, query, documents, top_n):
        from memcisive.rerank import Ranked, Ranking

        time.sleep(self.latency)
        n = len(documents)
        return Ranking([Ranked(i, 1 - i / max(n, 1)) for i in range(min(n, top_n))],
                       search_units=1)


class SlowLLM:
    model = "loadtest-llm"

    def __init__(self, latency: float) -> None:
        self.latency = latency

    def complete(self, system, user, max_tokens, schema=None, effort="low", thinking=False,
                 timeout=None):
        from memcisive.llm import Completion

        time.sleep(min(self.latency, timeout) if timeout else self.latency)
        payload = json.JSONDecoder().raw_decode(user, user.index("{"))[0]
        used = payload["memories"][:3]
        answer = {"context": " ".join(m["text"] for m in used),
                  "memory_ids": [m["id"] for m in used]}
        return Completion(json.dumps(answer), input_tokens=len(user) // 4, output_tokens=60,
                          stop_reason="end_turn")


def serve(args: argparse.Namespace) -> None:
    """The child process: memcisive's app with the fakes, on uvicorn."""
    import uvicorn

    from memcisive import db, logs, metrics, server
    from memcisive.main import app
    from memcisive.memories.context import Condenser, get_condenser
    from memcisive.memories.query import (QueryEmbedder, QueryReranker, get_query_embedder,
                                       get_query_reranker)

    embedder = SlowEmbedder(args.embed_latency)
    reranker = SlowReranker(args.rerank_latency)
    llm = SlowLLM(args.llm_latency)
    app.dependency_overrides[get_query_embedder] = lambda: QueryEmbedder(embedder, db.get_pool())
    app.dependency_overrides[get_query_reranker] = lambda: QueryReranker(reranker, db.get_pool())
    app.dependency_overrides[get_condenser] = lambda: Condenser(llm, db.get_pool())
    logs.configure()
    metrics.start("serve")
    uvicorn.Server(server.server_config(app, "127.0.0.1", args.serve)).run()


# ---- database -------------------------------------------------------------------------


def start_database():
    """A throwaway PostgreSQL with pgvector, set up like production: `memcisive` owns the
    database, `memcisive_app` is the runtime role. Returns the container and both URLs."""
    import psycopg

    os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")
    from testcontainers.community.postgres import PostgresContainer

    container = PostgresContainer(POSTGRES_IMAGE, driver=None).start()
    url = container.get_connection_url()
    with psycopg.connect(url, autocommit=True) as conn:
        for role in ("memcisive", "memcisive_app"):
            conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{role}' NOSUPERUSER NOBYPASSRLS")
        conn.execute("CREATE DATABASE memcisive OWNER memcisive")
    admin = url.rsplit("/", 1)[0] + "/memcisive"
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    credentials = url.split("//", 1)[1].split("@", 1)[0]
    return (container, admin.replace(credentials, "memcisive_app:memcisive_app", 1),
            admin.replace(credentials, "memcisive:memcisive", 1))


def seed(client_id: str, count: int) -> str:
    """Create the client and its memories, embedded; return its API key."""
    from memcisive import db
    from memcisive.auth import get_client_store
    from memcisive.memories.store import get_memory_store
    from memcisive.worker import Worker, get_embedding_jobs

    db.upgrade()
    key = get_client_store().create(client_id)
    store = get_memory_store()
    for i in range(count):
        topic, other = TOPICS[i % len(TOPICS)], TOPICS[(i * 7 + 3) % len(TOPICS)]
        store.create(client_id, f"Note {i}: the user enjoys {topic} on weekends and talks "
                     f"about {other} with friends. They prefer short, friendly answers.")
    worker = Worker(get_embedding_jobs(), SlowEmbedder(0), concurrency=8)
    while worker.run_once():
        pass
    db.close_pools()
    return key


# ---- load -----------------------------------------------------------------------------


def request_for(endpoint: str, n: int):
    topic = TOPICS[n % len(TOPICS)]
    match endpoint:
        case "search":
            return "POST", "/v1/memories/search", {"query": f"Does the user like {topic}?",
                                                   "limit": 10}
        case "context":
            return "POST", "/v1/memories/context", {"query": f"What about {topic}?"}
        case "list":
            return "GET", "/v1/memories?limit=50", None
        case "add":
            return "POST", "/v1/memories", {"content": f"Load test memory {n} about {topic}."}


def scrape(text: str) -> dict[str, float]:
    wanted = {"memcisive_db_pool_requests_waiting": "pool_waiting",
              'memcisive_db_pool_connections{state="in_use"}': "pool_in_use",
              "memcisive_http_requests_in_progress": "in_progress"}
    found = {}
    for line in text.splitlines():
        name, _, value = line.rpartition(" ")
        if name in wanted:
            found[wanted[name]] = float(value)
    return found


async def run_load(base: str, metrics_url: str, key: str, args) -> dict:
    limits = httpx.Limits(max_connections=args.concurrency + 5,
                          max_keepalive_connections=args.concurrency + 5)
    async with httpx.AsyncClient(base_url=base, limits=limits, timeout=60) as client:
        r = await client.post("/v1/auth/token", headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        results: list[tuple[float, int]] = []
        peaks: Counter = Counter()
        deadline = time.monotonic() + args.seconds
        counter = iter(range(10**9))

        async def user():
            while time.monotonic() < deadline:
                method, path, body = request_for(args.endpoint, next(counter))
                started = time.perf_counter()
                try:
                    response = await client.request(method, path, json=body, headers=headers)
                    status = response.status_code
                except httpx.HTTPError:
                    status = 0
                results.append((time.perf_counter() - started, status))

        async def sampler():
            async with httpx.AsyncClient(timeout=2) as plain:
                while time.monotonic() < deadline:
                    try:
                        for name, value in scrape((await plain.get(metrics_url)).text).items():
                            peaks[name] = max(peaks[name], value)
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.25)

        started = time.monotonic()
        await asyncio.gather(sampler(), *(user() for _ in range(args.concurrency)))
        elapsed = time.monotonic() - started
    return {"results": results, "elapsed": elapsed, "peaks": peaks}


def report(outcome: dict, args) -> None:
    results, elapsed, peaks = outcome["results"], outcome["elapsed"], outcome["peaks"]
    ok = sorted(t for t, s in results if 200 <= s < 300)
    statuses = Counter(s for _, s in results)

    def pct(p):
        return ok[min(len(ok) - 1, int(len(ok) * p))] * 1000 if ok else float("nan")

    print(f"\n{args.endpoint}: concurrency {args.concurrency}, {elapsed:.1f} s, "
          f"threads {args.threads}, pool {args.pool_size}; fake latencies: embed "
          f"{args.embed_latency} s, rerank {args.rerank_latency} s, LLM {args.llm_latency} s")
    print(f"  requests   {len(results)}  ({len(ok) / elapsed:.1f}/s succeeded)")
    print("  statuses   " + ", ".join(f"{s or 'error'}: {n}" for s, n in sorted(statuses.items())))
    if ok:
        print(f"  latency ms p50 {pct(0.50):.0f}  p95 {pct(0.95):.0f}  p99 {pct(0.99):.0f}  "
              f"max {ok[-1] * 1000:.0f}  mean {statistics.mean(ok) * 1000:.0f}")
    print(f"  peaks      in progress {peaks['in_progress']:.0f}, db connections in use "
          f"{peaks['pool_in_use']:.0f}/{args.pool_size}, waiting for a connection "
          f"{peaks['pool_waiting']:.0f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--endpoint", choices=ENDPOINTS, default="search")
    parser.add_argument("--concurrency", type=int, default=50, help="requests in flight")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--threads", type=int, default=100, help="MEMCISIVE_SERVER_THREADS")
    parser.add_argument("--pool-size", type=int, default=10, help="MEMCISIVE_DB_POOL_SIZE")
    parser.add_argument("--memories", type=int, default=300)
    parser.add_argument("--embed-latency", type=float, default=0.15, help="seconds")
    parser.add_argument("--rerank-latency", type=float, default=0.35, help="seconds")
    parser.add_argument("--llm-latency", type=float, default=1.5, help="seconds")
    parser.add_argument("--database-url", help="default: a throwaway PostgreSQL in Docker")
    parser.add_argument("--migration-database-url",
                        help="with --database-url: the owner role, if not the same")
    parser.add_argument("--prepared-statements", choices=["true", "false"], default="true",
                        help="MEMCISIVE_DB_PREPARED_STATEMENTS")
    parser.add_argument("--port", type=int, default=8383)
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)  # child process
    args = parser.parse_args()
    if args.serve:
        serve(args)
        return 0

    container = None
    if args.database_url:
        url, owner_url = args.database_url, args.migration_database_url or args.database_url
    else:
        print("Starting a throwaway PostgreSQL in Docker...")
        container, url, owner_url = start_database()
    from memcisive.auth.signing_keys import generate_private_key_pem

    # memcisive loads .env without overriding set variables: blank its settings (empty = unset).
    env = {k: ("" if k.startswith("MEMCISIVE_") else v) for k, v in os.environ.items()}
    env.update({
        "MEMCISIVE_DATABASE_URL": url, "MEMCISIVE_MIGRATION_DATABASE_URL": owner_url,
        "MEMCISIVE_DB_PREPARED_STATEMENTS": args.prepared_statements,
        "MEMCISIVE_ENV": "development",
        "MEMCISIVE_SIGNING_KEY": generate_private_key_pem(),
        "MEMCISIVE_RATE_LIMIT": "0", "MEMCISIVE_CONTEXT_RATE_LIMIT": "0",
        "MEMCISIVE_SERVER_THREADS": str(args.threads), "MEMCISIVE_DB_POOL_SIZE": str(args.pool_size),
        "MEMCISIVE_METRICS_PORT": str(args.port + 1), "MEMCISIVE_LOG_LEVEL": "WARNING",
        "MEMCISIVE_LOG_FORMAT": "text",
    })
    os.environ.clear()
    os.environ.update(env)  # also for seeding in this process
    client_id = f"loadtest-{secrets.token_hex(4)}"
    child = None
    try:
        print(f"Adding client {client_id} with {args.memories} memories...")
        key = seed(client_id, args.memories)
        child = subprocess.Popen([sys.executable, __file__, "--serve", str(args.port),
                                  "--embed-latency", str(args.embed_latency),
                                  "--rerank-latency", str(args.rerank_latency),
                                  "--llm-latency", str(args.llm_latency)], env=env)
        base = f"http://127.0.0.1:{args.port}"
        for _ in range(100):
            try:
                if httpx.get(f"{base}/ready", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("The server didn't become ready.")
        print(f"Sending {args.endpoint} requests for {args.seconds:.0f} s...")
        outcome = asyncio.run(run_load(base, f"http://127.0.0.1:{args.port + 1}/metrics",
                                       key, args))
        report(outcome, args)
    finally:
        if child is not None:
            child.send_signal(signal.SIGTERM)
            child.wait(timeout=30)
        if container is not None:
            container.stop()
        elif args.database_url:
            from memcisive import db
            from memcisive.auth import get_client_store

            get_client_store().delete(client_id)
            db.close_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
