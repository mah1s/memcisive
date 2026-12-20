"""Search evaluation: how often search finds the right memory, on a fixed data set.

`memcisive eval` stores the set's memories for a temporary client, embeds them with
Bedrock, runs every query through the same search the API uses, and reports
per kind of query:

- hit@1: queries whose first result is an expected memory
- hit@3: queries with an expected memory among the first three
- MRR: mean of 1 / rank of the first expected memory (0 if it isn't returned)

With a reranker (`memcisive eval --rerank`), each query's search candidates are also
reranked as the API does, and both orders are scored from the same candidates.

It calls Bedrock (billed: one embedding per memory and per query, plus one
rerank search unit per query with --rerank) and writes to
the configured database. The temporary client is deleted afterwards with its
memories and usage; only its id stays behind in deleted_clients, as for any
deleted client. So this is a tool to run by hand before and after changing
search, not part of the test suite.

Data set format (JSON): {"memories": {key: text}, "queries": [{"query": text,
"expect": [key, ...], "kind": "paraphrase" | "exact"}]}. A query counts as
found when any of its expected memories is returned.
"""

import json
import secrets
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from uuid import UUID

from memcisive import db
from memcisive.auth import get_client_store
from memcisive.embeddings import Embedder
from memcisive.memories.jobs import EmbeddingJobs
from memcisive.memories.query import QueryEmbedder, apply_ranking
from memcisive.memories.routes import RERANK_CANDIDATES
from memcisive.memories.store import MemoryStore
from memcisive.rerank import Reranker, RerankError
from memcisive.usage import UsageRow, usage_report
from memcisive.worker import Worker

KINDS = ("paraphrase", "exact")
CLIENT_PREFIX = "memcisive-eval-"
DEFAULT_LIMIT = 10
EMBED_TIMEOUT = 300.0  # seconds to wait for all memories to be embedded
CONCURRENCY = 4  # memories embedded at the same time


@dataclass(frozen=True)
class EvalQuery:
    query: str
    expect: frozenset[str]
    kind: str


@dataclass(frozen=True)
class EvalSet:
    memories: dict[str, str]  # key -> text
    queries: list[EvalQuery]


def default_set_text() -> str:
    return files("memcisive.evals").joinpath("search.json").read_text(encoding="utf-8")


def read_eval_set(path: str | None = None) -> EvalSet:
    """The data set at `path`, or the built-in one."""
    text = Path(path).read_text(encoding="utf-8") if path else default_set_text()
    return parse_eval_set(text)


def parse_eval_set(text: str) -> EvalSet:
    """Parse and check a data set; ValueError says what is wrong."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"eval set is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("eval set must be a JSON object")

    memories = data.get("memories")
    if not isinstance(memories, dict) or not memories:
        raise ValueError("eval set needs 'memories': an object of key -> text")
    for key, text_ in memories.items():
        if not isinstance(text_, str) or not text_.strip():
            raise ValueError(f"memory {key!r} must be non-empty text")

    raw_queries = data.get("queries")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("eval set needs 'queries': a non-empty list")
    queries = []
    for i, q in enumerate(raw_queries, 1):
        if not isinstance(q, dict):
            raise ValueError(f"query {i} must be an object")
        query, expect, kind = q.get("query"), q.get("expect"), q.get("kind")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"query {i}: 'query' must be non-empty text")
        if kind not in KINDS:
            raise ValueError(f"query {i} ({query!r}): 'kind' must be one of {', '.join(KINDS)}")
        if (not isinstance(expect, list) or not expect
                or not all(isinstance(k, str) for k in expect)):
            raise ValueError(f"query {i} ({query!r}): 'expect' must be a non-empty list of keys")
        if unknown := [k for k in expect if k not in memories]:
            raise ValueError(f"query {i} ({query!r}): unknown memory {', '.join(unknown)}")
        queries.append(EvalQuery(query, frozenset(expect), kind))
    return EvalSet(dict(memories), queries)


# ---- scoring -------------------------------------------------------------------


@dataclass(frozen=True)
class QueryResult:
    query: EvalQuery
    found: list[str]  # keys of the memories returned, best first
    mode: str  # semantic, or keyword if the query couldn't be embedded

    @property
    def rank(self) -> int | None:
        """Position (1-based) of the first expected memory; None if not returned."""
        return next((i for i, key in enumerate(self.found, 1) if key in self.query.expect), None)


@dataclass(frozen=True)
class Score:
    queries: int
    hit1: int
    hit3: int
    mrr: float


def score(results: Sequence[QueryResult]) -> Score:
    ranks = [r.rank for r in results]
    return Score(
        queries=len(ranks),
        hit1=sum(1 for rank in ranks if rank == 1),
        hit3=sum(1 for rank in ranks if rank is not None and rank <= 3),
        mrr=sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 0.0,
    )


@dataclass(frozen=True)
class Report:
    results: list[QueryResult]  # search's order
    memories: int
    embed_seconds: float
    usage: list[UsageRow]  # what the run cost (the rows are deleted with the client)
    reranked: list[QueryResult] | None = None  # the same candidates, reranked
    rerank_units: int = 0  # Cohere search units billed (not in `usage`)


def scores(results: Sequence[QueryResult]) -> dict[str, Score]:
    """Per kind of query present, then "all"."""
    by_kind = {kind: score([r for r in results if r.query.kind == kind])
               for kind in KINDS if any(r.query.kind == kind for r in results)}
    return by_kind | {"all": score(results)}


def misses(results: Sequence[QueryResult]) -> list[QueryResult]:
    return [r for r in results if r.rank != 1]


# ---- running -------------------------------------------------------------------


def run_search_eval(eval_set: EvalSet, embedder: Embedder, limit: int = DEFAULT_LIMIT,
                    embed_timeout: float = EMBED_TIMEOUT,
                    reranker: Reranker | None = None) -> Report:
    """Store, embed and search the set for a temporary client; delete it afterwards.
    With a reranker, also rerank each query's candidates (its errors are raised)."""
    if not 1 <= limit <= 50:
        raise ValueError(f"--limit must be between 1 and 50; got {limit}.")
    pool = db.get_pool()
    clients = get_client_store()
    memories = MemoryStore(pool)
    client_id = CLIENT_PREFIX + secrets.token_hex(4)
    # Read-only scope, and the key is discarded: nobody can sign in as this client.
    clients.create(client_id, ["memory:read"])
    try:
        keys: dict[UUID, str] = {}
        for key, text in eval_set.memories.items():
            keys[memories.create(client_id, text).memory.id] = key

        started = time.monotonic()
        embed_all(EmbeddingJobs(pool), Worker(EmbeddingJobs(pool), embedder, CONCURRENCY),
                   memories, client_id, len(keys), embed_timeout)
        embed_seconds = time.monotonic() - started

        query_embedder = QueryEmbedder(embedder, pool)
        candidates = max(limit, RERANK_CANDIDATES) if reranker else limit
        results, reranked, units = [], [], 0
        for q in eval_set.queries:
            vector = query_embedder.embed(client_id, q.query)
            found = memories.search(client_id, q.query, vector, embedder.model, candidates)
            results.append(QueryResult(q, [keys[h.memory.id] for h in found.hits[:limit]],
                                       found.mode))
            if reranker:
                ranking = rerank_patiently(reranker, q.query, [h.match for h in found.hits],
                                            limit)
                units += ranking.search_units
                hits = apply_ranking(found.hits, ranking)
                reranked.append(QueryResult(q, [keys[h.memory.id] for h in hits], found.mode))

        today = datetime.now(UTC).date()
        usage = usage_report(today - timedelta(days=1), today, client_id, pool=pool)
        return Report(results, len(keys), embed_seconds, usage,
                      reranked if reranker else None, units)
    finally:
        clients.delete(client_id)


# Rerank quotas can be small (a few requests per minute on new accounts), and the
# eval sends one request per query: on throttling, wait and try again.
RERANK_RETRY_DELAYS = (2.0, 5.0, 10.0, 20.0, 30.0)  # seconds


def rerank_patiently(reranker: Reranker, query: str, documents: list[str], top_n: int):
    for delay in (*RERANK_RETRY_DELAYS, None):
        try:
            return reranker.rerank(query, documents, top_n=top_n)
        except RerankError as exc:
            if exc.kind != "transient" or delay is None:
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def embed_all(jobs: EmbeddingJobs, worker: Worker, memories: MemoryStore, client_id: str,
               count: int, timeout: float) -> None:
    """Embed the client's memories here (a running `memcisive worker` may help); wait until all
    are ready. Only this client's jobs are claimed, so other clients' queue is left alone."""
    deadline = time.monotonic() + timeout
    with ThreadPoolExecutor(worker.concurrency, thread_name_prefix="memcisive-eval") as executor:
        while True:
            claimed = jobs.claim(worker.concurrency, client_id=client_id)
            for outcome in executor.map(worker.process, claimed):
                if outcome == "paused":
                    raise RuntimeError("Bedrock refused to embed the memories; "
                                       "check the settings with: memcisive bedrock check")
                if outcome == "failed":
                    raise RuntimeError("Bedrock rejected a memory of the eval set")
            statuses = [m.status for m in memories.list(client_id, limit=count).memories]
            if all(status == "ready" for status in statuses):
                return
            if time.monotonic() > deadline:
                pending = sum(1 for status in statuses if status != "ready")
                raise RuntimeError(f"{pending} memories were not embedded within {timeout:.0f} s")
            if not claimed:
                time.sleep(1.0)  # being retried, or held by a running worker
