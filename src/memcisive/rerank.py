"""Reranking search results with Cohere Rerank 3.5 on Amazon Bedrock.

A reranker reads the query together with each candidate text, so it judges
relevance better than comparing embedding vectors, at the cost of one more call.
Calls InvokeModel with the Bedrock API key as a bearer token, like the embedder:

    POST https://bedrock-runtime.<region>.amazonaws.com/model/cohere.rerank-v3-5:0/invoke
    {"query": "...", "documents": ["...", ...], "top_n": 10, "api_version": 2}
    -> {"results": [{"index": 3, "relevance_score": 0.91}, ...],
        "meta": {"billed_units": {"search_units": 1}}}

Cohere Rerank 3.5 runs in-region (no cross-region profile); us-east-1 has it.
Billing is per search unit: one query with up to 100 documents (long documents
count more). Failures raise RerankError (kinds as in memcisive.bedrock).
"""

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote

import httpx2 as httpx

from memcisive import config, metrics
from memcisive.bedrock import BedrockError, error_from, runtime_url
from memcisive.usage import Usage

# Search waits for this, and falls back to the unreranked order.
RERANK_TIMEOUT = httpx.Timeout(5.0, connect=2.0)
MAX_DOCUMENTS = 1000  # Cohere's limit per request


class RerankError(BedrockError):
    """Reranking failed. The message never contains the query, the texts or the API key."""


@dataclass(frozen=True)
class Ranked:
    index: int  # position in the documents passed in
    score: float  # relevance, 0 to 1; comparable across queries, unlike search scores


@dataclass(frozen=True)
class Ranking:
    results: list[Ranked]  # most relevant first
    search_units: int  # what Bedrock bills

    def usage(self, model: str) -> Usage:
        # A request counts each search unit, the billing unit, rather than each call.
        return Usage(model, requests=self.search_units, input_tokens=0)


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> Ranking: ...


class BedrockReranker:
    def __init__(
        self,
        api_key: str,
        region: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = RERANK_TIMEOUT,
    ) -> None:
        self.model = model
        self.region = region
        self._url = f"{runtime_url(region)}/model/{quote(model, safe='')}/invoke"
        self._http = httpx.Client(
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    @metrics.outside_call("bedrock_rerank")
    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> Ranking:
        """The `top_n` most relevant of `documents` for `query`, best first."""
        if not query.strip():
            raise RerankError("input", "Cannot rerank for an empty query.")
        if not documents:
            return Ranking([], 0)
        if len(documents) > MAX_DOCUMENTS:
            raise RerankError("input", f"Cannot rerank more than {MAX_DOCUMENTS} texts at once.")
        top_n = max(1, min(top_n, len(documents)))
        try:
            response = self._http.post(self._url, json={
                "query": query, "documents": list(documents), "top_n": top_n, "api_version": 2,
            })
        except httpx.TimeoutException:
            raise RerankError("transient", "Bedrock did not answer in time.") from None
        except httpx.TransportError as exc:
            raise RerankError(
                "transient", f"Could not reach Bedrock in {self.region}: {type(exc).__name__}."
            ) from None
        if response.status_code != 200:
            raise error_from(response, RerankError, rejected="the request was rejected")
        return self._parse(response, len(documents), top_n)

    def _parse(self, response: httpx.Response, count: int, top_n: int) -> Ranking:
        bad = RerankError("transient", "Bedrock returned an unexpected rerank response.")
        try:
            body = response.json()
            raw = body["results"]
            units = (body.get("meta") or {}).get("billed_units", {}).get("search_units", 1)
            results = [Ranked(r["index"], r["relevance_score"]) for r in raw]
        except (ValueError, KeyError, TypeError, AttributeError):
            raise bad from None
        indexes = [r.index for r in results]
        if (
            not results
            or len(results) > top_n
            or len(set(indexes)) != len(indexes)
            or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < count
                       for i in indexes)
            or not all(isinstance(r.score, (int, float)) and not isinstance(r.score, bool)
                       and math.isfinite(r.score) for r in results)
        ):
            raise bad
        if not isinstance(units, int) or isinstance(units, bool) or units < 0:
            units = 1
        ranked = sorted((Ranked(r.index, float(r.score)) for r in results),
                        key=lambda r: r.score, reverse=True)
        return Ranking(ranked, units)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "BedrockReranker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def get_reranker(transport: httpx.BaseTransport | None = None,
                 timeout: httpx.Timeout = RERANK_TIMEOUT) -> BedrockReranker:
    """A reranker configured from MEMCISIVE_BEDROCK_* and MEMCISIVE_RERANK_MODEL. Close it when done."""
    return BedrockReranker(
        api_key=config.get_bedrock_api_key(),
        region=config.get_bedrock_region(),
        model=config.get_rerank_model(),
        transport=transport,
        timeout=timeout,
    )


CHECK_QUERY = "Which drink does the user prefer?"
CHECK_DOCUMENTS = ("The user has a golden retriever.", "The user prefers green tea to coffee.")


def check(reranker: Reranker) -> tuple[Ranking, float]:
    """Rank two sentences, with the round-trip time in seconds (`memcisive bedrock check --rerank`).
    The second one answers the query, so it should come first."""
    started = time.monotonic()
    ranking = reranker.rerank(CHECK_QUERY, CHECK_DOCUMENTS, top_n=2)
    return ranking, time.monotonic() - started


# One reranker (and HTTP connection pool) per process, like the database pool.
_lock = threading.Lock()
_rerankers: dict[tuple[str, str, str], BedrockReranker] = {}


def get_process_reranker() -> BedrockReranker | None:
    """The API server's reranker, or None when no Bedrock API key is configured
    (allowed only in development, where reranking is then skipped)."""
    if not config.bedrock_api_key_configured():
        return None
    key = (config.get_bedrock_api_key(), config.get_bedrock_region(), config.get_rerank_model())
    with _lock:
        reranker = _rerankers.get(key)
        if reranker is None:
            reranker = _rerankers[key] = get_reranker()
    return reranker


def close_process_rerankers() -> None:
    with _lock:
        for reranker in _rerankers.values():
            reranker.close()
        _rerankers.clear()
