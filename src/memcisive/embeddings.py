"""Turn text into embedding vectors with Amazon Bedrock (Titan Text Embeddings V2).

Calls Bedrock's InvokeModel REST endpoint directly, authenticated with a Bedrock
API key as a bearer token (no AWS SDK or IAM request signing):

    POST https://bedrock-runtime.<region>.amazonaws.com/model/<model id>/invoke
    Authorization: Bearer <MEMCISIVE_BEDROCK_API_KEY>
    {"inputText": "...", "dimensions": 1024, "normalize": true}
    -> {"embedding": [...], "inputTextTokenCount": 12}

Titan takes one text per call. Failures raise EmbeddingError, whose `kind`
(see memcisive.bedrock) tells the worker what to do.
"""

import math
import time
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote

import httpx2 as httpx

from memcisive import config, metrics
from memcisive.bedrock import BedrockError, error_from, runtime_url

# Must match memory_chunks.embedding (halfvec(1024), migration 0004).
EMBEDDING_DIMENSIONS = 1024

# Workers can wait; a search request shouldn't, and falls back to keyword search.
WORKER_TIMEOUT = httpx.Timeout(30.0, connect=5.0)
QUERY_TIMEOUT = httpx.Timeout(5.0, connect=2.0)

@dataclass(frozen=True)
class Embedding:
    vector: list[float]
    input_tokens: int  # as counted (and billed) by Bedrock


class EmbeddingError(BedrockError):
    """Embedding failed. The message never contains the text or the API key."""


class Embedder(Protocol):
    model: str

    def embed(self, text: str) -> Embedding: ...


class BedrockEmbedder:
    def __init__(
        self,
        api_key: str,
        region: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = WORKER_TIMEOUT,
    ) -> None:
        self.model = model
        self.region = region
        self._url = (
            f"{runtime_url(region)}/model/{quote(model, safe='')}/invoke"
        )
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

    @metrics.outside_call("bedrock_embed")
    def embed(self, text: str) -> Embedding:
        if not text.strip():
            raise EmbeddingError("input", "Cannot embed empty text.")
        try:
            response = self._http.post(
                self._url,
                json={"inputText": text, "dimensions": EMBEDDING_DIMENSIONS, "normalize": True},
            )
        except httpx.TimeoutException:
            raise EmbeddingError("transient", "Bedrock did not answer in time.") from None
        except httpx.TransportError as exc:
            raise EmbeddingError(
                "transient", f"Could not reach Bedrock in {self.region}: {type(exc).__name__}."
            ) from None

        if response.status_code != 200:
            raise error_from(response, EmbeddingError)
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> Embedding:
        try:
            body = response.json()
            vector = body["embedding"]
            tokens = body["inputTextTokenCount"]
        except (ValueError, KeyError, TypeError):
            raise EmbeddingError("transient", "Bedrock returned an unexpected response.") from None
        if (
            not isinstance(vector, list)
            or len(vector) != EMBEDDING_DIMENSIONS
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in vector
            )
        ):
            raise EmbeddingError(
                "configuration",
                f"Bedrock returned an embedding that is not {EMBEDDING_DIMENSIONS} numbers; "
                f"is {self.model} a Titan Text Embeddings V2 model?",
            )
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise EmbeddingError("transient", "Bedrock returned an invalid token count.")
        return Embedding([float(v) for v in vector], tokens)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "BedrockEmbedder":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def get_embedder(
    transport: httpx.BaseTransport | None = None, timeout: httpx.Timeout = WORKER_TIMEOUT
) -> BedrockEmbedder:
    """An embedder configured from MEMCISIVE_BEDROCK_* settings. Close it when done."""
    return BedrockEmbedder(
        api_key=config.get_bedrock_api_key(),
        region=config.get_bedrock_region(),
        model=config.get_embedding_model(),
        transport=transport,
        timeout=timeout,
    )


def check(embedder: BedrockEmbedder, text: str) -> tuple[Embedding, float]:
    """Embed one text and return it with the round-trip time in seconds (`memcisive bedrock check`)."""
    started = time.monotonic()
    embedding = embedder.embed(text)
    return embedding, time.monotonic() - started
