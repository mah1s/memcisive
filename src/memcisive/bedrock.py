"""What memcisive's Amazon Bedrock clients share: errors, and their classification.

memcisive calls two Bedrock models, both with a Bedrock API key as a bearer token
(no AWS SDK or IAM request signing), at https://bedrock-runtime.<region>.amazonaws.com:

- embeddings (Titan Text Embeddings V2): memcisive.embeddings, by memcisive worker and for search queries
- reranking (Cohere Rerank 3.5): memcisive.rerank, for search

(Condensing uses an LLM on the Anthropic API instead: memcisive.llm. Its errors use
the same kinds.)

Failures raise a BedrockError subclass, whose `kind` says what to do:

- "transient": throttling, Bedrock or network trouble. Retry later.
- "configuration": bad or expired API key, no access to the model, wrong
  region or model id. Retrying won't help until someone fixes the settings.
- "input": Bedrock rejected this request's text. Retrying won't help.
"""

from typing import Literal

import httpx2 as httpx

ErrorKind = Literal["transient", "configuration", "input"]

# Bedrock error types (x-amzn-ErrorType header) and how to treat them.
_CONFIGURATION_ERRORS = {
    "AccessDeniedException",
    "UnrecognizedClientException",
    "ResourceNotFoundException",
    "ExpiredTokenException",
}
_INPUT_ERRORS = {"ValidationException"}
_TRANSIENT_ERRORS = {
    "ThrottlingException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "InternalServerException",
}
TRANSIENT_STATUS = frozenset({408, 424, 429, 500, 502, 503, 504, 529})


class BedrockError(Exception):
    """A Bedrock call failed. Messages never contain the request's text or the API key."""

    def __init__(self, kind: ErrorKind, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status


def runtime_url(region: str) -> str:
    return f"https://bedrock-runtime.{region}.amazonaws.com"


def kind_of_status(status: int) -> ErrorKind:
    """For an HTTP error status without a recognised Bedrock error type."""
    if status in TRANSIENT_STATUS:
        return "transient"
    if status == 400:
        return "input"
    # Other 4xx (401, 403, 404, ...) point at memcisive's setup, other 5xx at Bedrock.
    return "configuration" if status < 500 else "transient"


def error_from(response: httpx.Response, error_class: type[BedrockError] = BedrockError,
               rejected: str = "the text was rejected") -> BedrockError:
    """The error for a failed InvokeModel response."""
    status = response.status_code
    error_type = response.headers.get("x-amzn-ErrorType", "").split(":")[0]
    try:
        body = response.json()
        message = str(body.get("message") or body.get("Message") or "")
    except (ValueError, AttributeError):
        message = ""
    label = f"Bedrock {error_type or 'error'} (HTTP {status})"
    detail = f"{label}: {message[:300]}" if message else label

    if error_type in _TRANSIENT_ERRORS or status in TRANSIENT_STATUS:
        kind: ErrorKind = "transient"
    elif error_type in _CONFIGURATION_ERRORS or status in (401, 403, 404):
        kind = "configuration"
    elif error_type in _INPUT_ERRORS or status == 400:
        kind = "input"
    else:
        kind = kind_of_status(status)
    if kind == "input":
        # Bedrock's message may quote the input, so it isn't kept: error text can
        # end up in logs and embedding_jobs.last_error, which aren't private per client.
        return error_class("input", f"{label}: {rejected}.", status)
    return error_class(kind, detail, status)
