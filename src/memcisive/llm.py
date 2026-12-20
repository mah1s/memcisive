"""The LLM that condenses memories (/v1/memories/context), and its Anthropic API provider.

The condenser depends only on the `LLM` protocol (complete -> Completion, LLMError);
AnthropicLLM is the one provider so far.

Uses the official `anthropic` SDK with memcisive's own settings, never the SDK's
ANTHROPIC_* environment variables:

- MEMCISIVE_ANTHROPIC_API_KEY (or _FILE): needed by `memcisive serve` only; workers don't call the LLM.
- MEMCISIVE_LLM_MODEL: default claude-haiku-5-5.
- MEMCISIVE_LLM_INFERENCE_GEO: where Anthropic may process requests. Unset (default):
  not sent, so anywhere. "us": US only, at a higher price.

Memory text sent here leaves AWS and is processed by Anthropic (embeddings and
reranking stay on Bedrock). Requests are made while a client waits, so they have
a short timeout and one retry. Failures raise LLMError, whose `kind` is
"transient", "configuration" or "input" as for Bedrock (see memcisive.bedrock).
Thinking is off by default: the tasks are short, and thinking tokens would
count against `max_tokens`, which bounds the answer's length.
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import httpx2 as httpx

from memcisive import config, metrics
from memcisive.bedrock import ErrorKind, kind_of_status
from memcisive.usage import Usage

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com"
LLM_TIMEOUT = httpx.Timeout(20.0, connect=2.0)
LLM_RETRIES = 1  # the SDK retries throttling, overload and connection errors


class LLMError(Exception):
    """Calling the LLM failed. The message never contains the prompt or the API key."""

    def __init__(self, kind: ErrorKind, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int  # as counted (and billed) by Anthropic
    output_tokens: int
    # end_turn, max_tokens (text cut off), refusal (the model declined; text may be empty), ...
    stop_reason: str | None

    def usage(self, model: str) -> Usage:
        return Usage(model, requests=1, input_tokens=self.input_tokens,
                     output_tokens=self.output_tokens)


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int,
                 schema: dict[str, Any] | None = None, effort: str = "low",
                 thinking: bool = False, timeout: float | None = None) -> Completion: ...


class AnthropicLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        inference_geo: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = LLM_TIMEOUT,
        max_retries: int = LLM_RETRIES,
    ) -> None:
        self.model = model
        self.inference_geo = inference_geo
        self._client = anthropic.Anthropic(
            # Both explicit, so ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL etc. are ignored.
            api_key=api_key,
            base_url=ANTHROPIC_API_URL,
            http_client=anthropic.DefaultHttpxClient(transport=transport, follow_redirects=False),
            timeout=timeout,
            max_retries=max_retries,
        )

    @metrics.outside_call("anthropic")
    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict[str, Any] | None = None,
        effort: str = "low",
        thinking: bool = False,
        timeout: float | None = None,
    ) -> Completion:
        """One request: `system` instructions and one `user` message. With `schema`
        (JSON Schema), the answer is JSON matching it (structured outputs). With
        `timeout` (seconds), the request gets that long in all and is not retried,
        for callers with a deadline; otherwise the client's timeout and retry apply."""
        output_config: dict[str, Any] = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        options: dict[str, Any] = {}
        if self.inference_geo is not None:
            options["inference_geo"] = self.inference_geo
        client = self._client
        if timeout is not None:
            client = client.with_options(
                timeout=httpx.Timeout(timeout, connect=min(timeout, LLM_TIMEOUT.connect)),
                max_retries=0)
        try:
            message = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
                thinking={"type": "adaptive"} if thinking else {"type": "disabled"},
                **options,
            )
        except anthropic.APIError as exc:
            raise _error_from(exc) from None
        text = "".join(block.text for block in message.content if block.type == "text")
        return Completion(text, message.usage.input_tokens, message.usage.output_tokens,
                          message.stop_reason)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AnthropicLLM":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _error_from(exc: anthropic.APIError) -> LLMError:
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMError("transient", "The Anthropic API did not answer in time.")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMError("transient", "Could not reach the Anthropic API.")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        kind: ErrorKind = "input" if status == 413 else kind_of_status(status)
        label = f"Anthropic API error (HTTP {status})"
        if kind == "input":  # the message may quote the prompt, which holds memories
            return LLMError("input", f"{label}: the request was rejected.", status)
        detail = _message(exc)[:300]
        return LLMError(kind, f"{label}: {detail}" if detail else label, status)
    return LLMError("transient", f"Unexpected response from the Anthropic API: "
                                 f"{type(exc).__name__}.")


def _message(exc: anthropic.APIStatusError) -> str:
    body = exc.body
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
    return ""


def get_llm(transport: httpx.BaseTransport | None = None) -> AnthropicLLM:
    """A client configured from MEMCISIVE_ANTHROPIC_API_KEY and MEMCISIVE_LLM_*. Close it when done."""
    return AnthropicLLM(
        api_key=config.get_anthropic_api_key(),
        model=config.get_llm_model(),
        inference_geo=config.get_llm_inference_geo(),
        transport=transport,
    )


def check(llm: LLM) -> tuple[Completion, float]:
    """A tiny request, with its round-trip time in seconds (`memcisive llm check`)."""
    started = time.monotonic()
    completion = llm.complete(
        "You are a connection check.", "Reply with the single word OK.", max_tokens=16
    )
    return completion, time.monotonic() - started


def check_llm_settings() -> None:
    """Startup check: condensing needs an Anthropic API key outside development (fail closed)."""
    config.get_llm_model()  # always validate what is set
    config.get_llm_inference_geo()
    if config.anthropic_api_key_configured():
        config.get_anthropic_api_key()  # set: must also be readable (and not set twice)
        return
    if config.get_env() != "development":
        raise RuntimeError(
            "MEMCISIVE_ANTHROPIC_API_KEY is not set. The API server needs an Anthropic API key "
            "to condense memories (/v1/memories/context)."
        )
    logger.warning(
        "MEMCISIVE_ANTHROPIC_API_KEY is not set: memories will not be condensed. "
        "Allowed only because MEMCISIVE_ENV=development."
    )


# One client (and HTTP connection pool) per process, like the database pool.
_lock = threading.Lock()
_clients: dict[tuple[str, str, str | None], AnthropicLLM] = {}


def get_process_llm() -> AnthropicLLM | None:
    """The API server's client, or None when no Anthropic API key is configured
    (allowed only in development)."""
    if not config.anthropic_api_key_configured():
        return None
    key = (config.get_anthropic_api_key(), config.get_llm_model(), config.get_llm_inference_geo())
    with _lock:
        client = _clients.get(key)
        if client is None:
            client = _clients[key] = get_llm()
    return client


def close_process_llms() -> None:
    with _lock:
        for client in _clients.values():
            client.close()
        _clients.clear()
