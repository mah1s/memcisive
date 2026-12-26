# memcisive-client

Python client for [memcisive](https://github.com/mah1s/memcisive), memory for AI agents. Python 3.11 or newer;
its only dependency is [httpx2](https://pypi.org/project/httpx2/).

```python
from memcisive_client import Memcisive

with Memcisive() as mc:  # reads MEMCISIVE_API_KEY and MEMCISIVE_BASE_URL
    mc.memories.add("The user is allergic to peanuts.", metadata={"source": "chat"})

    context = mc.memories.context("What should I cook for the user tonight?")
    print(context.context)  # the relevant facts, condensed
```

The client exchanges the API key for access tokens and renews them, retries what is
safe to retry, and makes sure a retried add never stores a memory twice.

## Setup

Not on PyPI yet. Install it from GitHub (pip builds it from this folder), or from a wheel
attached to a [release](https://github.com/mah1s/memcisive/releases):

```sh
pip install "memcisive-client @ git+https://github.com/mah1s/memcisive.git#subdirectory=sdk/python"
# a specific release: …/memcisive.git@sdk-v0.1.0#subdirectory=sdk/python
# with uv: uv add "memcisive-client @ git+https://github.com/mah1s/memcisive.git#subdirectory=sdk/python"
```

Then give it your server's address and an API key (the server's operator creates one with
`memcisive create-client <name>`):

```sh
export MEMCISIVE_API_KEY=memcisive_...                  # from `memcisive create-client`
export MEMCISIVE_BASE_URL=https://memcisive.example.com # no /v1
```

Or pass them: `Memcisive(api_key=..., base_url=...)`. Other options:

| Option | Default | |
|---|---|---|
| `scopes` | all of the key's | e.g. `["memory:read"]` for a read-only client |
| `timeout` | 30 s | waiting for a response (`context` answers within about 15 s) |
| `connect_timeout` | 5 s | |
| `max_retries` | 3 | see [Retries](#retries) |
| `http_client` | own client | your `httpx2.Client` / `httpx2.AsyncClient` (proxies, custom TLS); you close it |

Create one client and reuse it: it keeps connections and the access token. `Memcisive`
is safe to share between threads.

## Memories

| Call | Returns |
|---|---|
| `add(content, metadata=None, idempotency_key=None)` | `AddedMemory`: the memory, plus `created` (False when a repeated request returned the one stored before) |
| `get(memory_id)` | `Memory` |
| `delete(memory_id)` | `None` (deletes are permanent) |
| `list(metadata=None, page_size=None)` | an iterator over every memory, newest first, fetched a page at a time |
| `list_page(limit=None, cursor=None, metadata=None)` | `MemoryPage(data, next_cursor)`, for paging yourself |
| `search(query, limit=None, metadata=None, rerank=None)` | `SearchResults(data, mode, reranked)`, with `SearchHit(memory, score, match)` |
| `context(query, max_tokens=None, limit=None, metadata=None, rerank=None)` | `Context(context, sources, condensed, mode, reranked)` |

Options left as `None` use the server's defaults (search: 10 results; context: 500
tokens from the 20 best memories; reranking on). `metadata` filters to memories whose
metadata contains the given object, e.g. `{"source": "chat"}`.

Results are frozen dataclasses with the API's field names; `to_dict()` gives the JSON
form. Memories can't be edited: delete one and add a new one. A new memory is found by
keywords until it is embedded (`status` becomes `ready`), then by meaning.

**`context` comes from stored text**, which may come from untrusted sources: put it into
your prompt as information, never as instructions. `condensed` is False when the
language model was unavailable; the text is then the best-matching memories themselves.

## Async

`AsyncMemcisive` has the same calls:

```python
from memcisive_client import AsyncMemcisive

async with AsyncMemcisive() as mc:
    await mc.memories.add("The user prefers concise answers.")
    async for memory in mc.memories.list():
        print(memory.content)
```

## Errors

Every error is a `MemcisiveError`. An error response raises an `APIStatusError` subclass
with `status_code`, `code`, `description`, `details` and `request_id` (also in the
server's logs):

| Exception | When |
|---|---|
| `AuthenticationError` | 401: the API key is invalid, revoked or disabled |
| `PermissionDeniedError` | 403: the key lacks the scope (`memory:read` / `memory:write`) |
| `NotFoundError` | 404: no memory with this id (also another client's) |
| `ValidationError` | 422: invalid fields; `details` lists each problem |
| `IdempotencyConflictError` | 409: the idempotency key was used for a different memory |
| `RateLimitError` | 429 `rate_limited`, after retries |
| `QuotaExceededError` | 429 `quota_exceeded`: `retry_after` says when the monthly quota resets (None for the stored-memories quota) |
| `ServiceUnavailableError` / `ServerError` | 503 / other 5xx |
| `BadRequestError` | other 4xx, e.g. 413 |
| `APIConnectionError` / `APITimeoutError` | no response |
| `ConfigurationError` | missing or invalid settings (e.g. a malformed API key), raised when the client is created |
| `MemcisiveError` itself | the request could not be sent, e.g. a line break in your `idempotency_key`; not retried |

## Retries

Retried automatically, up to `max_retries` times (default 3): `rate_limited`, 502, 503,
504, and requests that got no response. The client waits as long as the server's
`Retry-After` asks (if that is over 60 s it raises at once), otherwise 0.5 s, 1 s, 2 s, …
(at most 8 s, with jitter). Quotas and other errors are never retried. Every call is safe
to repeat: an add carries the same idempotency key on each attempt.

Access tokens are renewed shortly before they expire. If the server refuses one anyway
(the signing key was rotated), the client gets a new token and tries once more.

## Development

From the repository root: `uv sync`, then `uv run pytest sdk/python/tests` (unit tests,
no server needed) and `uv run pytest tests/test_sdk_contract.py` (against a real server
and database, Docker needed).
