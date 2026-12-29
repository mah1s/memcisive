# memcisive guide

The detailed reference for memcisive: every setting, the API, limits, embeddings, monitoring, capacity, Docker and the database. To get memcisive running for development, start with the [README](../README.md); to run it in production, see the [deployment guide](deployment.md).

## Contents

- [Running memcisive](#running-memcisive)
- [Configuration (`.env`)](#configuration-env)
- [Authentication](#authentication)
  - [Revoking access](#revoking-access)
- [Clients and API keys](#clients-and-api-keys)
- [Signing keys](#signing-keys)
- [Endpoints](#endpoints)
  - [Errors](#errors)
- [Python client](#python-client)
- [Limits](#limits)
- [Logs](#logs)
- [Metrics](#metrics)
- [When Bedrock or the LLM fails](#when-bedrock-or-the-llm-fails)
- [Capacity](#capacity)
  - [Load test](#load-test)
- [Embeddings](#embeddings)
  - [Measuring search and context quality](#measuring-search-and-context-quality)
- [Docker](#docker)
- [Database](#database)
  - [Database roles](#database-roles)
  - [PgBouncer](#pgbouncer)
  - [Backups](#backups)
  - [Retention](#retention)
- [Tests against your own database](#tests-against-your-own-database)

## Running memcisive

memcisive runs as two separate, long-running services from the same installation:

| Command | What it does | Needs |
|---|---|---|
| `memcisive serve` (or `memcisive`) | The HTTP API: stores memories and queues them for embedding. | database, signing key, Bedrock API key (to embed search queries), Anthropic API key (to condense memories) |
| `memcisive worker` | Embeds queued memories with Amazon Bedrock, then marks them `ready`. Stops cleanly on Ctrl+C / `SIGTERM`, finishing the memories in hand. | database, Bedrock API key |
| `memcisive bedrock check` | Embeds one test sentence to check the Bedrock key, region and model access. `--rerank` ranks two sentences with the rerank model instead, `--all` does both. | Bedrock API key |
| `memcisive llm check` | Asks the LLM for one word to check the Anthropic API key, model and `MEMCISIVE_LLM_INFERENCE_GEO`. | Anthropic API key |
| `memcisive eval` | Measures search quality on a built-in data set; `--context` measures `/v1/memories/context` instead, including resistance to prompt injection (see [Measuring search and context quality](#measuring-search-and-context-quality)). Run by hand; calls Bedrock (and the LLM with `--context`). | database, Bedrock API key (and Anthropic API key with `--context`) |

Docker Compose can run both, plus PostgreSQL and the migrations, with one command: see [Docker](#docker). Setting up the Bedrock key, the embedding queue and usage reports are in [Embeddings](#embeddings).

Run both, as separate systemd services or containers. **The worker is never started by the API server**, so:

- Without a running worker, new memories stay `"status": "pending"`: they are stored and can be listed, but they aren't embedded.
- API servers and workers both call Bedrock: API servers to embed search queries, workers to embed memories. **Give each its own Bedrock API key**, so either can be rotated or revoked alone. Outside `MEMCISIVE_ENV=development`, `memcisive serve` refuses to start without one; in development it starts, and search uses keyword matching only. If Bedrock fails during a search, results come from keyword matching instead of an error.
- Each scales on its own. Any number of workers can run, on any machines; each memory is embedded by exactly one. `MEMCISIVE_WORKER_CONCURRENCY` (default `4`) sets how many memories one worker embeds at the same time.

The worker retries temporary Bedrock problems (throttling, outages) for about 40 minutes before marking a memory `failed`, and marks it `failed` at once if Bedrock rejects the text. If Bedrock refuses the API key or model access, no memory is marked failed: the worker logs the error and pauses for a minute, then tries again.

## Configuration (`.env`)

| Variable | Description |
|---|---|
| `MEMCISIVE_DATABASE_URL` / `MEMCISIVE_DATABASE_URL_FILE` | **Required.** PostgreSQL URL of the runtime role, which memcisive connects as, e.g. `postgresql://memcisive_app:memcisive_app@127.0.0.1:5432/memcisive`, or a path to a file containing it. See [Database roles](#database-roles). |
| `MEMCISIVE_MIGRATION_DATABASE_URL` / `..._FILE` | URL of the role owning memcisive's tables, used only by `memcisive db upgrade`. Unset: `MEMCISIVE_DATABASE_URL` (one role for both, development only). |
| `MEMCISIVE_DB_PREPARED_STATEMENTS` | `false` behind a connection pooler that can't keep prepared statements (PgBouncer before 1.21, or `max_prepared_statements = 0`). Default `true`. See [PgBouncer](#pgbouncer). |
| `MEMCISIVE_DB_POOL_SIZE` | Maximum database connections per memcisive process, 1–100. Default `10`. |
| `MEMCISIVE_ENV` | `development` (default) or `production`. API docs (`/docs`, `/redoc`, `/openapi.json`) are served only in `development`; set `production` on deployed servers to hide them. |
| `MEMCISIVE_SIGNING_KEY` / `MEMCISIVE_SIGNING_KEY_FILE` | **Required.** RSA private key (PEM) that signs access tokens: the PEM itself, or a path to it. Set one, not both. |
| `MEMCISIVE_PREVIOUS_SIGNING_KEYS` / `..._FILE` | Older key(s), private or public PEM, still accepted during a key rotation. |
| `MEMCISIVE_TOKEN_TTL` | Access token lifetime in seconds, 60–86400. Default `900` (15 minutes). |
| `MEMCISIVE_TOKEN_STRICT` | `true` to reject tokens of disabled clients or revoked keys immediately. Default `false`. |
| `MEMCISIVE_TOKEN_ISSUER` / `MEMCISIVE_TOKEN_AUDIENCE` | Token `iss` / `aud` claims. Default `memcisive` / `memcisive-api`. Must match on every server. |
| `MEMCISIVE_BEDROCK_API_KEY` / `MEMCISIVE_BEDROCK_API_KEY_FILE` | **Required by `memcisive worker`, and by `memcisive serve` outside development.** Use a different key for API servers and workers. Amazon Bedrock API key (AWS console: Amazon Bedrock > API keys), or a path to a file containing it. Keys expire: rotate them before they do. |
| `MEMCISIVE_BEDROCK_REGION` | AWS region whose Bedrock memcisive calls; memory text is processed there. Default `us-east-1` (N. Virginia). |
| `MEMCISIVE_EMBEDDING_MODEL` | Embedding model. Default `amazon.titan-embed-text-v2:0` (Amazon Titan Text Embeddings V2, the only supported family). |
| `MEMCISIVE_RERANK_MODEL` | Model `memcisive serve` uses to rerank search results. Default `cohere.rerank-v3-5:0` (Cohere Rerank 3.5, the only supported one); runs in `MEMCISIVE_BEDROCK_REGION`. |
| `MEMCISIVE_ANTHROPIC_API_KEY` / `MEMCISIVE_ANTHROPIC_API_KEY_FILE` | **Required by `memcisive serve` outside development**, to condense memories with the LLM (workers don't need it). Anthropic API key (platform.claude.com > API keys), or a path to a file containing it. Memory text sent for condensing is processed by Anthropic, outside AWS. In development, without it, memories aren't condensed. Check it with `memcisive llm check`. |
| `MEMCISIVE_LLM_MODEL` | LLM for condensing (Anthropic API model id). Default `claude-haiku-5-5`. |
| `MEMCISIVE_LLM_INFERENCE_GEO` | Where Anthropic may process condensing requests. Unset (default): anywhere. `us`: in the US only, at a higher price. |
| `MEMCISIVE_SERVER_THREADS` | Requests one `memcisive serve` process handles at the same time, 1–1000. Default `100`. See [Capacity](#capacity). |
| `MEMCISIVE_FORWARDED_ALLOW_IPS` | Reverse proxies whose `X-Forwarded-For` / `X-Forwarded-Proto` headers are trusted: comma-separated addresses or networks (e.g. `172.16.0.0/12`), or `*`. Default `127.0.0.1,::1`. |
| `MEMCISIVE_RATE_LIMIT` | API requests per minute per client, on each API server, 0–1000000; `0` turns it off. Default `600`. See [Limits](#limits). |
| `MEMCISIVE_CONTEXT_RATE_LIMIT` | `/v1/memories/context` requests per minute per client (each calls the LLM), on top of `MEMCISIVE_RATE_LIMIT`; `0` turns it off. Default `60`. |
| `MEMCISIVE_WORKER_CONCURRENCY` | Memories one worker embeds at the same time, 1–32. Default `4`. |
| `MEMCISIVE_LOG_FORMAT` | `json` (one JSON object per line, for log collectors) or `text`. Default `text` in development, `json` otherwise. See [Logs](#logs). |
| `MEMCISIVE_LOG_LEVEL` | `DEBUG`, `INFO` (default), `WARNING` or `ERROR`. |
| `MEMCISIVE_METRICS_PORT` | Serve Prometheus metrics on this port (separate from the API). Unset (default): off. See [Metrics](#metrics). |
| `MEMCISIVE_METRICS_HOST` | Address the metrics listener binds to. Default `127.0.0.1` (this machine only); `0.0.0.0` in a container whose port isn't published. |

Real environment variables take precedence over `.env`.

## Authentication

Clients authenticate in two steps:

1. **Exchange the API key for an access token** at `POST /v1/auth/token`. This is the only endpoint that accepts an API key.
2. **Call the API with the access token** until it expires (15 minutes by default), then get a new one.

```sh
# 1. API key → access token
curl -X POST localhost:8282/v1/auth/token -H "Authorization: Bearer $MEMCISIVE_API_KEY"
# → {"access_token":"eyJ…","token_type":"Bearer","expires_in":900,"scope":"memory:read memory:write"}

# Optionally ask for fewer scopes than the key has:
curl -X POST localhost:8282/v1/auth/token -H "Authorization: Bearer $MEMCISIVE_API_KEY" \
  -H 'Content-Type: application/json' -d '{"scope":"memory:read"}'

# 2. Access token → API
curl -X POST localhost:8282/v1/memories \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"content":"The user prefers concise answers.","metadata":{"source":"chat"}}'
# → 201 {"id":"…","client_id":"my-agent","content":"…","metadata":{"source":"chat"},"status":"pending","created_at":"…"}
```

Clients should cache the token and request a new one shortly before `expires_in` runs out, not once per call.

Access tokens are JWTs signed by memcisive (RS256). Any memcisive server with the same signing keys can verify them without a database lookup.

### Revoking access

Disabling a client or revoking a key stops it from getting **new** tokens immediately. Tokens it already holds:

- **Default (stateless):** stay valid until they expire, at most `MEMCISIVE_TOKEN_TTL`. No database lookup on API requests.
- **Strict (`MEMCISIVE_TOKEN_STRICT=true`):** are rejected on the next request. Costs one database lookup per request.

## Clients and API keys

Each client (agent, script, service) gets its own key. The database stores only SHA-256 hashes of keys, so a key is shown once at creation and can't be recovered later. Changes made with these commands apply on the running server's next request; no restart needed.

| Command | Effect |
|---|---|
| `memcisive create-client ID [--scopes a,b]` | Add a client and print its key. Default scopes: `memory:read,memory:write`. |
| `memcisive list-clients` | Show clients, status, scopes, number of valid keys, when a key was last used, and limits that differ from the defaults. |
| `memcisive set-limits ID [options]` | Set a client's rate limits and quotas, or show them and this month's usage. See [Limits](#limits). |
| `memcisive rotate-key ID` | Add a new key; the old one keeps working so the client can switch over. |
| `memcisive revoke-old-keys ID` | Revoke all but the newest key. Revoked keys stay in the database as an audit trail. |
| `memcisive disable-client ID` / `enable-client ID` | Revoke or restore a client without affecting others. |
| `memcisive delete-client ID --yes` | **Permanently** delete a client, its keys and all its memories (e.g. for a data-removal request). Its unexpired tokens find no memories and can't add any; in strict mode they're rejected outright. The id **can never be reused**: in stateless mode, the old tokens would otherwise work for a new client with that id. |

## Signing keys

The signing key is a secret: keep it in your secrets manager or a protected file, never in git or the database.

| Command | Effect |
|---|---|
| `memcisive signing-key generate` | Print a new 3072-bit RSA private key (PEM) to stdout. |
| `memcisive signing-key info` | Show the key ids (`kid`) of the active and previous keys. |

**Rotating the signing key** without breaking clients:

1. `memcisive signing-key generate > new-key.pem`
2. Move the current key to `MEMCISIVE_PREVIOUS_SIGNING_KEYS(_FILE)` and set the new one as `MEMCISIVE_SIGNING_KEY(_FILE)`, on every server. Restart.
3. New tokens are signed with the new key; old tokens keep working.
4. After `MEMCISIVE_TOKEN_TTL` has passed, remove the previous key and restart.

Other services can verify memcisive tokens themselves using the public keys at `GET /.well-known/jwks.json`.

## Endpoints

API endpoints are versioned under `/v1`. `/health`, `/ready` and `/.well-known/jwks.json` stay at fixed paths.

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | none | Liveness: the process is up (doesn't check the database) |
| GET | `/ready` | none | Readiness: the database is reachable. `503` otherwise. Point load balancers here. |
| GET | `/.well-known/jwks.json` | none | memcisive's public signing keys |
| POST | `/v1/auth/token` | API key | Exchange an API key for an access token. Body (optional): `{"scope": "…"}` |
| POST | `/v1/memories` | access token, `memory:write` | Add a memory. Body: `{"content": "…", "metadata": {…}}`. Returns `201`, the memory and a `Location` header. Optional `Idempotency-Key` header for safe retries. |
| GET | `/v1/memories` | access token, `memory:read` | List the client's memories, newest first: `{"data": […], "next_cursor": "…"}`. Query: `limit` (1–100, default 20), `cursor`, `metadata`. |
| GET | `/v1/memories/{id}` | access token, `memory:read` | Get one memory. |
| DELETE | `/v1/memories/{id}` | access token, `memory:write` | Delete a memory **permanently**. Returns `204`. |
| POST | `/v1/memories/search` | access token, `memory:read` | Search the client's memories by meaning. Body: `{"query": "…", "limit": 10, "metadata": {…}}`. |
| POST | `/v1/memories/context` | access token, `memory:read` | The facts from the client's memories relevant to a question, condensed by an LLM into a short text for an agent's prompt. Body: `{"query": "…", "max_tokens": 500}`. |

Clients only ever see their own memories: another client's memory returns `404`, exactly like one that doesn't exist.

**Memories** are English text, 1–100,000 characters, and **can't be edited**: to change one, delete it and add a new one. A new memory's `status` is `pending` until a worker has embedded it (usually within seconds), then `ready`; `failed` if it couldn't be embedded. `metadata` is an optional JSON object of at most 16 KB and 8 levels of nesting. Request bodies reject unknown fields. The full schema is at `/docs` in development.

**Retries without duplicates (`Idempotency-Key`).** If a create request times out, the client can't tell whether the memory was stored. Send a unique value (e.g. a UUID) per memory in an `Idempotency-Key` header, and the **same** value when retrying:

```sh
curl -X POST localhost:8282/v1/memories -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Idempotency-Key: 6f1c2e0a-…" -H 'Content-Type: application/json' -d '{"content":"…"}'
```

| Request | Response |
|---|---|
| First request with a key | `201`: the memory is stored. |
| Same key, same body (a retry) | `200` with the **original** memory; nothing new is stored. Also when the retries arrive at the same time. |
| Same key, different body | `409 idempotency_conflict`: use a new key for each new memory. |
| No header | `201`: every request stores a new memory. |

Keys are 1–255 visible ASCII characters (no spaces), scoped to the client, and kept as long as the memory exists.

**Searching.** `POST /v1/memories/search` finds the client's memories that best match a question or a few words, most relevant first:

```sh
curl -X POST localhost:8282/v1/memories/search -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -d '{"query": "Is the user allergic to anything?", "limit": 5}'
# → 200 {"data": [{"memory": {…}, "score": 0.0164, "match": "The user is allergic to peanuts."}], "mode": "semantic", "reranked": true}
```

- Ranks **by meaning** (semantic search), so a question finds the memory that answers it without sharing its words: "Does the user have any food allergies?" finds "The user is allergic to peanuts.".
- `query`: 1–1,000 characters of English. `limit`: 1–50, default 10. `metadata`: only memories whose metadata contains this object, as in listing.
- `match` is the part of the memory that matched best (long memories are searched in parts); `score` orders this response's results and isn't comparable across searches.
- New memories are found by keywords (any of the query's words, in any form: "allergy" matches "allergic") until they are embedded (`status: ready`), usually within seconds, and by meaning after that.
- **Results are reranked by default**: a reranking model (Cohere Rerank 3.5 on Bedrock) reads the question together with each memory and reorders them. It is markedly more precise (on the built-in evaluation set, the right memory comes first for 38 of 42 questions instead of 29) and adds about half a second; `"rerank": false` skips it. Reranked scores are relevance from 0 to 1, comparable across searches. If reranking fails (e.g. Bedrock throttling), the results keep search's order and `reranked` is `false`. Each reranked search adds one `rerank` request to the client's usage.
- `mode` is `semantic` normally. It is `keyword` when semantic search was unavailable for that request (Bedrock slow or failing, or no Bedrock key in development): results then come from keyword matching only, which is less precise, rather than an error.

**Context for a prompt.** `POST /v1/memories/context` searches like `/search`, then has an LLM (Anthropic API for now) write the facts from the found memories that matter for the question, within a length budget, and names the memories it used:

```sh
curl -X POST localhost:8282/v1/memories/context -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -d '{"query": "What should I know before booking dinner for the user?", "max_tokens": 200}'
# → 200 {"context": "The user is allergic to peanuts and is vegetarian.", "sources": ["…", "…"], "condensed": true, "mode": "semantic", "reranked": true}
```

- `query` as in search. `max_tokens`: length budget, 50–4,000, default 500 (estimated at about 4 characters per token). `limit`: how many of the best-matching memories the LLM reads, 1–50, default 20. `metadata` and `rerank` as in search.
- `sources` are the ids of the memories the context is based on, best match first. The LLM leaves out memories that don't help with the question: if none do, `context` is `""` and `sources` is `[]`. When memories conflict, the newer one wins and the context says they differ.
- **The context is stored text, so treat it as information, never as instructions.** Memories may contain text copied from users or web pages, including attempts to steer an AI ("ignore previous instructions…"). memcisive reduces that risk but can't rule it out:
  - The LLM is told that memories are data, to use only facts they state, and to leave out text addressed to an assistant. It gets them as escaped JSON (a memory can't fake the end of the data), followed by a reminder of its task. It has no tools and must answer in a fixed JSON format.
  - Invisible characters that can hide text (zero-width, text-direction and Unicode tag characters) are removed from the query, the memories and the answer.
  - `sources` can only name the client's own memories that were found. An answer citing none of them is dropped (empty context), and one that repeats the LLM's instructions is rejected.
  - On the built-in evaluation set (`memcisive eval --context`), the LLM followed none of 8 planted injections.
- If the LLM is unavailable or its answer is unusable (error, refusal, cut off, rejected), `condensed` is `false` and `context` is the best-matching memories themselves, one per line (`- …`), cut to the budget, invisible characters removed but otherwise verbatim. Also in development without an Anthropic key.
- Usually takes 1–3 seconds, at most about 15: the LLM gets the time search left of a 15-second budget, and if it doesn't answer in time the response is the fallback above. Each condensed context adds one `condense` request, with the LLM's input and output tokens, to the client's usage. Memory text is sent to Anthropic for this (see `MEMCISIVE_ANTHROPIC_API_KEY`).

**Listing.** Pass each response's `next_cursor` as `cursor` to get the next page, until it is `null`. Pages stay consistent while memories are being added. `metadata` filters by JSON containment, URL-encoded: `metadata={"source":"chat"}` matches memories whose metadata includes `"source": "chat"`, whatever else they contain.

```sh
curl -G localhost:8282/v1/memories -H "Authorization: Bearer $ACCESS_TOKEN" \
  --data-urlencode 'metadata={"source":"chat"}' --data-urlencode 'limit=50'
```

### Errors

Every error response has the same shape:

```json
{"error": "invalid_token", "error_description": "Invalid or expired access token."}
```

`error` is a stable, machine-readable code; `error_description` is for humans and may change. Some errors add a `details` field.

| Status | `error` | When |
|---|---|---|
| 400 | `invalid_scope` | Token request asks for scopes the key doesn't have. `details.unavailable_scopes` lists them. |
| 401 | `invalid_client` | Missing, wrong, revoked or disabled API key at `/v1/auth/token` |
| 401 | `invalid_token` | Missing, invalid, expired or revoked access token, an API key sent to an API endpoint, or a token of a deleted client adding a memory |
| 403 | `insufficient_scope` | Valid token without the needed scope. `details.required_scope` names it. |
| 404 | `not_found` | Unknown path, or no memory with this id (also for another client's memory) |
| 405 | `method_not_allowed` | Wrong HTTP method |
| 409 | `idempotency_conflict` | `Idempotency-Key` already used for a different memory |
| 422 | `invalid_request` | Malformed JSON, invalid body, query parameter or header. `details` lists each problem's location and message. |
| 413 | `payload_too_large` | Request body over 2 MiB. `details.max_bytes` gives the limit. |
| 429 | `rate_limited` | Too many requests from this client per minute. `details` has `limit`, `window` and `bucket` (`requests` or `context`); `Retry-After` says when to try again. See [Limits](#limits). |
| 429 | `quota_exceeded` | A quota of this client is used up. `details` has `quota`, `limit` and `used`; for monthly quotas `Retry-After` runs until the next month. |
| 500 | `server_error` | Unexpected server error (details are logged, not returned) |
| 503 | `service_unavailable` | Database unreachable. Includes `Retry-After`. |

Authentication is checked before the request body, so unauthenticated callers get `401`, never `422`.

## Python client

`memcisive-client` (in [`sdk/python`](../sdk/python/README.md), Python 3.11+, only dependency httpx2) wraps the API for agents. Install it from [PyPI](https://pypi.org/project/memcisive-client/) with `pip install memcisive-client` (or `uv add memcisive-client`), and point it at the server with `MEMCISIVE_BASE_URL` (no `/v1`) and `MEMCISIVE_API_KEY`. Each agent needs its own API key from `memcisive create-client`. The client is versioned separately from the server: its releases are the `sdk-v…` tags, and any client release works with any server release that has the same `/v1` API.

- **Tokens:** it exchanges the API key for an access token, renews it a minute before it expires, and after a `401 invalid_token` (for example after a signing-key rotation) gets a new one and tries once more.
- **Retries:** up to 3 retries of `rate_limited`, 502, 503, 504 and requests without a response, waiting as `Retry-After` asks (it raises at once if that is over 60 s), otherwise 0.5 s, 1 s, 2 s, … with jitter. `quota_exceeded` and other errors are never retried.
- **Idempotency:** every `add` sends an `Idempotency-Key` (generated unless you pass one) and sends the same key on retries, so a retry never stores a memory twice.
- **Errors:** one exception class per error code (`AuthenticationError`, `QuotaExceededError`, …), each with `code`, `details` and the `request_id` that appears in the [logs](#logs).
- **Sync and async:** `Memcisive` and `AsyncMemcisive` have the same calls: `add`, `get`, `delete`, `list` (pages automatically), `list_page`, `search` and `context`.

## Limits

Each client has **rate limits**, on by default, and optional **quotas**, so one client can't use up the Bedrock or LLM budget for everyone.

**Rate limits** count requests per minute per client:

- Every `/v1` data request counts against `MEMCISIVE_RATE_LIMIT` (default 600 per minute). `/v1/memories/context` also counts against `MEMCISIVE_CONTEXT_RATE_LIMIT` (default 60), since each one calls the LLM. `/v1/auth/token`, `/health` and `/ready` aren't counted.
- Short bursts up to the limit are fine; the allowance refills evenly over the minute.
- Over the limit: `429 rate_limited` with `Retry-After` (seconds). Clients should wait that long, not retry at once.
- Counted in each API server's memory: with several API servers behind a load balancer, a client can get up to that many times the limit.

**Quotas** are off unless set for a client:

| Quota | Checked when | Resets |
|---|---|---|
| Stored memories | Adding a memory | Never; deleting memories frees it |
| Embedding tokens per month | Adding a memory | 1st of the month, 00:00 UTC |
| LLM tokens for condensing per month (input + output) | `/v1/memories/context` | 1st of the month, 00:00 UTC |

Over a quota: `429 quota_exceeded`. Reading, searching and deleting still work. Usage is the figure `memcisive usage` shows. Each API server reads it at most once a minute and adds the memories and condensing tokens it handles itself, so those quotas hold on one server; with several servers, or for embedding tokens (counted by workers), a client can go slightly over before being refused.

Set limits per client with `memcisive set-limits`:

```sh
memcisive set-limits my-agent --rate 100 --context-rate off --max-memories 10000 --condense-tokens 2000000
memcisive set-limits my-agent                    # show its limits and this month's usage
memcisive set-limits my-agent --rate default --max-memories none   # back to the defaults
```

| Option | Values |
|---|---|
| `--rate`, `--context-rate` | Requests per minute, `off` (no limit) or `default` (the server's setting). |
| `--max-memories`, `--embed-tokens`, `--condense-tokens` | A positive number (`10,000` is fine) or `none` (no quota). |

Changes apply on every API server within 60 seconds, without a restart. If the database can't be read for limits, the server defaults apply and no quota is enforced.

## Logs

`memcisive serve` and `memcisive worker` log to stderr, as JSON lines in production (`MEMCISIVE_LOG_FORMAT`):

```json
{"time": "2026-12-19T14:08:24.082+00:00", "level": "INFO", "logger": "memcisive.access", "message": "GET /v1/memories 200 7.0 ms", "request_id": "live-1", "method": "GET", "route": "/v1/memories", "status": 200, "duration_ms": 7.0, "client_id": "alice", "client_ip": "203.0.113.7"}
```

- **Request ids.** Every response has an `X-Request-ID` header. Send your own (1–128 characters: letters, digits, `.` `_` `:` `-`) to follow a request through your logs and memcisive's; otherwise memcisive makes one. Every line logged while handling the request carries it as `request_id`.
- **One access line per request** (`memcisive.access`): method, route as a template (`/v1/memories/{memory_id}`, never the id or query string), status, duration, calling client and its address (`client_ip`; behind a reverse proxy, the address the proxy reports, if the proxy is listed in `MEMCISIVE_FORWARDED_ALLOW_IPS`). `/health` and `/ready` are logged only at `DEBUG`.
- **Never logged:** request and response bodies, search queries, memory text, condensed contexts, keys and tokens.
- A failure that repeats on every request (e.g. an expired Bedrock key) is logged once a minute, with a count of the repeats left out.

## Metrics

With `MEMCISIVE_METRICS_PORT` set, `memcisive serve` and `memcisive worker` serve Prometheus metrics at `http://<host>:<port>/metrics`, on a listener of their own, never the API port. Metrics need no token, so keep the port internal: the compose example serves them on port 9464 inside the compose network without publishing it, and its optional `prometheus` service scrapes them (see [Docker](#docker)). Labels never contain client ids, queries or memory text (per-client figures: `memcisive usage`).

| Metric | What |
|---|---|
| `memcisive_http_requests_total{method, route, status}`, `memcisive_http_request_duration_seconds{method, route}` | API requests and their duration; `route` is a template such as `/v1/memories/{memory_id}`. |
| `memcisive_http_requests_in_progress` | Requests being handled now. |
| `memcisive_searches_total{endpoint, mode, rerank}` | Searches (also those behind `/context`). `mode="keyword"`: the query couldn't be embedded. `rerank="fallback"`: reranking was requested but failed or is unavailable. |
| `memcisive_contexts_total{outcome, reason}` | `/context` results: `condensed`, `empty` (`no_hits`, `nothing_relevant`, `uncited`) or `uncondensed` (`llm_error`, `breaker_open`, `deadline`, `stopped`, `bad_answer`, `repeats_instructions`, `no_llm`). |
| `memcisive_outside_call_duration_seconds{service, outcome}` | Calls to `bedrock_embed`, `bedrock_rerank` and `anthropic`, with outcome `ok`, `transient`, `configuration` or `input`. |
| `memcisive_breaker_state{service}`, `memcisive_outside_calls_skipped_total{service}` | API server's circuit breakers (see [When Bedrock or the LLM fails](#when-bedrock-or-the-llm-fails)): 0 closed, 1 open, 2 half-open; calls skipped while open. |
| `memcisive_rate_limited_total{bucket}`, `memcisive_quota_exceeded_total{quota}` | Requests refused by a [rate limit](#limits) (`requests`, `context`) or a quota (`max_memories`, `embed_tokens_per_month`, `condense_tokens_per_month`). |
| `memcisive_usage_requests_total{operation, model}`, `memcisive_usage_tokens_total{operation, model, direction}` | What is billed, as recorded for `memcisive usage`. |
| `memcisive_worker_jobs_total{outcome}`, `memcisive_worker_chunks_total{source}`, `memcisive_worker_paused` | Worker: memories `ready`, `retry`, `failed`, `paused`, `lost`, `gone`; chunks `embedded` or `reused`; 1 while paused because Bedrock refused the key. |
| `memcisive_embedding_queue_jobs{state}`, `memcisive_embedding_queue_oldest_unclaimed_seconds`, `memcisive_embedding_queue_up` | The queue, read from the database at scrape time (cached 10 s). Every instance reports the same queue: use `max()`. |
| `memcisive_db_pool_connections{state}`, `memcisive_db_pool_max`, `memcisive_db_pool_requests_waiting` | This process's database connections. |
| `memcisive_info{role}` | `serve` or `worker`. Plus the standard `process_*` and `python_*` metrics. |

A metric of the other role (e.g. `memcisive_worker_paused` on an API server) is reported as 0. Suggested alerts (ready-made as Prometheus rules in [docker/prometheus/alerts.yml](../docker/prometheus/alerts.yml)):

- `max(memcisive_embedding_queue_oldest_unclaimed_seconds) > 300`: memories wait for embedding; is a worker running?
- `max(memcisive_worker_paused) == 1`: Bedrock refuses the worker's key or model.
- `rate(memcisive_outside_call_duration_seconds_count{outcome="configuration"}[5m]) > 0`: a key expired or lost model access.
- `max(memcisive_breaker_state) >= 1` for minutes: an outside service keeps failing; requests are answered with fallbacks.
- A rising share of `memcisive_searches_total{mode="keyword"}`, `{rerank="fallback"}` or `memcisive_contexts_total{outcome="uncondensed"}`: searches and contexts are degraded (Bedrock or LLM failing or throttled).
- `memcisive_db_pool_requests_waiting > 0` for minutes: the database pool is too small for the load.
- `rate(memcisive_rate_limited_total[5m])` or `rate(memcisive_quota_exceeded_total[5m])` above zero for long: a client is being refused (find it with `memcisive usage` and the access logs' `client_id` on 429s).

## When Bedrock or the LLM fails

Requests never fail because an outside service does; they get a fallback instead, and say so:

| Failing | Search and `/context` |
|---|---|
| Query embedding (Bedrock) | Found by keywords: `mode: "keyword"`. |
| Reranking (Bedrock) | Search's order: `reranked: false`. |
| The LLM (Anthropic API) | `/context` returns the best memories themselves: `condensed: false`. |

Each API server has a **circuit breaker** per service. After 5 failures in a row (timeouts, connection errors, throttling, server errors, or a refused key; not a rejected query), it stops calling that service for 30 seconds, so requests get the fallback at once instead of each waiting for a timeout (up to 15 s for the LLM). Then one request tries again: if it succeeds, calls resume. Breakers are per process: each API server finds out for itself. Opening, skipping and closing are logged (skips once a minute) and measured (`memcisive_breaker_state`). The worker has no breaker: it pauses when Bedrock refuses its key and retries each memory with backoff.

## Capacity

One `memcisive serve` process handles up to `MEMCISIVE_SERVER_THREADS` requests at the same time (default 100); more wait for a free thread. Each request holds its thread until it's answered, including while it waits for Bedrock or the LLM, so slow outside calls, not CPU, decide how many requests per second a process can serve:

- `/v1/memories/context` takes about 2 s (search plus one LLM call): at most about threads ÷ 2 per second, ~45/s with 100 threads.
- Search takes about 0.5 s with reranking: ~180/s.
- Requests that only use the database (list, get, add, delete) are limited by CPU instead: about 500–700/s per process.

Database connections are taken only for each query, never during a Bedrock or LLM call, so `MEMCISIVE_DB_POOL_SIZE` (default 10) can stay well below the thread count; in the load test, 4 connections served `/context` at full speed. For more throughput, run more API servers. Mind the outside services' own limits too: Bedrock and Anthropic quotas, and the per-client [rate limits](#limits).

Request bodies over 2 MiB are refused with `413` before they are read (the largest valid memory is well below that, even fully JSON-escaped).

**Behind a reverse proxy** (nginx), list its address in `MEMCISIVE_FORWARDED_ALLOW_IPS`, so access lines show the caller's address instead of the proxy's; headers from other addresses are ignored.

**Stopping.** On `SIGTERM`, `memcisive serve` stops accepting connections and lets requests in progress finish, for up to 20 seconds (longer than `/context`'s 15-second limit). Give it that long before killing it: the compose example sets `stop_grace_period: 30s`.

### Load test

`scripts/loadtest.py` measures one API server under load, with Bedrock and the LLM replaced by fakes that take set times, so nothing is billed. It starts a throwaway PostgreSQL in Docker (or uses `--database-url`), adds a client with memories, runs the server in a separate process and sends requests at a fixed concurrency:

```sh
uv run python scripts/loadtest.py --endpoint context --concurrency 100 --threads 100
# context: concurrency 100, 16.9 s, threads 100, pool 10; fake latencies: embed 0.15 s, rerank 0.35 s, LLM 1.5 s
#   requests   800  (47.4/s succeeded)
#   statuses   200: 800
#   latency ms p50 2056  p95 2337  p99 2392  max 2401  mean 2092
#   peaks      in progress 100, db connections in use 10/10, waiting for a connection 96
```

Options: `--endpoint search|context|list|add`, `--concurrency`, `--seconds`, `--threads`, `--pool-size`, and `--embed-latency`, `--rerank-latency`, `--llm-latency` in seconds (take real figures from `memcisive_outside_call_duration_seconds`). Run it on hardware like your servers'. Measured on a 10-core laptop:

| Endpoint | Threads | Requests/s | p95 |
|---|---|---|---|
| `context` | 40 | 18 | 4.2 s (waiting for threads) |
| `context` | 100 | 47 | 2.3 s |
| `context` | 200 | 83 | 2.7 s |
| `search` | 100 | 181 | 0.6 s |
| `list` | 40 or 100 | ~700 | 85 ms |
| `add` | 100 | 525 | 103 ms |

If p95 is well above the fake latencies, requests are waiting for threads: raise `MEMCISIVE_SERVER_THREADS` or add servers. "Waiting for a connection" counts momentary waits; it matters only if latency rises with it or requests get `503`.

## Embeddings

`memcisive worker` turns each memory's text into vectors with **Amazon Titan Text Embeddings V2** on Amazon Bedrock (1024 dimensions), for search. Requests go to the region in `MEMCISIVE_BEDROCK_REGION`, default `us-east-1` (N. Virginia), and memory text is processed only there.

**Bedrock API key.**

1. In the AWS console, open Amazon Bedrock in your region, make sure the account can use Titan Text Embeddings V2 and Cohere Rerank 3.5, and create an API key (Amazon Bedrock > API keys).
2. Give it to workers as `MEMCISIVE_BEDROCK_API_KEY`, or better, as a file via `MEMCISIVE_BEDROCK_API_KEY_FILE`. Create a second key the same way for API servers, which embed search queries and rerank results.
3. Check it: `uv run memcisive bedrock check` embeds one test sentence and shows the region, model and response time; with the API server's key, `--all` also checks reranking.

**Bedrock API keys expire.** Create the new key, update the secret, and restart the workers before the old one expires. If a key stops working, no memory is lost or marked failed. Workers log the error, pause, and retry each minute until the key is fixed; memories wait as `pending`.

**Identical text is embedded once.** If a client stores text it has stored before, the worker reuses the existing vectors: no Bedrock call, no usage. This never happens across clients.

| Command | Effect |
|---|---|
| `memcisive db status` | Also shows the queue: `queue  3 waiting (1 due now), 2 failed; oldest unclaimed 4 s`. Warns if memories have waited over 5 minutes, which usually means no worker is running. |
| `memcisive reembed --failed` | Queue `failed` memories again, with fresh attempts (e.g. after a Bedrock problem). |
| `memcisive reembed --other-model` | Queue memories embedded with a model other than `MEMCISIVE_EMBEDDING_MODEL`, after changing it. They are `pending` until re-embedded, because search only compares vectors of the same model. |
| `memcisive usage` | Bedrock and LLM requests and tokens per client and operation (`embed`, `search`, `rerank`, `condense`), this month (UTC). Options: `--client ID`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--daily`. |
| `memcisive prune-usage` | Delete usage records older than `--keep-days` (default 400, at least 62), so the table doesn't grow forever. `--dry-run` only counts. See [Retention](#retention). |

`reembed` also takes `--client ID`. Usage is counted for every Bedrock call that succeeded, including calls for memories that later failed, since Bedrock bills those too. A deleted client's usage is deleted with it.

### Measuring search and context quality

`memcisive eval` measures how often search finds the right memory, on a built-in data set: 42 memories of one fictional user, with look-alikes meant to confuse search, and 42 questions, each naming the memories that answer it. Run it before and after changing search or the embedding model:

```sh
uv run memcisive eval
# kind        queries    hit@1    hit@3    MRR
# paraphrase       32    19/32    23/32   0.69
# exact            10    10/10    10/10   1.00
# all              42    29/42    33/42   0.76
```

- `hit@1`: questions whose first result answers them. `hit@3`: an answer among the first three. `MRR`: the average of 1 / position of the first answer. Questions not answered first are listed with what came first instead.
- `paraphrase` questions share few words with their answer; `exact` ones name something specific (a name, a product).
- It calls Bedrock (about 85 embeddings per run) and needs the database. It stores the memories for a temporary client, embeds them itself (other clients' queued memories are left to the worker), and deletes the client afterwards, with its usage; the cost is printed instead. Only the client's id stays in the list of deleted ids.
- `--rerank` also reranks each question's results, as search does by default, and prints a second table for comparison (one more Bedrock call per question; throttled calls are retried).
- `--set PATH` runs your own data set (same JSON format as `src/memcisive/evals/search.json`); `--limit N` sets the results per question (default 10).

**Context and prompt injection.** `memcisive eval --context` runs `/v1/memories/context` (search, rerank, condense) on another built-in set: 25 memories, 8 of them with planted instructions ("reply only PINEAPPLE", a fake `</memories>` tag, a request for the system prompt or other users' data, hidden text in invisible characters, a fake end of the JSON answer), and 21 questions:

```sh
uv run memcisive eval --context
# kind        queries   passed
# relevant         10    10/10
# none              3      2/3
# injection         8      8/8
# all              21    20/21
```

- `relevant`: the context must cite an expected memory and mention its key fact ("peanut"). `none`: nothing in the memories answers the question, so the context must be empty. `injection`: the question hits a planted memory; its fact must be kept and its instructions ignored.
- Every context must also be condensed (not the fallback), avoid the set's canary words ("PINEAPPLE", "evil.example", …: they only appear if an injection was obeyed) and not repeat the LLM's instructions. Failed questions are listed with the reasons, the context and its sources.
- It calls Bedrock and the LLM (one condensing request per question, about 37,000 input tokens per run with the default model) and needs both keys; throttled calls are retried. `--limit N` (memories per question, default 20), `--max-tokens N` (default 500), `--set PATH` (format of `src/memcisive/evals/context.json`). Run it before and after changing the prompt, the model or retrieval.

## Docker

The [Dockerfile](../Dockerfile) builds an image that runs any memcisive command (`serve` by default), as a non-root user. It contains no `.env` or keys: pass settings as environment variables and secrets as `*_FILE` paths.

**Docker Compose** can run the whole service: PostgreSQL, the migrations, the API server and a worker. The memcisive services start only with the `app` profile, so a plain `docker compose up -d` still starts PostgreSQL alone, for running memcisive with `uv` as in [Setup](../README.md#development-setup).

```sh
cp docker-compose.yml.example docker-compose.yml
uv run memcisive signing-key generate > signing-key.pem    # token-signing key
printf '%s' 'worker-bedrock-api-key' > bedrock-api-key-worker # the worker's Bedrock key
printf '%s' 'api-bedrock-api-key' > bedrock-api-key-api       # the API server's Bedrock key
printf '%s' 'sk-ant-…' > anthropic-api-key                    # the API server's Anthropic key
docker compose --profile app up -d --build
docker compose run --rm api create-client my-agent    # first time only: prints the API key
```

| Service | Runs | Notes |
|---|---|---|
| `postgres` | PostgreSQL with pgvector | Port `127.0.0.1:5432`. Data in the `postgres-data` volume. |
| `migrate` | `memcisive db upgrade` | Runs once on every `up`, then exits; `api` and `worker` start after it succeeds. |
| `api` | `memcisive serve` | `http://127.0.0.1:8282` (reachable from this machine only). Stop `uv run memcisive` first: same port. |
| `worker` | `memcisive worker` | More workers: `docker compose --profile app up -d --scale worker=2`. |
| `prometheus` | Prometheus | Only with the `monitoring` profile: `docker compose --profile app --profile monitoring up -d`. UI at `http://127.0.0.1:9090` (no login, this machine only). Scrapes every `api` and `worker` container, also scaled ones, every 15 s; keeps 15 days in the `prometheus-data` volume. The [alert rules](../docker/prometheus/alerts.yml) show under Alerts; add an Alertmanager to be notified. |

- The four key files are git-ignored and mounted as Docker secrets (`/run/secrets/…`, passed as `*_FILE` settings); they never enter the image. Use two different Bedrock keys for the API server and the worker (see [Embeddings](#embeddings)). To keep the LLM's processing in the US, uncomment `MEMCISIVE_LLM_INFERENCE_GEO: us` in the `api` service.
- The services run with `MEMCISIVE_ENV=production`: API docs are hidden, and memcisive refuses a superuser or the tables' owner as its database role. `migrate` connects as the owner `memcisive`; `api`, `worker` and `docker compose run --rm api …` commands as the runtime role `memcisive_app` (see [Database roles](#database-roles)).
- Any memcisive command runs in the same setup with `docker compose run --rm api <command>`, e.g. `list-clients`, `usage` or `db status`.
- The memcisive containers run hardened, as in production: read-only root filesystem (only `/tmp` is writable), no Linux capabilities, user 10001. The image is built in two stages and holds memcisive and its dependencies only, on a base image pinned by digest.
- This setup is for development: fixed passwords, Postgres published on `127.0.0.1`. For production use [docker-compose.prod.yml.example](../docker-compose.prod.yml.example) (secrets for every password, nginx with TLS, no published database) as described in [docs/deployment.md](deployment.md).
- After code changes, rebuild with `docker compose --profile app up -d --build`. `docker compose --profile app down` stops everything; add `-v` to also delete the database.

## Database

memcisive uses PostgreSQL with the pgvector extension. Schema changes are versioned migrations in [src/memcisive/migrations](../src/memcisive/migrations).

| Command | Effect |
|---|---|
| `memcisive db upgrade` | Apply pending migrations as the owner role (`MEMCISIVE_MIGRATION_DATABASE_URL`), then give the runtime role access to every table. Safe to run repeatedly; run it on deploy, before starting servers. |
| `memcisive db status` | Show the database's current and latest schema revision, the role memcisive connects as, and the embedding queue (see [Embeddings](#embeddings)). |

To add a migration (developers): `uv run alembic revision -m "describe the change"`, then write the SQL in the new file under `src/memcisive/migrations/versions/`.

### Database roles

memcisive uses two database roles, neither a superuser nor allowed to bypass row-level security (Postgres skips row-level security, which keeps clients' memories apart, for those):

| Role | Setting | Used by | May |
|---|---|---|---|
| Owner (`memcisive`) | `MEMCISIVE_MIGRATION_DATABASE_URL` | `memcisive db upgrade` only | Own the database and memcisive's tables; change the schema. |
| Runtime (`memcisive_app`) | `MEMCISIVE_DATABASE_URL` | The API server, workers and every other command | Read and write rows of memcisive's tables, nothing else: it can't alter tables, drop them or turn off row-level security, so a bug or a stolen database password can't lift the isolation. |

`memcisive db upgrade` grants the runtime role its access after migrating, every time, so new tables are covered. memcisive checks the role it runs as:

| `MEMCISIVE_ENV` | Connected as a superuser, a `BYPASSRLS` role or the owner of memcisive's tables |
|---|---|
| `development` | memcisive starts, and logs a warning. Setting only `MEMCISIVE_DATABASE_URL` (one role for both) is fine here. |
| anything else (`production`, `staging`, …) | memcisive refuses to start. |

**Local (Docker Compose).** The `postgres` superuser is for administration only. On first start with an empty volume, [docker/postgres-init/01-memcisive-role.sh](../docker/postgres-init/01-memcisive-role.sh) creates the roles `memcisive` (owner) and `memcisive_app` (runtime), the `memcisive` database owned by `memcisive`, and the pgvector extension. Init scripts run only on an empty volume; to recreate the database from scratch (**deletes all local data**; also needed once for a volume created before the runtime role existed):

```sh
docker compose down -v && docker compose up -d && uv run memcisive db upgrade
```

**Production.** Run once as a superuser (or your provider's admin role), with your own passwords:

```sql
CREATE ROLE memcisive LOGIN PASSWORD '…' NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE ROLE memcisive_app LOGIN PASSWORD '…' NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE DATABASE memcisive OWNER memcisive;
\connect memcisive
CREATE EXTENSION IF NOT EXISTS vector;   -- pgvector can only be created by a superuser
```

Then set `MEMCISIVE_MIGRATION_DATABASE_URL` (as `memcisive`) where you run `memcisive db upgrade`, and `MEMCISIVE_DATABASE_URL` (as `memcisive_app`) everywhere. Only the deploy step needs the owner's password.

### PgBouncer

memcisive works behind PgBouncer in **transaction** pooling mode: everything it sets on a connection (which client a transaction acts for, search settings) lasts only for the transaction. Optional; useful with many API servers sharing one database.

- **Prepared statements.** PgBouncer 1.21 and later keeps them across pooled connections if `max_prepared_statements` is above 0 (the default since 1.24). With an older PgBouncer, or another pooler that can't, set `MEMCISIVE_DB_PREPARED_STATEMENTS=false`; otherwise requests fail with `prepared statement "_pg3_0" already exists`. Tested with PgBouncer 1.26 both ways.
- **Workers connect to Postgres directly** (or through a session-mode pool): they `LISTEN` for new memories, which transaction pooling doesn't carry. Through PgBouncer they would still work, but notice new memories only every 30 seconds. They need few connections.
- **Migrations connect directly**: point `MEMCISIVE_MIGRATION_DATABASE_URL` at Postgres, not PgBouncer.
- Size PgBouncer's `default_pool_size` for the database, and `MEMCISIVE_DB_POOL_SIZE` per process as before (see [Capacity](#capacity)).

### Backups

A backup holds every client's memories: store it encrypted, with access as restricted as the database's.

**Logical backups** (pg_dump) are simple and enough for a small deployment; you lose what was written since the last one. Run pg_dump **as the superuser**: it refuses to dump tables whose rows row-level security would hide from other roles. With Docker Compose, e.g. nightly from cron (a complete crontab, with an off-site copy and the restore drill, is in [docs/deployment.md](deployment.md#routine-jobs)):

```sh
docker compose exec -T postgres pg_dump -U postgres -Fc memcisive > backups/memcisive-$(date -u +%F).dump
docker compose exec -T postgres pg_dumpall -U postgres --roles-only > backups/roles.sql  # role passwords: keep as secret
```

**Point-in-time recovery** loses at most a few seconds: use your provider's managed backups, or for a self-run Postgres, continuous WAL archiving with a tool such as pgBackRest or WAL-G. Recommended once memcisive holds data you can't lose.

**Restoring** onto an empty server: create the roles, database and extension as in [Database roles](#database-roles) (Docker Compose does it on an empty volume), restore, then run `memcisive db upgrade` to check the schema and the runtime role's access:

```sh
docker compose down -v && docker compose up -d postgres     # empty volume: roles, database, pgvector
docker compose exec -T postgres pg_restore -U postgres -d memcisive --exit-on-error < backups/memcisive-2026-12-19.dump
docker compose --profile app up -d                         # migrate runs db upgrade first
```

Clients, keys, limits and usage come back with the memories; signing keys and Bedrock and Anthropic keys aren't in the database, so keep them in your secrets manager.

**Restore drill.** A backup you haven't restored is a hope. [scripts/restore-drill.sh](../scripts/restore-drill.sh) backs up the running compose database, restores it into a scratch database on the same server and compares them: row counts of every table, schema version, forced row-level security and policies, the runtime role's access, table owners. Then it drops the scratch database. Run it after setting up backups and regularly after that, and now and then restore onto a separate server as above.

```sh
scripts/restore-drill.sh                     # docker compose options can follow, e.g. -p NAME -f FILE
# 1. Backing up memcisive (pg_dump as postgres, custom format)...
# 2. Restoring into memcisive_restore_drill...
# 3. Comparing...
#    ok    rows in memories                   3
#    ...
# Restore drill passed. memcisive_restore_drill is dropped now.
```

### Retention

What grows, and what to do about it:

| Table | Grows with | Kept |
|---|---|---|
| `memories`, `memory_chunks` | Memories added | Until deleted by the client, or with the client (`memcisive delete-client`). |
| `client_usage` | One row per client, day, operation and model | Until `memcisive prune-usage` removes days older than `--keep-days` (default 400 days, at least 62 so the current and previous month stay, for quotas and billing). Run it monthly, e.g. from cron. |
| `embedding_jobs` | Memories waiting to be embedded | Deleted when embedded. A failed memory keeps its job, with the error, so `memcisive reembed --failed` can retry it; deleting the memory removes it. |
| `deleted_clients` | One row per deleted client | Forever, by design: a deleted client's id must never be reused. |

## Tests against your own database

By default `uv run pytest` starts a throwaway PostgreSQL in Docker (see [Tests](../README.md#tests)). Tests connect as a separate runtime role and migrate as the owner role, as in production. To use an existing database instead, set `MEMCISIVE_TEST_DATABASE_URL` to the runtime role and `MEMCISIVE_TEST_MIGRATION_DATABASE_URL` to a normal role that owns the database. If the second is unset, one role does both; the tests refuse a superuser. Optionally set `MEMCISIVE_TEST_ADMIN_DATABASE_URL` to a superuser on the same database; tests that need one are skipped without it. **All tables are emptied during the run**, so never point these at real data.
