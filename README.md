# Memory for AI Agents

mem-ai serves as memory for AI agents.

## Setup

```sh
cp .env.example .env
cp docker-compose.yml.example docker-compose.yml      # local copy (git-ignored)
docker compose up -d                                  # PostgreSQL (with pgvector) for local development
uv run memai db upgrade                               # create / update the database tables
uv run memai signing-key generate > signing-key.pem   # token-signing key (git-ignored)
uv run memai create-client my-agent                   # prints the agent's API key once
uv run memai                                          # start the API server
uv run memai worker                                   # in a second terminal: embed new memories
```

The server listens on `http://127.0.0.1:8282`. It refuses to start unless the database is reachable and fully migrated and the signing key is valid. Outside `MEMAI_ENV=development` it also refuses to connect as a database superuser (see [Database roles](#database-roles)) or to start without a Bedrock API key. With no active client yet it starts with a warning; clients created later work without a restart.

To run everything in Docker instead, see [Docker](#docker).

The worker needs a Bedrock API key in `MEMAI_BEDROCK_API_KEY` (see [Running memai](#running-memai)). Check it with `uv run memai bedrock check`.

Several memai servers can run against the same database: clients, keys and revocations are shared immediately.

Each client's memories are private to it. memai limits every query to the calling client, and PostgreSQL row-level security enforces the same rule inside the database, as a second line of defence.

## Running memai

memai runs as two separate, long-running services from the same installation:

| Command | What it does | Needs |
|---|---|---|
| `memai serve` (or `memai`) | The HTTP API: stores memories and queues them for embedding. | database, signing key, Bedrock API key (to embed search queries) |
| `memai worker` | Embeds queued memories with Amazon Bedrock, then marks them `ready`. Stops cleanly on Ctrl+C / `SIGTERM`, finishing the memories in hand. | database, Bedrock API key |
| `memai bedrock check` | Embeds one test sentence to check the Bedrock key, region and model access. | Bedrock API key |
| `memai eval` | Measures search quality on a built-in data set (see [Measuring search quality](#measuring-search-quality)). Run by hand; calls Bedrock. | database, Bedrock API key |

Docker Compose can run both, plus PostgreSQL and the migrations, with one command: see [Docker](#docker). Setting up the Bedrock key, the embedding queue and usage reports are in [Embeddings](#embeddings).

Run both, as separate systemd services or containers. **The worker is never started by the API server**, so:

- Without a running worker, new memories stay `"status": "pending"`: they are stored and can be listed, but they aren't embedded.
- API servers and workers both call Bedrock: API servers to embed search queries, workers to embed memories. **Give each its own Bedrock API key**, so either can be rotated or revoked alone. Outside `MEMAI_ENV=development`, `memai serve` refuses to start without one; in development it starts, and search uses keyword matching only. If Bedrock fails during a search, results come from keyword matching instead of an error.
- Each scales on its own. Any number of workers can run, on any machines; each memory is embedded by exactly one. `MEMAI_WORKER_CONCURRENCY` (default `4`) sets how many memories one worker embeds at the same time.

The worker retries temporary Bedrock problems (throttling, outages) for about 40 minutes before marking a memory `failed`, and marks it `failed` at once if Bedrock rejects the text. If Bedrock refuses the API key or model access, no memory is marked failed: the worker logs the error and pauses for a minute, then tries again.

## Configuration (`.env`)

| Variable | Description |
|---|---|
| `MEMAI_DATABASE_URL` / `MEMAI_DATABASE_URL_FILE` | **Required.** PostgreSQL URL, e.g. `postgresql://memai:memai@127.0.0.1:5432/memai`, or a path to a file containing it. |
| `MEMAI_DB_POOL_SIZE` | Maximum database connections per memai process, 1–100. Default `10`. |
| `MEMAI_ENV` | `development` (default) or `production`. API docs (`/docs`, `/redoc`, `/openapi.json`) are served only in `development`; set `production` on deployed servers to hide them. |
| `MEMAI_SIGNING_KEY` / `MEMAI_SIGNING_KEY_FILE` | **Required.** RSA private key (PEM) that signs access tokens: the PEM itself, or a path to it. Set one, not both. |
| `MEMAI_PREVIOUS_SIGNING_KEYS` / `..._FILE` | Older key(s), private or public PEM, still accepted during a key rotation. |
| `MEMAI_TOKEN_TTL` | Access token lifetime in seconds, 60–86400. Default `900` (15 minutes). |
| `MEMAI_TOKEN_STRICT` | `true` to reject tokens of disabled clients or revoked keys immediately. Default `false`. |
| `MEMAI_TOKEN_ISSUER` / `MEMAI_TOKEN_AUDIENCE` | Token `iss` / `aud` claims. Default `memai` / `memai-api`. Must match on every server. |
| `MEMAI_BEDROCK_API_KEY` / `MEMAI_BEDROCK_API_KEY_FILE` | **Required by `memai worker`, and by `memai serve` outside development.** Use a different key for API servers and workers. Amazon Bedrock API key (AWS console: Amazon Bedrock > API keys), or a path to a file containing it. Keys expire: rotate them before they do. |
| `MEMAI_BEDROCK_REGION` | AWS region whose Bedrock memai calls; memory text is processed there. Default `us-east-1` (N. Virginia). |
| `MEMAI_EMBEDDING_MODEL` | Embedding model. Default `amazon.titan-embed-text-v2:0` (Amazon Titan Text Embeddings V2, the only supported family). |
| `MEMAI_WORKER_CONCURRENCY` | Memories one worker embeds at the same time, 1–32. Default `4`. |

Real environment variables take precedence over `.env`.

## Authentication

Clients authenticate in two steps:

1. **Exchange the API key for an access token** at `POST /v1/auth/token`. This is the only endpoint that accepts an API key.
2. **Call the API with the access token** until it expires (15 minutes by default), then get a new one.

```sh
# 1. API key → access token
curl -X POST localhost:8282/v1/auth/token -H "Authorization: Bearer $MEMAI_API_KEY"
# → {"access_token":"eyJ…","token_type":"Bearer","expires_in":900,"scope":"memory:read memory:write"}

# Optionally ask for fewer scopes than the key has:
curl -X POST localhost:8282/v1/auth/token -H "Authorization: Bearer $MEMAI_API_KEY" \
  -H 'Content-Type: application/json' -d '{"scope":"memory:read"}'

# 2. Access token → API
curl -X POST localhost:8282/v1/memories \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"content":"The user prefers concise answers.","metadata":{"source":"chat"}}'
# → 201 {"id":"…","client_id":"my-agent","content":"…","metadata":{"source":"chat"},"status":"pending","created_at":"…"}
```

Clients should cache the token and request a new one shortly before `expires_in` runs out, not once per call.

Access tokens are JWTs signed by memai (RS256). Any memai server with the same signing keys can verify them without a database lookup.

### Revoking access

Disabling a client or revoking a key stops it from getting **new** tokens immediately. Tokens it already holds:

- **Default (stateless):** stay valid until they expire, at most `MEMAI_TOKEN_TTL`. No database lookup on API requests.
- **Strict (`MEMAI_TOKEN_STRICT=true`):** are rejected on the next request. Costs one database lookup per request.

## Clients and API keys

Each client (agent, script, service) gets its own key. The database stores only SHA-256 hashes of keys, so a key is shown once at creation and can't be recovered later. Changes made with these commands apply on the running server's next request; no restart needed.

| Command | Effect |
|---|---|
| `memai create-client ID [--scopes a,b]` | Add a client and print its key. Default scopes: `memory:read,memory:write`. |
| `memai list-clients` | Show clients, status, scopes, number of valid keys and when a key was last used. |
| `memai rotate-key ID` | Add a new key; the old one keeps working so the client can switch over. |
| `memai revoke-old-keys ID` | Revoke all but the newest key. Revoked keys stay in the database as an audit trail. |
| `memai disable-client ID` / `enable-client ID` | Revoke or restore a client without affecting others. |
| `memai delete-client ID --yes` | **Permanently** delete a client, its keys and all its memories (e.g. for a data-removal request). Its unexpired tokens find no memories and can't add any; in strict mode they're rejected outright. The id **can never be reused**: in stateless mode, the old tokens would otherwise work for a new client with that id. |

## Signing keys

The signing key is a secret: keep it in your secrets manager or a protected file, never in git or the database.

| Command | Effect |
|---|---|
| `memai signing-key generate` | Print a new 3072-bit RSA private key (PEM) to stdout. |
| `memai signing-key info` | Show the key ids (`kid`) of the active and previous keys. |

**Rotating the signing key** without breaking clients:

1. `memai signing-key generate > new-key.pem`
2. Move the current key to `MEMAI_PREVIOUS_SIGNING_KEYS(_FILE)` and set the new one as `MEMAI_SIGNING_KEY(_FILE)`, on every server. Restart.
3. New tokens are signed with the new key; old tokens keep working.
4. After `MEMAI_TOKEN_TTL` has passed, remove the previous key and restart.

Other services can verify memai tokens themselves using the public keys at `GET /.well-known/jwks.json`.

## Endpoints

API endpoints are versioned under `/v1`. `/health`, `/ready` and `/.well-known/jwks.json` stay at fixed paths.

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | none | Liveness: the process is up (doesn't check the database) |
| GET | `/ready` | none | Readiness: the database is reachable. `503` otherwise. Point load balancers here. |
| GET | `/.well-known/jwks.json` | none | memai's public signing keys |
| POST | `/v1/auth/token` | API key | Exchange an API key for an access token. Body (optional): `{"scope": "…"}` |
| POST | `/v1/memories` | access token, `memory:write` | Add a memory. Body: `{"content": "…", "metadata": {…}}`. Returns `201`, the memory and a `Location` header. Optional `Idempotency-Key` header for safe retries. |
| GET | `/v1/memories` | access token, `memory:read` | List the client's memories, newest first: `{"data": […], "next_cursor": "…"}`. Query: `limit` (1–100, default 20), `cursor`, `metadata`. |
| GET | `/v1/memories/{id}` | access token, `memory:read` | Get one memory. |
| DELETE | `/v1/memories/{id}` | access token, `memory:write` | Delete a memory **permanently**. Returns `204`. |
| POST | `/v1/memories/search` | access token, `memory:read` | Search the client's memories by meaning. Body: `{"query": "…", "limit": 10, "metadata": {…}}`. |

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
# → 200 {"data": [{"memory": {…}, "score": 0.0164, "match": "The user is allergic to peanuts."}], "mode": "semantic"}
```

- Ranks **by meaning** (semantic search), so a question finds the memory that answers it without sharing its words: "Does the user have any food allergies?" finds "The user is allergic to peanuts.".
- `query`: 1–1,000 characters of English. `limit`: 1–50, default 10. `metadata`: only memories whose metadata contains this object, as in listing.
- `match` is the part of the memory that matched best (long memories are searched in parts); `score` orders this response's results and isn't comparable across searches.
- New memories are found by keywords (any of the query's words, in any form: "allergy" matches "allergic") until they are embedded (`status: ready`), usually within seconds, and by meaning after that.
- `mode` is `semantic` normally. It is `keyword` when semantic search was unavailable for that request (Bedrock slow or failing, or no Bedrock key in development): results then come from keyword matching only, which is less precise, rather than an error.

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
| 500 | `server_error` | Unexpected server error (details are logged, not returned) |
| 503 | `service_unavailable` | Database unreachable. Includes `Retry-After`. |

Authentication is checked before the request body, so unauthenticated callers get `401`, never `422`.

## Embeddings

`memai worker` turns each memory's text into vectors with **Amazon Titan Text Embeddings V2** on Amazon Bedrock (1024 dimensions), for search. Requests go to the region in `MEMAI_BEDROCK_REGION`, default `us-east-1` (N. Virginia), and memory text is processed only there.

**Bedrock API key.**

1. In the AWS console, open Amazon Bedrock in your region, make sure the account can use Titan Text Embeddings V2, and create an API key (Amazon Bedrock > API keys).
2. Give it to workers as `MEMAI_BEDROCK_API_KEY`, or better, as a file via `MEMAI_BEDROCK_API_KEY_FILE`. Create a second key the same way for API servers, which embed search queries.
3. Check it: `uv run memai bedrock check` embeds one test sentence and shows the region, model and response time.

**Bedrock API keys expire.** Create the new key, update the secret, and restart the workers before the old one expires. If a key stops working, no memory is lost or marked failed. Workers log the error, pause, and retry each minute until the key is fixed; memories wait as `pending`.

**Identical text is embedded once.** If a client stores text it has stored before, the worker reuses the existing vectors: no Bedrock call, no usage. This never happens across clients.

| Command | Effect |
|---|---|
| `memai db status` | Also shows the queue: `queue  3 waiting (1 due now), 2 failed; oldest unclaimed 4 s`. Warns if memories have waited over 5 minutes, which usually means no worker is running. |
| `memai reembed --failed` | Queue `failed` memories again, with fresh attempts (e.g. after a Bedrock problem). |
| `memai reembed --other-model` | Queue memories embedded with a model other than `MEMAI_EMBEDDING_MODEL`, after changing it. They are `pending` until re-embedded, because search only compares vectors of the same model. |
| `memai usage` | Bedrock requests and tokens per client, this month (UTC). Options: `--client ID`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--daily`. |

`reembed` also takes `--client ID`. Usage is counted for every Bedrock call that succeeded, including calls for memories that later failed, since Bedrock bills those too. A deleted client's usage is deleted with it.

### Measuring search quality

`memai eval` measures how often search finds the right memory, on a built-in data set: 42 memories of one fictional user, with look-alikes meant to confuse search, and 42 questions, each naming the memories that answer it. Run it before and after changing search or the embedding model:

```sh
uv run memai eval
# kind        queries    hit@1    hit@3    MRR
# paraphrase       32    …/32     …/32    0.…
# exact            10    …/10     …/10    0.…
```

- `hit@1`: questions whose first result answers them. `hit@3`: an answer among the first three. `MRR`: the average of 1 / position of the first answer. Questions not answered first are listed with what came first instead.
- `paraphrase` questions share few words with their answer; `exact` ones name something specific (a name, a product).
- It calls Bedrock (about 85 embeddings per run) and needs the database. It stores the memories for a temporary client, embeds them itself (other clients' queued memories are left to the worker), and deletes the client afterwards, with its usage; the cost is printed instead. Only the client's id stays in the list of deleted ids.
- `--set PATH` runs your own data set (same JSON format as `src/mem_ai/evals/search.json`); `--limit N` sets the results per question (default 10).

## Docker

The [Dockerfile](Dockerfile) builds an image that runs any memai command (`serve` by default), as a non-root user. It contains no `.env` or keys: pass settings as environment variables and secrets as `*_FILE` paths.

**Docker Compose** can run the whole service: PostgreSQL, the migrations, the API server and a worker. The memai services start only with the `app` profile, so a plain `docker compose up -d` still starts PostgreSQL alone, for running memai with `uv` as in [Setup](#setup).

```sh
cp docker-compose.yml.example docker-compose.yml
uv run memai signing-key generate > signing-key.pem    # token-signing key
printf '%s' 'worker-bedrock-api-key' > bedrock-api-key-worker # the worker's Bedrock key
printf '%s' 'api-bedrock-api-key' > bedrock-api-key-api       # the API server's Bedrock key
docker compose --profile app up -d --build
docker compose run --rm api create-client my-agent    # first time only: prints the API key
```

| Service | Runs | Notes |
|---|---|---|
| `postgres` | PostgreSQL with pgvector | Port `127.0.0.1:5432`. Data in the `postgres-data` volume. |
| `migrate` | `memai db upgrade` | Runs once on every `up`, then exits; `api` and `worker` start after it succeeds. |
| `api` | `memai serve` | `http://127.0.0.1:8282` (reachable from this machine only). Stop `uv run memai` first: same port. |
| `worker` | `memai worker` | More workers: `docker compose --profile app up -d --scale worker=2`. |

- The three key files are git-ignored and mounted as Docker secrets (`/run/secrets/…`, passed as `*_FILE` settings); they never enter the image. Use two different Bedrock keys for the API server and the worker (see [Embeddings](#embeddings)).
- The services run with `MEMAI_ENV=production`: API docs are hidden, and memai refuses a superuser database role.
- Any memai command runs in the same setup with `docker compose run --rm api <command>`, e.g. `list-clients`, `usage` or `db status`.
- After code changes, rebuild with `docker compose --profile app up -d --build`. `docker compose --profile app down` stops everything; add `-v` to also delete the database.

## Database

memai uses PostgreSQL with the pgvector extension. Schema changes are versioned migrations in [src/mem_ai/migrations](src/mem_ai/migrations).

| Command | Effect |
|---|---|
| `memai db upgrade` | Apply pending migrations. Safe to run repeatedly; run it on deploy, before starting servers. |
| `memai db status` | Show the database's current and latest schema revision, the role memai connects as, and the embedding queue (see [Embeddings](#embeddings)). |

To add a migration (developers): `uv run alembic revision -m "describe the change"`, then write the SQL in the new file under `src/mem_ai/migrations/versions/`.

### Database roles

memai must connect as a **normal role**: not a superuser, and without `BYPASSRLS`. The database itself keeps clients' memories apart with row-level security, and Postgres skips row-level security for those roles.

| `MEMAI_ENV` | Connected as a superuser or `BYPASSRLS` role |
|---|---|
| `development` | memai starts, and logs a warning. |
| anything else (`production`, `staging`, …) | memai refuses to start. |

**Local (Docker Compose).** The `postgres` superuser is for administration only. On first start with an empty volume, [docker/postgres-init/01-memai-role.sh](docker/postgres-init/01-memai-role.sh) creates the normal role `memai`, the `memai` database owned by it, and the pgvector extension. Init scripts run only on an empty volume; to recreate the database from scratch (**deletes all local data**):

```sh
docker compose down -v && docker compose up -d && uv run memai db upgrade
```

**Production.** Run once as a superuser (or your provider's admin role), with your own password:

```sql
CREATE ROLE memai LOGIN PASSWORD '…' NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE DATABASE memai OWNER memai;
\connect memai
CREATE EXTENSION IF NOT EXISTS vector;   -- pgvector can only be created by a superuser
```

memai and `memai db upgrade` then connect as `memai`. Owning the database is all migrations need.

## Tests

```sh
uv run pytest
```

Tests run against a real PostgreSQL started automatically in Docker (via testcontainers), so Docker must be running. As in production, tests connect as a normal role. Tests never call Bedrock: they use a mock HTTP transport and a fake embedder, so no AWS account is needed.

To use an existing database instead, set `MEMAI_TEST_DATABASE_URL` to a normal role that owns the database (the tests refuse a superuser). Optionally set `MEMAI_TEST_ADMIN_DATABASE_URL` to a superuser on the same database; tests that need one are skipped without it. **All tables are emptied during the run**, so never point these at real data.
