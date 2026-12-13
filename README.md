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
uv run memai                                          # start the server
```

The server listens on `http://127.0.0.1:8282`. It refuses to start unless the database is reachable and fully migrated, the signing key is valid, and at least one client is active. Outside `MEMAI_ENV=development` it also refuses to connect as a database superuser (see [Database roles](#database-roles)).

Several memai servers can run against the same database: clients, keys and revocations are shared immediately.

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
| POST | `/v1/memories` | access token, `memory:write` | Add a memory. Body: `{"content": "…", "metadata": {…}}`. Returns `201` with the stored memory. Content is English, 1–100,000 characters, and cannot be edited later; metadata is a JSON object of at most 16 KB and 8 levels. |

Request bodies reject unknown fields. `content` is required (1–100,000 characters); `metadata` is an optional JSON object. The full schema is at `/docs` in development.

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
| 401 | `invalid_token` | Missing, invalid, expired or revoked access token, or an API key sent to an API endpoint |
| 403 | `insufficient_scope` | Valid token without the needed scope. `details.required_scope` names it. |
| 404 | `not_found` | Unknown path |
| 405 | `method_not_allowed` | Wrong HTTP method |
| 422 | `invalid_request` | Malformed JSON or invalid body. `details` lists each problem's location and message. |
| 500 | `server_error` | Unexpected server error (details are logged, not returned) |
| 503 | `service_unavailable` | Database unreachable. Includes `Retry-After`. |

Authentication is checked before the request body, so unauthenticated callers get `401`, never `422`.

## Database

memai uses PostgreSQL with the pgvector extension. Schema changes are versioned migrations in [src/mem_ai/migrations](src/mem_ai/migrations).

| Command | Effect |
|---|---|
| `memai db upgrade` | Apply pending migrations. Safe to run repeatedly; run it on deploy, before starting servers. |
| `memai db status` | Show the database's current and latest schema revision, and the role memai connects as. |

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

Tests run against a real PostgreSQL started automatically in Docker (via testcontainers), so Docker must be running. As in production, tests connect as a normal role.

To use an existing database instead, set `MEMAI_TEST_DATABASE_URL` to a normal role that owns the database (the tests refuse a superuser). Optionally set `MEMAI_TEST_ADMIN_DATABASE_URL` to a superuser on the same database; tests that need one are skipped without it. **All tables are emptied during the run**, so never point these at real data.
