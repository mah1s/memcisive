# Memory for AI Agents

mem-ai serves as memory for AI agents.

## Setup

```sh
cp .env.example .env
uv run memai signing-key generate > signing-key.pem   # token-signing key (git-ignored)
uv run memai create-client my-agent                   # prints the agent's API key once
uv run memai                                          # start the server
```

The server listens on `http://127.0.0.1:8282`. It refuses to start without a valid signing key or at least one active client.

## Configuration (`.env`)

| Variable | Description |
|---|---|
| `MEMAI_AUTH_DB` | Path of the SQLite database holding clients and key hashes (default `auth.db`). Created automatically. |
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
curl -X POST localhost:8282/v1/addmemory \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"content":"The user prefers concise answers.","metadata":{"source":"chat"}}'
# → 201 {"id":"…","client_id":"my-agent","content":"…","metadata":{"source":"chat"},"created_at":"…"}
```

Clients should cache the token and request a new one shortly before `expires_in` runs out, not once per call.

Access tokens are JWTs signed by memai (RS256). Any memai server with the same signing keys can verify them without a database lookup.

### Revoking access

Disabling a client or revoking a key stops it from getting **new** tokens immediately. Tokens it already holds:

- **Default (stateless):** stay valid until they expire, at most `MEMAI_TOKEN_TTL`. No database lookup on API requests.
- **Strict (`MEMAI_TOKEN_STRICT=true`):** are rejected on the next request. Costs one database lookup per request.

## Clients and API keys

Each client (agent, script, service) gets its own key. The SQLite database stores only SHA-256 hashes of keys, so a key is shown once at creation and can't be recovered later. Changes made with these commands apply on the running server's next request; no restart needed.

| Command | Effect |
|---|---|
| `memai create-client ID [--scopes a,b]` | Add a client and print its key. Default scopes: `memory:read,memory:write`. |
| `memai list-clients` | Show clients, status, scopes, number of valid keys and when a key was last used. |
| `memai rotate-key ID` | Add a new key; the old one keeps working so the client can switch over. |
| `memai revoke-old-keys ID` | Revoke all but the newest key. Revoked keys stay in the database as an audit trail. |
| `memai disable-client ID` / `enable-client ID` | Revoke or restore a client without affecting others. |

**Backups:** the database runs in WAL mode, so copy it with `sqlite3 auth.db ".backup auth-backup.db"` rather than copying the file alone.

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

API endpoints are versioned under `/v1`. `/health` and `/.well-known/jwks.json` stay at fixed paths.

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | none | Liveness check |
| GET | `/.well-known/jwks.json` | none | memai's public signing keys |
| POST | `/v1/auth/token` | API key | Exchange an API key for an access token. Body (optional): `{"scope": "…"}` |
| POST | `/v1/addmemory` | access token, `memory:write` | Add a memory. Body: `{"content": "…", "metadata": {…}}`. Returns `201` with the memory. Not stored yet: printed to stdout. |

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

Authentication is checked before the request body, so unauthenticated callers get `401`, never `422`.

## Tests

```sh
uv run pytest
```
