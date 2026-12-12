# Memory for AI Agents

mem-ai serves as memory for AI agents.

## Setup

```sh
cp .env.example .env
uv run memai create-client my-agent   # prints the agent's API key once
uv run memai                          # start the server
```

The server listens on `http://127.0.0.1:8282` and refuses to start unless at least one active client exists.

## Configuration (`.env`)

| Variable | Description |
|---|---|
| `MEMAI_AUTH_DB` | Path of the SQLite database holding clients and key hashes (default `auth.db`). Created automatically. |
| `MEMAI_ENV` | `development` (default) or `production`. API docs (`/docs`, `/redoc`, `/openapi.json`) are served only in `development`; set `production` on deployed servers to hide them. |

## Clients and API keys

Each client (agent, script, service) gets its own key. The SQLite database stores only SHA-256 hashes of keys, so a key is shown once at creation and can't be recovered later. Changes made with these commands apply to the running server on its next request; no restart needed.

| Command | Effect |
|---|---|
| `memai create-client ID [--scopes a,b]` | Add a client and print its key. Default scopes: `memory:read,memory:write`. |
| `memai list-clients` | Show clients, status, scopes, number of valid keys and when a key was last used. |
| `memai rotate-key ID` | Add a new key; the old one keeps working so the client can switch over. |
| `memai revoke-old-keys ID` | Revoke all but the newest key. Revoked keys stay in the database as an audit trail. |
| `memai disable-client ID` / `enable-client ID` | Revoke or restore a client without affecting others. |

**Backups:** the database runs in WAL mode, so copy it with `sqlite3 auth.db ".backup auth-backup.db"` rather than copying the file alone.

A wrong or missing key returns `401`; a valid key without the needed scope returns `403`.

Real environment variables take precedence over `.env`.

## Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | none | Liveness check |
| POST | `/addmemory` | bearer, `memory:write` | Accepts any JSON and prints it to stdout with the client's id |

```sh
curl -X POST localhost:8282/addmemory \
  -H "Authorization: Bearer $MEMAI_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"message":"hello"}'
```

## Tests

```sh
uv run pytest
```
