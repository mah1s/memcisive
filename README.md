# memcisive: memory for AI agents

[![CI](https://github.com/mah1s/memcisive/actions/workflows/ci.yml/badge.svg)](https://github.com/mah1s/memcisive/actions/workflows/ci.yml)
[![Server release](https://img.shields.io/github/v/release/mah1s/memcisive?filter=v*&sort=semver&label=server)](https://github.com/mah1s/memcisive/releases/latest)
[![Python client on PyPI](https://img.shields.io/pypi/v/memcisive-client?label=memcisive-client)](https://pypi.org/project/memcisive-client/)

memcisive serves as memory for AI agents. An agent stores what it learns as short texts ("memories"), then finds them again by meaning or asks for a condensed summary of the ones relevant to a question, ready to put in its prompt.

- **Private per client.** Each agent (client) has its own API key and sees only its own memories. memcisive filters every query by client, and PostgreSQL row-level security enforces the same rule inside the database.
- **Semantic search.** Memories are embedded with Amazon Titan Text Embeddings V2 and reranked with Cohere Rerank 3.5, both on Amazon Bedrock. Until a memory is embedded, it is found by keywords.
- **Context for prompts.** `/v1/memories/context` has an LLM (Anthropic API) condense the relevant memories into a short text, and treats memory text as data, not instructions.
- **Built for failure.** If Bedrock or the LLM fails, requests still get an answer (keyword search, unreranked results or the memories themselves), and circuit breakers stop memcisive from waiting on a failing service.
- **Ready to operate.** It has short-lived access tokens, per-client rate limits and quotas, usage reports, JSON logs, Prometheus metrics and alerts, and backups with a restore drill.

## How it works

| Part | What it does |
|---|---|
| `memcisive serve` | The HTTP API (FastAPI). It stores memories, searches them and builds contexts. |
| `memcisive worker` | Embeds new memories with Bedrock in the background. Run one or more; the API server never starts them. |
| PostgreSQL 17 + pgvector | Stores memories, vectors, clients, keys and usage, and holds the queue of memories waiting for embedding. |
| Amazon Bedrock | Embeds memories and search queries, and reranks search results. |
| Anthropic API | The LLM that condenses memories for `/v1/memories/context`. |

## Development setup

Requirements: Python 3.15, [uv](https://docs.astral.sh/uv/) and Docker (for PostgreSQL and the tests). To use search and context for real, you also need two Amazon Bedrock API keys (one for the API server, one for the worker) and an Anthropic API key. In development memcisive also runs without them: search falls back to keyword matching and contexts aren't condensed.

```sh
cp .env.example .env                                     # then fill in the keys you have
cp docker-compose.yml.example docker-compose.yml         # local copy (git-ignored)
docker compose up -d                                     # PostgreSQL (with pgvector) for local development
uv run memcisive db upgrade                              # create / update the tables (as the owner role)
uv run memcisive signing-key generate > signing-key.pem  # token-signing key (git-ignored)
uv run memcisive create-client my-agent                  # prints the agent's API key once
uv run memcisive                                         # start the API server
uv run memcisive worker                                  # in a second terminal: embed new memories
```

The server listens on `http://127.0.0.1:8282`, and its API docs are at `http://127.0.0.1:8282/docs`. It refuses to start unless the database is reachable and fully migrated and the signing key is valid.

memcisive connects as two database roles: `memcisive_app` for running and `memcisive` for migrations. In `.env` they are `MEMCISIVE_DATABASE_URL` and `MEMCISIVE_MIGRATION_DATABASE_URL`, and `.env.example` already has the right values for the local database. If your local database volume was created before the two roles existed, recreate it once (**this deletes local data**):

```sh
docker compose down -v && docker compose up -d && uv run memcisive db upgrade
```

Check your keys:

```sh
uv run memcisive bedrock check --all  # Bedrock key, region, embedding and rerank model access
uv run memcisive llm check            # Anthropic key and model
```

All settings are listed in [Configuration](docs/guide.md#configuration-env).

## Try it

```sh
# 1. Exchange the API key for a short-lived access token (15 minutes by default)
curl -X POST localhost:8282/v1/auth/token -H "Authorization: Bearer $MEMCISIVE_API_KEY"
# → {"access_token":"eyJ…","token_type":"Bearer","expires_in":900,"scope":"memory:read memory:write"}

# 2. Add a memory
curl -X POST localhost:8282/v1/memories -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -d '{"content":"The user is allergic to peanuts."}'

# 3. Search by meaning, or get a condensed context for a prompt
curl -X POST localhost:8282/v1/memories/search -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -d '{"query": "Does the user have any food allergies?"}'
curl -X POST localhost:8282/v1/memories/context -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -d '{"query": "What should I know before booking dinner?"}'
```

The full API, including listing, deleting, idempotent retries and errors, is described in [Endpoints](docs/guide.md#endpoints).

### From Python

The [Python client](sdk/python/README.md) (`pip install memcisive-client`, Python 3.11+; already installed in this project's environment) exchanges the API key for tokens and renews them, retries safely, and comes in sync and async versions:

```python
from memcisive_client import Memcisive

with Memcisive() as mc:  # reads MEMCISIVE_API_KEY and MEMCISIVE_BASE_URL (here http://127.0.0.1:8282)
    mc.memories.add("The user is allergic to peanuts.")
    print(mc.memories.context("What should I know before booking dinner?").context)
```

[examples/agent_loop.py](examples/agent_loop.py) shows an agent that fetches context before each reply and stores what it learns afterwards.

## Running in Docker

Docker Compose can also run the whole service: PostgreSQL, the migrations, the API server, a worker and, optionally, Prometheus. The memcisive services start only with the `app` profile, so a plain `docker compose up -d` still starts PostgreSQL alone.

```sh
uv run memcisive signing-key generate > signing-key.pem
printf '%s' 'worker-bedrock-api-key' > bedrock-api-key-worker  # key files are git-ignored
printf '%s' 'api-bedrock-api-key' > bedrock-api-key-api
printf '%s' 'sk-ant-…' > anthropic-api-key
docker compose --profile app up -d --build                     # add --profile monitoring for Prometheus
docker compose run --rm api create-client my-agent             # first time only: prints the API key
```

Stop `uv run memcisive` first, because the containerized API server uses the same port. For the services and their options, see [Docker](docs/guide.md#docker).

## Tests

```sh
uv run pytest
```

Tests run against a real PostgreSQL started automatically in Docker (via testcontainers), so Docker must be running. They never call Bedrock or the LLM, so no keys are needed. The same run covers the Python client: its unit tests (`sdk/python/tests`, no Docker needed) and its contract tests against the real server (`tests/test_sdk_contract.py`), which also check that the client's models and parameters match the API's OpenAPI schema. To run them against an existing database instead, see [Tests against your own database](docs/guide.md#tests-against-your-own-database).

GitHub Actions runs the same tests on every push and pull request, plus the client's unit tests against its built wheel on Python 3.11 to 3.15 and the Docker image build.

## Documentation

- **[Guide](docs/guide.md)**, the detailed reference:
  - Setup: [running memcisive](docs/guide.md#running-memcisive) and [configuration](docs/guide.md#configuration-env).
  - Access: [authentication](docs/guide.md#authentication), [clients and API keys](docs/guide.md#clients-and-api-keys), [signing keys](docs/guide.md#signing-keys) and [limits and quotas](docs/guide.md#limits).
  - The API: [endpoints and errors](docs/guide.md#endpoints), [embeddings and quality evaluation](docs/guide.md#embeddings) and [failures and fallbacks](docs/guide.md#when-bedrock-or-the-llm-fails).
  - Operations: [logs](docs/guide.md#logs), [metrics and alerts](docs/guide.md#metrics), [capacity and load testing](docs/guide.md#capacity), [Docker](docs/guide.md#docker), [database roles](docs/guide.md#database-roles), [PgBouncer](docs/guide.md#pgbouncer), [backups](docs/guide.md#backups) and [retention](docs/guide.md#retention).
- **[Python client](sdk/python/README.md)**: `memcisive-client`, its calls, errors and retries.
- **[Deployment guide](docs/deployment.md)**: running memcisive in production on one VM with Docker Compose and nginx with TLS, from secrets and certificates to routine jobs, upgrades, scaling, secret rotation and a production checklist.
