# Deploying memcisive

This guide runs memcisive in production on **one Linux VM with Docker Compose, behind nginx**: PostgreSQL, migrations, the API server, a worker, nginx with TLS, and Prometheus, all from [docker-compose.prod.yml.example](../docker-compose.prod.yml.example). Settings and features are described in the [guide](guide.md); this one is about running them in production.

```
             internet
                │  443 (80: redirect + certificate renewals)
          ┌─────▼─────┐
          │   nginx   │  TLS, 2 MiB body limit, token-request limit per address
          └─────┬─────┘
                │  memcisive network (172.30.10.0/24), nothing else published
     ┌──────────▼──┐   ┌──────────┐   ┌────────────┐
     │  api (8282) │   │  worker  │   │ prometheus │ ◄── 127.0.0.1:9090 (SSH tunnel)
     └──────┬──────┘   └────┬─────┘   └────────────┘
            │  memcisive_app    │  memcisive_app            (migrate: as memcisive, on every start)
          ┌─▼───────────────▼─┐
          │ postgres+pgvector │  volume postgres-data
          └───────────────────┘
   Bedrock (us-east-1): api + worker, separate keys    Anthropic API: api only
```

Contents: [Requirements](#requirements) · [Install](#install) · [Secrets](#secrets) · [TLS certificate](#tls-certificate) · [First start](#first-start) · [Routine jobs](#routine-jobs) · [Monitoring](#monitoring) · [Upgrading memcisive](#upgrading-memcisive) · [Scaling](#scaling) · [Rotating secrets](#rotating-secrets) · [Updating base images](#updating-base-images) · [Production checklist](#production-checklist)

## Requirements

- **A VM** with Linux, 2 vCPUs and 4 GB of memory to start; the database grows with memories (a few KB per chunk of about 2,000 characters: text, vector and indexes). See [Scaling](#scaling) for when to grow.
- **Docker Engine** with the Compose plugin (`docker compose version`: v2.20 or later).
- **A DNS name** for the API (here `memcisive.example.com`) pointing at the VM.
- **Firewall:** inbound 443 and 80 (redirects and certificate renewals) from anywhere, 22 (SSH) from your addresses only. Nothing else: PostgreSQL, the API and the metrics are not published.
- **certbot** on the VM (`apt install certbot`, 2.3 or later).
- **Accounts:** AWS with Amazon Bedrock access in us-east-1 to Titan Text Embeddings V2 and Cohere Rerank 3.5, and two Bedrock API keys; an Anthropic API key. Ask AWS for a higher Cohere Rerank quota before real traffic: the default throttles reranking under load.

## Install

Deploy a **release**, not the latest commit: releases are the repository's `v…` tags, listed on the [releases page](https://github.com/mah1s/memcisive/releases) with their notes. (Tags starting `sdk-v` are releases of the Python client, not of the server.) Here the release is `v0.1.0`; use the newest one.

```sh
sudo mkdir -p /srv/memcisive && sudo chown "$USER" /srv/memcisive
git clone --branch v0.1.0 https://github.com/mah1s/memcisive.git /srv/memcisive
cd /srv/memcisive
cp docker-compose.prod.yml.example docker-compose.prod.yml   # git-ignored: your changes stay yours
cat > .env <<'EOF'                                            # read by docker compose itself
MEMCISIVE_DOMAIN=memcisive.example.com
MEMCISIVE_VERSION=0.1.0
EOF
docker compose -f docker-compose.prod.yml build              # builds the image memcisive:0.1.0
```

The clone is the release's files, not just a download: [upgrades](#upgrading-memcisive) and rollbacks switch to another tag, and git shows what changed between releases. Everything you add in this directory (`.env`, `docker-compose.prod.yml`, `secrets/`, `acme/`, `backups/`) is ignored by git, so switching releases never touches it; `git status` stays clean.

`.env` here only fills in `${MEMCISIVE_DOMAIN}` and `${MEMCISIVE_VERSION}` in the compose file. Set `MEMCISIVE_VERSION` to the release you checked out: the image is tagged with it, so after an upgrade the previous release's image is still there for a rollback. memcisive's settings are in the compose file's `environment:` blocks. Review them, e.g. `MEMCISIVE_BEDROCK_REGION`, `MEMCISIVE_WORKER_CONCURRENCY`, `MEMCISIVE_LLM_INFERENCE_GEO`, and add any from the guide's [configuration table](guide.md#configuration-env).

## Secrets

Every secret is a file in `/srv/memcisive/secrets/`, mounted into the containers that need it as a Docker secret (`/run/secrets/…`, passed as `*_FILE` settings). None is in the compose file, the image or the environment.

```sh
scripts/make-secrets.sh
```

creates, without overwriting anything that exists:

| File | What |
|---|---|
| `postgres-password` | The PostgreSQL superuser's password: administration and backups only. |
| `memcisive-db-password`, `migration-database-url` | The owner role `memcisive`, used only by `memcisive db upgrade`. |
| `memcisive-app-db-password`, `database-url` | The runtime role `memcisive_app`, used by everything else. |
| `signing-key.pem` | The key that signs access tokens. |

Then add the three keys that can't be generated, each a file holding just the key:

```sh
cd /srv/memcisive/secrets
(umask 077; printf '%s' 'BEDROCK-KEY-FOR-THE-API'    > bedrock-api-key-api)
(umask 077; printf '%s' 'BEDROCK-KEY-FOR-THE-WORKER' > bedrock-api-key-worker)
(umask 077; printf '%s' 'sk-ant-…'                   > anthropic-api-key)
chmod 444 *
```

Use two different Bedrock keys, so each can be rotated or revoked alone. (Typing a key on the command line puts it in your shell history: clear it, or paste into an editor instead.)

**Permissions.** The containers run as other users than you (memcisive as 10001, PostgreSQL as 999) and read the files directly, so the files are world-readable (444) and the **directory** is the protection: `secrets/` is `700`, owned by the deploy user, so nobody else on the VM can open anything in it. Keep it that way, and keep a copy of the directory in your password manager or secrets store: losing `signing-key.pem` logs every client out; losing the database passwords means resetting them as the superuser.

The database passwords take effect when PostgreSQL first starts with an empty volume. To change them later, see [Rotating secrets](#rotating-secrets).

## TLS certificate

nginx reads the certificate from the VM's `/etc/letsencrypt`, where certbot keeps it. Get the first one before starting nginx, while port 80 is free:

```sh
sudo certbot certonly --standalone -d memcisive.example.com -m you@example.com --agree-tos
```

Once memcisive runs (next section), switch renewals to the webroot method, which needs no downtime, and reload nginx after each renewal:

```sh
sudo certbot reconfigure --cert-name memcisive.example.com \
  --webroot --webroot-path /srv/memcisive/acme \
  --deploy-hook "cd /srv/memcisive && docker compose -f docker-compose.prod.yml exec -T nginx nginx -s reload"
sudo certbot renew --dry-run
```

(With an older certbot, edit `/etc/letsencrypt/renewal/memcisive.example.com.conf` instead: `authenticator = webroot`, `webroot_path = /srv/memcisive/acme,` and a `[[webroot_map]]` entry; put the reload command in `/etc/letsencrypt/renewal-hooks/deploy/`.)

certbot's timer renews certificates about a month before they expire. Any other certificate works too: put `fullchain.pem` and `privkey.pem` in `/etc/letsencrypt/live/memcisive.example.com/`, or change the paths in [docker/nginx/templates/memcisive.conf.template](../docker/nginx/templates/memcisive.conf.template).

## First start

```sh
cd /srv/memcisive
mkdir -p acme backups
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps        # all healthy (prometheus has no health check)
docker compose -f docker-compose.prod.yml run --rm api create-client my-agent   # prints the API key once
```

Order on every `up`: PostgreSQL (on an empty volume it creates the roles, the database and pgvector), then `migrate` (`memcisive db upgrade` as the owner, which also grants the runtime role its access), then the API server and the worker, then nginx once the API is ready.

Check it from outside:

```sh
curl -sI http://memcisive.example.com/ | head -1                   # 301 to https
curl -s https://memcisive.example.com/ready                        # {"status":"ready"}
curl -s -X POST https://memcisive.example.com/v1/auth/token -H "Authorization: Bearer $MEMCISIVE_API_KEY"
docker compose -f docker-compose.prod.yml run --rm api bedrock check --all
docker compose -f docker-compose.prod.yml run --rm api llm check
docker compose -f docker-compose.prod.yml run --rm api db status   # role memcisive_app, owns the tables: no
```

Client administration works the same way: `docker compose -f docker-compose.prod.yml run --rm api <command>`, e.g. `list-clients`, `set-limits`, `usage` (see [Clients and API keys](guide.md#clients-and-api-keys)). These commands connect as the runtime role, like the server.

**Connecting agents.** Give each agent its own key from `create-client`, and the server's address without `/v1`. Python agents use the [client](../sdk/python/README.md) from PyPI (`pip install memcisive-client`), which renews tokens and retries `503`s during upgrades by itself:

```sh
export MEMCISIVE_BASE_URL=https://memcisive.example.com
export MEMCISIVE_API_KEY=memcisive_…
```

**What the hardening means.** memcisive's containers have a read-only root filesystem (only `/tmp` is writable, in memory), no Linux capabilities, and can't gain privileges; they run as user 10001. The image contains memcisive and its dependencies only, without build tools. If you add something that needs to write files, give it a volume or tmpfs instead of lifting `read_only`.

**Caller addresses.** memcisive's access lines carry the caller's address, as nginx reports it (`MEMCISIVE_FORWARDED_ALLOW_IPS` trusts the memcisive network only). On Linux, nginx sees the real address; on Docker Desktop, every caller appears as the network gateway.

## Routine jobs

As the deploy user's crontab (`crontab -e`):

```cron
# Nightly backup at 03:15 UTC: database and roles; keep 14 days locally.
15 3 * * *  cd /srv/memcisive && docker compose -f docker-compose.prod.yml exec -T postgres pg_dump -U postgres -Fc memcisive > backups/memcisive-$(date -u +\%F).dump && docker compose -f docker-compose.prod.yml exec -T postgres pg_dumpall -U postgres --roles-only > backups/roles.sql && find backups -name 'memcisive-*.dump' -mtime +14 -delete
# Weekly restore drill, Sundays 04:00: mails its output if cron mail is set up.
0 4 * * 0   cd /srv/memcisive && scripts/restore-drill.sh -f docker-compose.prod.yml
# Monthly, on the 2nd: delete usage records older than 400 days.
0 5 2 * *   cd /srv/memcisive && docker compose -f docker-compose.prod.yml run --rm api prune-usage
```

- **Copy backups off the VM**, encrypted (they contain every client's memories, and `roles.sql` the password hashes): e.g. `age` or `gpg`, then to object storage with its own retention. A backup only on the VM is lost with the VM.
- **Point-in-time recovery** (losing seconds instead of up to a day) needs WAL archiving with pgBackRest or WAL-G, or a managed PostgreSQL instead of the `postgres` container; see [Backups](guide.md#backups).
- Restoring: see [Backups](guide.md#backups). Run the [restore drill](../scripts/restore-drill.sh) by hand after setting up backups, and restore onto a separate machine now and then.

## Monitoring

- **Logs:** `docker compose -f docker-compose.prod.yml logs -f api worker nginx`. memcisive logs JSON lines; the `X-Request-ID` in nginx's lines (`rid=`) and memcisive's (`request_id`) is the same, so one request can be followed through both. Container logs are rotated at 5 × 50 MB per service. Ship them to a log service if you have one (Docker logging drivers, or an agent reading the JSON files).
- **Metrics:** Prometheus scrapes the API and worker every 15 s and keeps 30 days. Its UI listens on the VM only: `ssh -L 9090:127.0.0.1:9090 <vm>`, then open http://127.0.0.1:9090 (Alerts shows the [rules](../docker/prometheus/alerts.yml)).
- **Alerts need an Alertmanager** to reach anyone: add an `alertmanager` service (image `prom/alertmanager`) with your email, Slack or pager settings, and point Prometheus at it with an `alerting:` block in [docker/prometheus/prometheus.yml](../docker/prometheus/prometheus.yml). Also watch the VM from outside, e.g. an uptime check on `https://memcisive.example.com/ready`: if the VM is down, so is its Prometheus.
- **Disk:** PostgreSQL's volume, backups and logs. Alert at 80% full.

## Upgrading memcisive

Upgrade from one release to another, e.g. `v0.1.0` to `v0.2.0`. First read the new release's notes on the [releases page](https://github.com/mah1s/memcisive/releases), and those of any release in between: they say what changed, which migrations run, and what you have to do (an **Upgrade** section).

```sh
cd /srv/memcisive
git fetch --tags
git diff v0.1.0 v0.2.0 -- docker-compose.prod.yml.example   # copy these changes into docker-compose.prod.yml
docker compose -f docker-compose.prod.yml exec -T postgres pg_dump -U postgres -Fc memcisive > backups/before-v0.2.0.dump
git switch --detach v0.2.0
sed -i 's/^MEMCISIVE_VERSION=.*/MEMCISIVE_VERSION=0.2.0/' .env
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml run --rm api db status   # schema at the new version
```

**Your compose file is a copy.** New settings, services or changed options in a release arrive in `docker-compose.prod.yml.example`, never in your `docker-compose.prod.yml`, so bring them over using the `git diff` above. Everything else the containers use (the nginx template, the Prometheus configuration and alerts, the database init script, the scripts) is in the repository and changes with the release.

`up -d` recreates the changed containers: `migrate` runs first, then the API server and worker restart. Requests in progress finish (up to 20 s); with one API container, new connections get nginx's `503 service_unavailable` for the few seconds the API takes to start, so clients should retry on 503 (the Python client does). The release notes mention migrations that take long on big tables.

**Rolling back** to the previous release, e.g. after a failed check:

```sh
git switch --detach v0.1.0
sed -i 's/^MEMCISIVE_VERSION=.*/MEMCISIVE_VERSION=0.1.0/' .env   # its image is still there: no build needed
docker compose -f docker-compose.prod.yml up -d
```

Undo any changes you made to `docker-compose.prod.yml` for the new release too. A migration can't always be undone: if the release changed the schema (the notes say so), restore the backup taken before the upgrade instead of only switching back. Old images take disk space; remove the ones you no longer need with `docker image rm memcisive:<version>`.

## Scaling

One API container handles about 45 `/context` or 180 search requests per second with the default 100 threads ([Capacity](guide.md#capacity)); embedding throughput grows with workers.

- **More workers:** `docker compose -f docker-compose.prod.yml up -d --scale worker=3`. Prometheus finds them by itself.
- **More API containers:** `up -d --scale api=2`, then `docker compose -f docker-compose.prod.yml exec nginx nginx -s reload` (nginx reads the API addresses when it starts or reloads). Per-client rate limits count per container, so a client can get up to that many times its limit.
- **Database connections:** each memcisive process opens up to `MEMCISIVE_DB_POOL_SIZE` (10) plus, for a worker, one for notifications; PostgreSQL allows 100 by default. Beyond a few containers, put PgBouncer in front ([PgBouncer](guide.md#pgbouncer)) or raise `max_connections`.
- **Beyond one VM:** move PostgreSQL to a managed service first (backups, point-in-time recovery, failover), then run API and worker containers on several VMs behind a load balancer. The same image and settings apply.

## Rotating secrets

| Secret | How |
|---|---|
| **Signing key** | `docker run --rm --network none memcisive:$(sed -n 's/^MEMCISIVE_VERSION=//p' .env) signing-key generate 2>/dev/null > secrets/new-signing-key.pem` (the running release's image). Rename the current `signing-key.pem` to `previous-signing-keys.pem` and the new one to `signing-key.pem`. In the compose file, use the commented `previous_signing_keys` lines: the `MEMCISIVE_PREVIOUS_SIGNING_KEYS_FILE` setting and `secrets:` list of `api`, and the secret's definition at the end. `up -d`. Old tokens stay valid until they expire (15 minutes by default); after that, undo the compose changes, delete the previous key and `up -d`. |
| **Bedrock keys** | Create a new key in the AWS console, replace the file (`bedrock-api-key-api` or `-worker`), `up -d --force-recreate api` (or `worker`), check with `bedrock check --all`, then revoke the old key. Keys expire: note the date and rotate before it. |
| **Anthropic key** | Create a new key, replace `anthropic-api-key`, `up -d --force-recreate api`, check with `llm check`, revoke the old one. |
| **Database passwords** | As the superuser, `ALTER ROLE memcisive_app PASSWORD '…'` (via `docker compose exec postgres psql -U postgres`), then write the same password into `memcisive-app-db-password` and `database-url`, and `up -d --force-recreate api worker`. The same for `memcisive` with `memcisive-db-password` and `migration-database-url`. |
| **Client API keys** | `rotate-key ID`, then `revoke-old-keys ID` once the client switched ([Clients and API keys](guide.md#clients-and-api-keys)). |
| **TLS certificate** | Automatic (certbot); check with `sudo certbot renew --dry-run`. |

Replaced secret files must keep mode 444 (`chmod 444 secrets/*`).

## Updating base images

The [Dockerfile](../Dockerfile) pins `python:3.15-slim` by digest and `uv` by version, so a rebuild gets exactly the same base. Update them on purpose, e.g. monthly and after security advisories:

```sh
docker pull python:3.15-slim && docker image inspect --format '{{index .RepoDigests 0}}' python:3.15-slim
```

The pins are part of the repository, so new ones arrive with a release: put the new digest in `PYTHON_IMAGE` (and a newer `uv` version in `UV_IMAGE` if wanted), run the tests, release it (a patch version is enough) and deploy that release as in [Upgrading memcisive](#upgrading-memcisive). The compose file pins nginx and Prometheus by version; `pgvector/pgvector:pg17` follows PostgreSQL 17's minor releases, which are safe to take (`docker compose pull postgres && up -d postgres`). Tools such as Dependabot or Renovate can propose these updates as pull requests.

## Production checklist

Before going live:

- [ ] The VM runs a release: `git describe --tags` in `/srv/memcisive` shows a `v…` tag, `git status` is clean, and `MEMCISIVE_VERSION` in `.env` matches it.
- [ ] DNS points at the VM; the firewall allows only 443, 80 and SSH from your addresses.
- [ ] `secrets/` is `700`, the files `444`, and a copy is in your secrets store.
- [ ] Two different Bedrock keys; their expiry dates are noted.
- [ ] `https://memcisive.example.com/ready` answers; `http://` redirects; `certbot renew --dry-run` passes.
- [ ] `db status`: role `memcisive_app`, superuser no, bypass RLS no, owns the tables no.
- [ ] `bedrock check --all` and `llm check` pass from the API container.
- [ ] `MEMCISIVE_ENV=production` (API docs hidden: `/docs` returns 404).
- [ ] Nightly backups run, are copied off the VM encrypted, and the restore drill passes.
- [ ] `prune-usage` is scheduled.
- [ ] Prometheus shows all targets up; an Alertmanager delivers alerts; an outside uptime check watches `/ready`.
- [ ] Rate limits and quotas fit your clients (`set-limits`; [Limits](guide.md#limits)).
- [ ] The Cohere Rerank quota in us-east-1 has been raised for your traffic.
- [ ] Data processing is understood: memory text goes to Bedrock in `MEMCISIVE_BEDROCK_REGION` and to Anthropic for condensing (`MEMCISIVE_LLM_INFERENCE_GEO`).
