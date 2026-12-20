# Deploying memai

This guide runs memai in production on **one Linux VM with Docker Compose, behind nginx**: PostgreSQL, migrations, the API server, a worker, nginx with TLS, and Prometheus, all from [docker-compose.prod.yml.example](../docker-compose.prod.yml.example). Settings and features are described in the [guide](guide.md); this one is about running them in production.

```
             internet
                │  443 (80: redirect + certificate renewals)
          ┌─────▼─────┐
          │   nginx   │  TLS, 2 MiB body limit, token-request limit per address
          └─────┬─────┘
                │  memai network (172.30.10.0/24), nothing else published
     ┌──────────▼──┐   ┌──────────┐   ┌────────────┐
     │  api (8282) │   │  worker  │   │ prometheus │ ◄── 127.0.0.1:9090 (SSH tunnel)
     └──────┬──────┘   └────┬─────┘   └────────────┘
            │  memai_app    │  memai_app            (migrate: as memai, on every start)
          ┌─▼───────────────▼─┐
          │ postgres+pgvector │  volume postgres-data
          └───────────────────┘
   Bedrock (us-east-1): api + worker, separate keys    Anthropic API: api only
```

Contents: [Requirements](#requirements) · [Install](#install) · [Secrets](#secrets) · [TLS certificate](#tls-certificate) · [First start](#first-start) · [Routine jobs](#routine-jobs) · [Monitoring](#monitoring) · [Upgrading memai](#upgrading-memai) · [Scaling](#scaling) · [Rotating secrets](#rotating-secrets) · [Updating base images](#updating-base-images) · [Production checklist](#production-checklist)

## Requirements

- **A VM** with Linux, 2 vCPUs and 4 GB of memory to start; the database grows with memories (a few KB per chunk of about 2,000 characters: text, vector and indexes). See [Scaling](#scaling) for when to grow.
- **Docker Engine** with the Compose plugin (`docker compose version`: v2.20 or later).
- **A DNS name** for the API (here `memai.example.com`) pointing at the VM.
- **Firewall:** inbound 443 and 80 (redirects and certificate renewals) from anywhere, 22 (SSH) from your addresses only. Nothing else: PostgreSQL, the API and the metrics are not published.
- **certbot** on the VM (`apt install certbot`, 2.3 or later).
- **Accounts:** AWS with Amazon Bedrock access in us-east-1 to Titan Text Embeddings V2 and Cohere Rerank 3.5, and two Bedrock API keys; an Anthropic API key. Ask AWS for a higher Cohere Rerank quota before real traffic: the default throttles reranking under load.

## Install

```sh
sudo mkdir -p /srv/memai && sudo chown "$USER" /srv/memai
git clone <your memai repository> /srv/memai && cd /srv/memai
cp docker-compose.prod.yml.example docker-compose.prod.yml   # git-ignored: your changes stay yours
echo "MEMAI_DOMAIN=memai.example.com" > .env                 # read by docker compose itself
docker compose -f docker-compose.prod.yml build
```

`.env` here only fills in `${MEMAI_DOMAIN}` (and optionally `MEMAI_VERSION`, the image tag) in the compose file; memai's settings are in the compose file's `environment:` blocks. Review them, e.g. `MEMAI_BEDROCK_REGION`, `MEMAI_WORKER_CONCURRENCY`, `MEMAI_LLM_INFERENCE_GEO`, and add any from the guide's [configuration table](guide.md#configuration-env).

## Secrets

Every secret is a file in `/srv/memai/secrets/`, mounted into the containers that need it as a Docker secret (`/run/secrets/…`, passed as `*_FILE` settings). None is in the compose file, the image or the environment.

```sh
scripts/make-secrets.sh
```

creates, without overwriting anything that exists:

| File | What |
|---|---|
| `postgres-password` | The PostgreSQL superuser's password: administration and backups only. |
| `memai-db-password`, `migration-database-url` | The owner role `memai`, used only by `memai db upgrade`. |
| `memai-app-db-password`, `database-url` | The runtime role `memai_app`, used by everything else. |
| `signing-key.pem` | The key that signs access tokens. |

Then add the three keys that can't be generated, each a file holding just the key:

```sh
cd /srv/memai/secrets
(umask 077; printf '%s' 'BEDROCK-KEY-FOR-THE-API'    > bedrock-api-key-api)
(umask 077; printf '%s' 'BEDROCK-KEY-FOR-THE-WORKER' > bedrock-api-key-worker)
(umask 077; printf '%s' 'sk-ant-…'                   > anthropic-api-key)
chmod 444 *
```

Use two different Bedrock keys, so each can be rotated or revoked alone. (Typing a key on the command line puts it in your shell history: clear it, or paste into an editor instead.)

**Permissions.** The containers run as other users than you (memai as 10001, PostgreSQL as 999) and read the files directly, so the files are world-readable (444) and the **directory** is the protection: `secrets/` is `700`, owned by the deploy user, so nobody else on the VM can open anything in it. Keep it that way, and keep a copy of the directory in your password manager or secrets store: losing `signing-key.pem` logs every client out; losing the database passwords means resetting them as the superuser.

The database passwords take effect when PostgreSQL first starts with an empty volume. To change them later, see [Rotating secrets](#rotating-secrets).

## TLS certificate

nginx reads the certificate from the VM's `/etc/letsencrypt`, where certbot keeps it. Get the first one before starting nginx, while port 80 is free:

```sh
sudo certbot certonly --standalone -d memai.example.com -m you@example.com --agree-tos
```

Once memai runs (next section), switch renewals to the webroot method, which needs no downtime, and reload nginx after each renewal:

```sh
sudo certbot reconfigure --cert-name memai.example.com \
  --webroot --webroot-path /srv/memai/acme \
  --deploy-hook "cd /srv/memai && docker compose -f docker-compose.prod.yml exec -T nginx nginx -s reload"
sudo certbot renew --dry-run
```

(With an older certbot, edit `/etc/letsencrypt/renewal/memai.example.com.conf` instead: `authenticator = webroot`, `webroot_path = /srv/memai/acme,` and a `[[webroot_map]]` entry; put the reload command in `/etc/letsencrypt/renewal-hooks/deploy/`.)

certbot's timer renews certificates about a month before they expire. Any other certificate works too: put `fullchain.pem` and `privkey.pem` in `/etc/letsencrypt/live/memai.example.com/`, or change the paths in [docker/nginx/templates/memai.conf.template](../docker/nginx/templates/memai.conf.template).

## First start

```sh
cd /srv/memai
mkdir -p acme backups
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps        # all healthy (prometheus has no health check)
docker compose -f docker-compose.prod.yml run --rm api create-client my-agent   # prints the API key once
```

Order on every `up`: PostgreSQL (on an empty volume it creates the roles, the database and pgvector), then `migrate` (`memai db upgrade` as the owner, which also grants the runtime role its access), then the API server and the worker, then nginx once the API is ready.

Check it from outside:

```sh
curl -sI http://memai.example.com/ | head -1                       # 301 to https
curl -s https://memai.example.com/ready                            # {"status":"ready"}
curl -s -X POST https://memai.example.com/v1/auth/token -H "Authorization: Bearer $MEMAI_API_KEY"
docker compose -f docker-compose.prod.yml run --rm api bedrock check --all
docker compose -f docker-compose.prod.yml run --rm api llm check
docker compose -f docker-compose.prod.yml run --rm api db status   # role memai_app, owns the tables: no
```

Client administration works the same way: `docker compose -f docker-compose.prod.yml run --rm api <command>`, e.g. `list-clients`, `set-limits`, `usage` (see [Clients and API keys](guide.md#clients-and-api-keys)). These commands connect as the runtime role, like the server.

**What the hardening means.** memai's containers have a read-only root filesystem (only `/tmp` is writable, in memory), no Linux capabilities, and can't gain privileges; they run as user 10001. The image contains memai and its dependencies only, without build tools. If you add something that needs to write files, give it a volume or tmpfs instead of lifting `read_only`.

**Caller addresses.** memai's access lines carry the caller's address, as nginx reports it (`MEMAI_FORWARDED_ALLOW_IPS` trusts the memai network only). On Linux, nginx sees the real address; on Docker Desktop, every caller appears as the network gateway.

## Routine jobs

As the deploy user's crontab (`crontab -e`):

```cron
# Nightly backup at 03:15 UTC: database and roles; keep 14 days locally.
15 3 * * *  cd /srv/memai && docker compose -f docker-compose.prod.yml exec -T postgres pg_dump -U postgres -Fc memai > backups/memai-$(date -u +\%F).dump && docker compose -f docker-compose.prod.yml exec -T postgres pg_dumpall -U postgres --roles-only > backups/roles.sql && find backups -name 'memai-*.dump' -mtime +14 -delete
# Weekly restore drill, Sundays 04:00: mails its output if cron mail is set up.
0 4 * * 0   cd /srv/memai && scripts/restore-drill.sh -f docker-compose.prod.yml
# Monthly, on the 2nd: delete usage records older than 400 days.
0 5 2 * *   cd /srv/memai && docker compose -f docker-compose.prod.yml run --rm api prune-usage
```

- **Copy backups off the VM**, encrypted (they contain every client's memories, and `roles.sql` the password hashes): e.g. `age` or `gpg`, then to object storage with its own retention. A backup only on the VM is lost with the VM.
- **Point-in-time recovery** (losing seconds instead of up to a day) needs WAL archiving with pgBackRest or WAL-G, or a managed PostgreSQL instead of the `postgres` container; see [Backups](guide.md#backups).
- Restoring: see [Backups](guide.md#backups). Run the [restore drill](../scripts/restore-drill.sh) by hand after setting up backups, and restore onto a separate machine now and then.

## Monitoring

- **Logs:** `docker compose -f docker-compose.prod.yml logs -f api worker nginx`. memai logs JSON lines; the `X-Request-ID` in nginx's lines (`rid=`) and memai's (`request_id`) is the same, so one request can be followed through both. Container logs are rotated at 5 × 50 MB per service. Ship them to a log service if you have one (Docker logging drivers, or an agent reading the JSON files).
- **Metrics:** Prometheus scrapes the API and worker every 15 s and keeps 30 days. Its UI listens on the VM only: `ssh -L 9090:127.0.0.1:9090 <vm>`, then open http://127.0.0.1:9090 (Alerts shows the [rules](../docker/prometheus/alerts.yml)).
- **Alerts need an Alertmanager** to reach anyone: add an `alertmanager` service (image `prom/alertmanager`) with your email, Slack or pager settings, and point Prometheus at it with an `alerting:` block in [docker/prometheus/prometheus.yml](../docker/prometheus/prometheus.yml). Also watch the VM from outside, e.g. an uptime check on `https://memai.example.com/ready`: if the VM is down, so is its Prometheus.
- **Disk:** PostgreSQL's volume, backups and logs. Alert at 80% full.

## Upgrading memai

```sh
cd /srv/memai
docker compose -f docker-compose.prod.yml exec -T postgres pg_dump -U postgres -Fc memai > backups/before-upgrade-$(date -u +%F).dump
git pull
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d
```

`up -d` recreates the changed containers: `migrate` runs first, then the API server and worker restart. Requests in progress finish (up to 20 s); with one API container, new connections get nginx's `503 service_unavailable` for the few seconds the API takes to start, so clients should retry on 503. Read the release notes for migrations that take long on big tables.

**Rolling back** code is `git checkout <previous>` and the same build and `up`. A migration can't always be undone safely: if the upgrade changed the schema, restore the backup taken before it.

## Scaling

One API container handles about 45 `/context` or 180 search requests per second with the default 100 threads ([Capacity](guide.md#capacity)); embedding throughput grows with workers.

- **More workers:** `docker compose -f docker-compose.prod.yml up -d --scale worker=3`. Prometheus finds them by itself.
- **More API containers:** `up -d --scale api=2`, then `docker compose -f docker-compose.prod.yml exec nginx nginx -s reload` (nginx reads the API addresses when it starts or reloads). Per-client rate limits count per container, so a client can get up to that many times its limit.
- **Database connections:** each memai process opens up to `MEMAI_DB_POOL_SIZE` (10) plus, for a worker, one for notifications; PostgreSQL allows 100 by default. Beyond a few containers, put PgBouncer in front ([PgBouncer](guide.md#pgbouncer)) or raise `max_connections`.
- **Beyond one VM:** move PostgreSQL to a managed service first (backups, point-in-time recovery, failover), then run API and worker containers on several VMs behind a load balancer. The same image and settings apply.

## Rotating secrets

| Secret | How |
|---|---|
| **Signing key** | `docker run --rm --network none memai:local signing-key generate 2>/dev/null > secrets/new-signing-key.pem`. Rename the current `signing-key.pem` to `previous-signing-keys.pem` and the new one to `signing-key.pem`. In the compose file, use the commented `previous_signing_keys` lines: the `MEMAI_PREVIOUS_SIGNING_KEYS_FILE` setting and `secrets:` list of `api`, and the secret's definition at the end. `up -d`. Old tokens stay valid until they expire (15 minutes by default); after that, undo the compose changes, delete the previous key and `up -d`. |
| **Bedrock keys** | Create a new key in the AWS console, replace the file (`bedrock-api-key-api` or `-worker`), `up -d --force-recreate api` (or `worker`), check with `bedrock check --all`, then revoke the old key. Keys expire: note the date and rotate before it. |
| **Anthropic key** | Create a new key, replace `anthropic-api-key`, `up -d --force-recreate api`, check with `llm check`, revoke the old one. |
| **Database passwords** | As the superuser, `ALTER ROLE memai_app PASSWORD '…'` (via `docker compose exec postgres psql -U postgres`), then write the same password into `memai-app-db-password` and `database-url`, and `up -d --force-recreate api worker`. The same for `memai` with `memai-db-password` and `migration-database-url`. |
| **Client API keys** | `rotate-key ID`, then `revoke-old-keys ID` once the client switched ([Clients and API keys](guide.md#clients-and-api-keys)). |
| **TLS certificate** | Automatic (certbot); check with `sudo certbot renew --dry-run`. |

Replaced secret files must keep mode 444 (`chmod 444 secrets/*`).

## Updating base images

The [Dockerfile](../Dockerfile) pins `python:3.15-slim` by digest and `uv` by version, so a rebuild gets exactly the same base. Update them on purpose, e.g. monthly and after security advisories:

```sh
docker pull python:3.15-slim && docker image inspect --format '{{index .RepoDigests 0}}' python:3.15-slim
```

Put the new digest in `PYTHON_IMAGE` (and a newer `uv` version in `UV_IMAGE` if wanted), rebuild, run the tests, deploy as in [Upgrading memai](#upgrading-memai). The compose file pins nginx and Prometheus by version; `pgvector/pgvector:pg17` follows PostgreSQL 17's minor releases, which are safe to take (`docker compose pull postgres && up -d postgres`). Tools such as Dependabot or Renovate can propose these updates as pull requests.

## Production checklist

Before going live:

- [ ] DNS points at the VM; the firewall allows only 443, 80 and SSH from your addresses.
- [ ] `secrets/` is `700`, the files `444`, and a copy is in your secrets store.
- [ ] Two different Bedrock keys; their expiry dates are noted.
- [ ] `https://memai.example.com/ready` answers; `http://` redirects; `certbot renew --dry-run` passes.
- [ ] `db status`: role `memai_app`, superuser no, bypass RLS no, owns the tables no.
- [ ] `bedrock check --all` and `llm check` pass from the API container.
- [ ] `MEMAI_ENV=production` (API docs hidden: `/docs` returns 404).
- [ ] Nightly backups run, are copied off the VM encrypted, and the restore drill passes.
- [ ] `prune-usage` is scheduled.
- [ ] Prometheus shows all targets up; an Alertmanager delivers alerts; an outside uptime check watches `/ready`.
- [ ] Rate limits and quotas fit your clients (`set-limits`; [Limits](guide.md#limits)).
- [ ] The Cohere Rerank quota in us-east-1 has been raised for your traffic.
- [ ] Data processing is understood: memory text goes to Bedrock in `MEMAI_BEDROCK_REGION` and to Anthropic for condensing (`MEMAI_LLM_INFERENCE_GEO`).
