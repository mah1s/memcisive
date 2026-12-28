#!/usr/bin/env bash
# Creates the secret files docker-compose.prod.yml.example needs, in ./secrets/:
# random database passwords, the two database URLs that use them, and a token-signing
# key. Never overwrites a file that exists. The three API keys (Bedrock x2, Anthropic)
# can't be generated: it lists them for you to add.
#
#   scripts/make-secrets.sh            # needs openssl, and docker for the signing key
#
# Environment: SECRETS_DIR (./secrets), MEMCISIVE_IMAGE (default memcisive:<MEMCISIVE_VERSION>,
# the version taken from the environment or ./.env, else "local", as the compose file names
# the image it builds with `docker compose -f docker-compose.prod.yml build`), DB_HOST
# (postgres), DB_NAME (memcisive).
set -euo pipefail

dir="${SECRETS_DIR:-secrets}"
version="${MEMCISIVE_VERSION:-}"
if [[ -z "$version" && -f .env ]]; then
    version="$(sed -n 's/^MEMCISIVE_VERSION=//p' .env | tail -n 1)"
fi
image="${MEMCISIVE_IMAGE:-memcisive:${version:-local}}"
host="${DB_HOST:-postgres}"
db="${DB_NAME:-memcisive}"

umask 077  # files readable by their owner only while being written
mkdir -p "$dir"
chmod 700 "$dir"  # the directory protects the files on the host

created=()
write() {  # write NAME VALUE: create $dir/NAME unless it exists
    local path="$dir/$1"
    if [[ -e "$path" ]]; then
        echo "kept     $path (exists)"
        return
    fi
    printf '%s' "$2" > "$path"
    created+=("$path")
    echo "created  $path"
}
password() { openssl rand -base64 33 | tr '+/' '-_' | tr -d '\n='; }  # URL-safe
read_file() { cat "$dir/$1"; }

write postgres-password "$(password)"
write memcisive-db-password "$(password)"
write memcisive-app-db-password "$(password)"
write migration-database-url "postgresql://memcisive:$(read_file memcisive-db-password)@$host:5432/$db"
write database-url "postgresql://memcisive_app:$(read_file memcisive-app-db-password)@$host:5432/$db"
if [[ -e "$dir/signing-key.pem" ]]; then
    echo "kept     $dir/signing-key.pem (exists)"
else
    # Into a temporary file first: a failed run must not leave an empty key behind,
    # which the next run would keep.
    tmp="$dir/.signing-key.pem.tmp"
    if docker run --rm --network none "$image" signing-key generate 2>"$tmp.err" > "$tmp" \
            && grep -q "BEGIN PRIVATE KEY" "$tmp"; then
        mv "$tmp" "$dir/signing-key.pem"
        rm -f "$tmp.err"
        created+=("$dir/signing-key.pem")
        echo "created  $dir/signing-key.pem"
    else
        echo "FAILED   $dir/signing-key.pem: could not generate it with the image $image:" >&2
        sed 's/^/         /' "$tmp.err" >&2
        echo "         Is Docker running, and is the image built (docker compose -f" \
             "docker-compose.prod.yml build)? Set MEMCISIVE_IMAGE to use another image." >&2
        rm -f "$tmp" "$tmp.err"
        exit 1
    fi
fi

# The containers run as other users (memcisive: 10001, postgres: 999) and mount these
# files directly, so the files are readable by all; the directory (700) keeps other
# users of this machine out.
chmod 444 "$dir"/* 2>/dev/null || true

missing=()
for name in bedrock-api-key-api bedrock-api-key-worker anthropic-api-key; do
    [[ -e "$dir/$name" ]] || missing+=("$dir/$name")
done
if (( ${#missing[@]} )); then
    echo
    echo "Still needed (docs/deployment.md: Secrets), each a file with just the key:"
    printf '  %s\n' "${missing[@]}"
    echo "Write them with e.g.: (umask 077; printf '%s' 'KEY' > $dir/anthropic-api-key) && chmod 444 $dir/anthropic-api-key"
fi
if [[ -e "$dir/database-url" && ${#created[@]} -gt 0 ]]; then
    echo
    echo "Database passwords take effect when PostgreSQL first starts with an empty volume."
fi
