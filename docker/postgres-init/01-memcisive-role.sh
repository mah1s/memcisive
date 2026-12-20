#!/bin/bash
# Creates memcisive's database roles and database. Run by the postgres image as the
# superuser, once, when the data volume is empty.
#
# Two roles, neither a superuser nor able to bypass row-level security (RLS), so
# the database itself keeps clients' memories apart:
#   MEMCISIVE_DB_USER      owns the database and memcisive's tables; runs migrations only
#                      (`memcisive db upgrade`, MEMCISIVE_MIGRATION_DATABASE_URL).
#   MEMCISIVE_DB_APP_USER  the runtime role for the API server, workers and admin
#                      commands (MEMCISIVE_DATABASE_URL). It may read and write rows,
#                      nothing else; `memcisive db upgrade` grants it that.
# pgvector is not a "trusted" extension, so only a superuser can create it: that
# is done here, once, for the memcisive database.
#
# Passwords come from MEMCISIVE_DB_PASSWORD / MEMCISIVE_DB_APP_PASSWORD, or from files named
# by MEMCISIVE_DB_PASSWORD_FILE / MEMCISIVE_DB_APP_PASSWORD_FILE (Docker secrets).
set -euo pipefail

from_file() {  # from_file NAME: NAME, or the contents of the file named by NAME_FILE
    local name="$1" file_name="${1}_FILE"
    if [[ -n "${!name:-}" && -n "${!file_name:-}" ]]; then
        echo "Set $name or $file_name, not both." >&2
        exit 1
    fi
    if [[ -n "${!file_name:-}" ]]; then
        printf -v "$name" '%s' "$(< "${!file_name}")"
    fi
}
from_file MEMCISIVE_DB_PASSWORD
from_file MEMCISIVE_DB_APP_PASSWORD

: "${MEMCISIVE_DB_NAME:?}" "${MEMCISIVE_DB_USER:?}" "${MEMCISIVE_DB_PASSWORD:?}"
: "${MEMCISIVE_DB_APP_USER:?}" "${MEMCISIVE_DB_APP_PASSWORD:?}"

# Values are passed as psql variables (:"ident" / :'literal'), so psql quotes them.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
    -v app_db="$MEMCISIVE_DB_NAME" \
    -v owner_user="$MEMCISIVE_DB_USER" \
    -v owner_password="$MEMCISIVE_DB_PASSWORD" \
    -v app_user="$MEMCISIVE_DB_APP_USER" \
    -v app_password="$MEMCISIVE_DB_APP_PASSWORD" <<'SQL'
CREATE ROLE :"owner_user" LOGIN PASSWORD :'owner_password'
    NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE ROLE :"app_user" LOGIN PASSWORD :'app_password'
    NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE DATABASE :"app_db" OWNER :"owner_user";
\connect :"app_db"
CREATE EXTENSION IF NOT EXISTS vector;
SQL
