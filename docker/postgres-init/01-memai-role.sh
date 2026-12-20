#!/bin/bash
# Creates memai's database roles and database. Run by the postgres image as the
# superuser, once, when the data volume is empty.
#
# Two roles, neither a superuser nor able to bypass row-level security (RLS), so
# the database itself keeps clients' memories apart:
#   MEMAI_DB_USER      owns the database and memai's tables; runs migrations only
#                      (`memai db upgrade`, MEMAI_MIGRATION_DATABASE_URL).
#   MEMAI_DB_APP_USER  the runtime role for the API server, workers and admin
#                      commands (MEMAI_DATABASE_URL). It may read and write rows,
#                      nothing else; `memai db upgrade` grants it that.
# pgvector is not a "trusted" extension, so only a superuser can create it: that
# is done here, once, for the memai database.
#
# Passwords come from MEMAI_DB_PASSWORD / MEMAI_DB_APP_PASSWORD, or from files named
# by MEMAI_DB_PASSWORD_FILE / MEMAI_DB_APP_PASSWORD_FILE (Docker secrets).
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
from_file MEMAI_DB_PASSWORD
from_file MEMAI_DB_APP_PASSWORD

: "${MEMAI_DB_NAME:?}" "${MEMAI_DB_USER:?}" "${MEMAI_DB_PASSWORD:?}"
: "${MEMAI_DB_APP_USER:?}" "${MEMAI_DB_APP_PASSWORD:?}"

# Values are passed as psql variables (:"ident" / :'literal'), so psql quotes them.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
    -v app_db="$MEMAI_DB_NAME" \
    -v owner_user="$MEMAI_DB_USER" \
    -v owner_password="$MEMAI_DB_PASSWORD" \
    -v app_user="$MEMAI_DB_APP_USER" \
    -v app_password="$MEMAI_DB_APP_PASSWORD" <<'SQL'
CREATE ROLE :"owner_user" LOGIN PASSWORD :'owner_password'
    NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE ROLE :"app_user" LOGIN PASSWORD :'app_password'
    NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE DATABASE :"app_db" OWNER :"owner_user";
\connect :"app_db"
CREATE EXTENSION IF NOT EXISTS vector;
SQL
