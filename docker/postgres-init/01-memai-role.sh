#!/bin/bash
# Creates memai's database role and database. Run by the postgres image as the
# superuser, once, when the data volume is empty.
#
# The role is deliberately not a superuser and cannot bypass row-level
# security (RLS), so the database itself keeps clients' memories apart.
# It owns the database, which is enough for migrations, except for creating
# the pgvector extension: pgvector is not a "trusted" extension, so only a
# superuser can create it. It is created here, once, for the memai database.
set -euo pipefail

: "${MEMAI_DB_NAME:?}" "${MEMAI_DB_USER:?}" "${MEMAI_DB_PASSWORD:?}"

# Values are passed as psql variables (:"ident" / :'literal'), so psql quotes them.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
    -v app_db="$MEMAI_DB_NAME" \
    -v app_user="$MEMAI_DB_USER" \
    -v app_password="$MEMAI_DB_PASSWORD" <<'SQL'
CREATE ROLE :"app_user" LOGIN PASSWORD :'app_password'
    NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
CREATE DATABASE :"app_db" OWNER :"app_user";
\connect :"app_db"
CREATE EXTENSION IF NOT EXISTS vector;
SQL
