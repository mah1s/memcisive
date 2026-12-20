#!/usr/bin/env bash
# Restore drill for the Docker Compose setup: back up the memcisive database, restore
# the backup into a scratch database on the same server, and check that the copy is
# complete: same schema version, same row counts, row-level security still forced,
# the runtime role's access intact. The scratch database is dropped afterwards; the
# live database is only read.
#
#   scripts/restore-drill.sh                      # uses ./docker-compose.yml
#   scripts/restore-drill.sh -p NAME -f FILE      # any docker compose options
#
# Environment: MEMCISIVE_DB_NAME (memcisive), MEMCISIVE_DB_USER (memcisive, the owner),
# MEMCISIVE_DB_APP_USER (memcisive_app, the runtime role), POSTGRES_USER (postgres).
# A real drill also restores onto another server; see docs/guide.md: Backups.
set -euo pipefail

DB="${MEMCISIVE_DB_NAME:-memcisive}"
OWNER="${MEMCISIVE_DB_USER:-memcisive}"
APP="${MEMCISIVE_DB_APP_USER:-memcisive_app}"
SUPER="${POSTGRES_USER:-postgres}"
SCRATCH="${DB}_restore_drill"
compose=(docker compose "$@")

psql_in() {  # psql_in DATABASE SQL: one value per line, no headers
    "${compose[@]}" exec -T postgres psql -U "$SUPER" -d "$1" -v ON_ERROR_STOP=1 -qAt -c "$2"
}

dump="$(mktemp "${TMPDIR:-/tmp}/memcisive-drill.XXXXXX")"
trap 'rm -f "$dump"; psql_in postgres "DROP DATABASE IF EXISTS \"$SCRATCH\"" >/dev/null 2>&1 || true' EXIT

echo "1. Backing up $DB (pg_dump as $SUPER, custom format)..."
# As the superuser: pg_dump refuses to dump tables whose rows row-level security hides.
"${compose[@]}" exec -T postgres pg_dump -U "$SUPER" -Fc "$DB" > "$dump"
echo "   $(wc -c < "$dump" | tr -d ' ') bytes"

echo "2. Restoring into $SCRATCH..."
psql_in postgres "DROP DATABASE IF EXISTS \"$SCRATCH\"" >/dev/null 2>&1
psql_in postgres "CREATE DATABASE \"$SCRATCH\" OWNER \"$OWNER\"" >/dev/null
"${compose[@]}" exec -T postgres pg_restore -U "$SUPER" -d "$SCRATCH" --exit-on-error < "$dump"

echo "3. Comparing..."
tables="$(psql_in "$DB" "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")"
failed=0
check() {  # check WHAT LIVE RESTORED
    if [[ -n "$2" && "$2" == "$3" ]]; then
        printf '   ok    %-34s %s\n' "$1" "$2"
    else
        printf '   FAIL  %-34s live %s, restored %s\n' "$1" "$2" "$3"
        failed=1
    fi
}
for table in $tables; do
    query="SELECT count(*) FROM \"$table\""  # the superuser sees every client's rows
    check "rows in $table" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"
done
query="SELECT version_num FROM alembic_version"
check "schema version" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"
query="SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
       WHERE n.nspname = 'public' AND c.relkind = 'r' AND c.relforcerowsecurity"
check "tables with forced RLS" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"
query="SELECT count(*) FROM pg_policies WHERE schemaname = 'public'"
check "RLS policies" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"
query="SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
       WHERE n.nspname = 'public' AND c.relkind = 'r'
       AND has_table_privilege('$APP', c.oid, 'SELECT')"
check "tables $APP may read" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"
query="SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND tableowner = '$OWNER'"
check "tables owned by $OWNER" "$(psql_in "$DB" "$query")" "$(psql_in "$SCRATCH" "$query")"

if (( failed )); then
    echo "Restore drill FAILED: the restored copy differs (writes during the drill also cause this)."
    exit 1
fi
echo "Restore drill passed. $SCRATCH is dropped now."
