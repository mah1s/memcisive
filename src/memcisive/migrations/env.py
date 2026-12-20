"""Alembic environment for memcisive.

Migrations are plain SQL (op.execute); no ORM models are involved.
Run them with `memcisive db upgrade`. To create a new one (developers):

    uv run alembic revision -m "describe the change"
"""

import re

from alembic import context
from sqlalchemy import create_engine, pool

config = context.config


def _database_url() -> str:
    url = config.attributes.get("database_url")
    if url is None:  # invoked via the `alembic` CLI rather than `memcisive db upgrade`
        from memcisive.config import get_migration_database_url

        url = get_migration_database_url()
    # SQLAlchemy needs the driver named: use psycopg 3, as the app does.
    return re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", url)


def run_migrations_offline() -> None:
    """Print SQL instead of executing it (`alembic upgrade head --sql`)."""
    context.configure(url=_database_url(), literal_binds=True, transaction_per_migration=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, transaction_per_migration=True)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
