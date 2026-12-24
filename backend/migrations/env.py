"""Alembic environment reading DATABASE_URL from workspace settings (.env)."""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from backend.database import normalize_pg_url
from backend.models import Base
from backend.settings import load_settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    """Resolve DB URL from config.attributes, -x db_url=..., env DATABASE_URL, or .env."""
    x_args = context.get_x_argument(as_dictionary=True)
    raw = (
        config.attributes.get("db_url")
        or x_args.get("db_url")
        or os.environ.get("DATABASE_URL")
        or load_settings().database_url
    )
    if not raw:
        raise RuntimeError("DATABASE_URL is not set. Configure it in .env or pass -x db_url=<url>.")
    return normalize_pg_url(raw)


def run_migrations_offline() -> None:
    """Run migrations in offline SQL-emit mode."""
    context.configure(
        url=_resolve_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live PostgreSQL connection."""
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _resolve_database_url()
    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
