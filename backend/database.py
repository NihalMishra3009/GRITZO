"""PostgreSQL SQLAlchemy 2.0 engine, connection pool, and session management."""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator
from contextlib import contextmanager

from fastapi import Request
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.settings import BackendSettings

logger = logging.getLogger(__name__)


def normalize_pg_url(url: str) -> str:
    """Ensure SQLAlchemy uses the Psycopg 3 driver dialect."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    return url


def build_engine(
    database_url: str,
    *,
    pool_size: int = 5,
    max_overflow: int = 5,
    pool_timeout: int = 10,
) -> Engine:
    """Create a pooled SQLAlchemy 2.0 engine with pre-ping health checking."""
    return create_engine(
        normalize_pg_url(database_url),
        pool_pre_ping=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        future=True,
    )


class DatabaseManager:
    """Owns the PostgreSQL engine pool and request-scoped session lifecycle."""

    def __init__(
        self,
        settings: BackendSettings,
        *,
        engine: Engine | None = None,
    ) -> None:
        self.settings = settings
        self.engine: Engine | None = engine
        self._session_factory: sessionmaker[Session] | None = None
        if self.engine is not None:
            self._session_factory = sessionmaker(
                bind=self.engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
            )
        elif settings.database_url:
            try:
                self.engine = build_engine(
                    settings.database_url,
                    pool_size=settings.db_pool_size,
                    max_overflow=settings.db_max_overflow,
                    pool_timeout=settings.db_pool_timeout,
                )
                self._session_factory = sessionmaker(
                    bind=self.engine,
                    autoflush=False,
                    autocommit=False,
                    expire_on_commit=False,
                )
            except Exception as exc:
                logger.error("Failed to configure PostgreSQL engine: %s", type(exc).__name__)
                self.engine = None
                self._session_factory = None

    @property
    def is_configured(self) -> bool:
        return self._session_factory is not None

    def check_connectivity(self) -> tuple[bool, str | None]:
        """Run lightweight ``SELECT 1`` check without exposing credentials."""
        if self.engine is None:
            return False, "DATABASE_URL is not configured."
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: PostgreSQL connectivity check failed."

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session with automatic rollback."""
        if self._session_factory is None:
            raise RuntimeError("PostgreSQL database is not configured.")
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Close pooled connections cleanly on shutdown."""
        if self.engine is not None:
            self.engine.dispose()


def get_db_session(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a request-scoped transactional session."""
    db: DatabaseManager = request.app.state.db
    with db.session_scope() as session:
        yield session
