"""Async SQLAlchemy 2.0 engine, session factory, and tenant-scoped session helpers."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.db.rls import set_tenant_context

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_database_url() -> str:
    """Return configured async DATABASE_URL from environment or .env settings."""
    database_url = (
        os.environ.get("DATABASE_URL", "").strip()
        or get_settings().database_url.strip()
    )
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not set. "
            "Configure it via .env (see .env.example)."
        )
    return database_url


def create_engine_and_sessionmaker(
    database_url: str,
    *,
    echo: bool = False,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create a SQLAlchemy 2.0 async engine and bound session factory."""
    engine = create_async_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
    )
    if database_url.startswith("sqlite"):

        @event.listens_for(engine.sync_engine, "connect")
        def _configure_sqlite_pragmas(
            dbapi_connection: Any,
            _connection_record: Any,
        ) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        autoflush=False,
        expire_on_commit=False,
    )
    return engine, session_factory


def init_db(
    database_url: str | None = None,
    *,
    echo: bool = False,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Initialize module-level default engine and sessionmaker."""
    global _engine, _session_factory
    resolved_url = database_url if database_url is not None else get_database_url()
    _engine, _session_factory = create_engine_and_sessionmaker(resolved_url, echo=echo)
    return _engine, _session_factory


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the initialized session factory, creating it lazily on first use."""
    global _session_factory
    if _session_factory is None:
        _, _session_factory = init_db()
    return _session_factory


async def dispose_db() -> None:
    """Dispose the module-level engine and reset cached globals."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async database session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@asynccontextmanager
async def get_tenant_session(
    tenant_id: UUID,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> AsyncIterator[AsyncSession]:
    """Open a transaction-scoped AsyncSession with PostgreSQL RLS tenant context set."""
    factory = session_factory if session_factory is not None else get_session_factory()
    async with factory() as session:
        try:
            await set_tenant_context(session, tenant_id)
            yield session
            if session.in_transaction():
                await session.commit()
        except Exception:
            if session.in_transaction():
                await session.rollback()
            raise
