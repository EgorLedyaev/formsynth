"""Shared pytest fixtures for async FastAPI + SQLAlchemy + Celery eager tests."""

from __future__ import annotations

import os
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.models import Tenant, User
from app.db.session import dispose_db, get_session_factory, init_db
from app.main import create_app
from app.workers.celery_app import celery_app


@contextmanager
def temporary_env(updates: dict[str, str]) -> Iterator[None]:
    """Temporarily set environment variables and restore original state on exit."""
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


@dataclass(frozen=True, slots=True)
class SeededTestEnv:
    """Seeded multi-tenant identities and test passwords for API/ETL tests."""

    tenant_a_id: UUID
    tenant_a_slug: str
    tenant_b_id: UUID
    tenant_b_slug: str
    admin_a_email: str
    tech_a_email: str
    viewer_a_email: str
    tech_b_email: str
    password: str
    db_url: str
    storage_dir: Path


@pytest_asyncio.fixture
async def test_env(
    tmp_path: Path,
) -> AsyncIterator[tuple[AsyncClient, SeededTestEnv]]:
    """Provision an isolated SQLite DB, local storage dir, eager Celery, and seeded users."""
    db_file = tmp_path / "formsynth_test.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    storage_dir = tmp_path / "uploads"
    storage_dir.mkdir(parents=True, exist_ok=True)
    ephemeral_jwt_secret = secrets.token_urlsafe(48)

    with temporary_env(
        {
            "DATABASE_URL": db_url,
            "STORAGE_DIR": str(storage_dir),
            "JWT_SECRET_KEY": ephemeral_jwt_secret,
            "JWT_ALGORITHM": "HS256",
            "CELERY_TASK_ALWAYS_EAGER": "true",
            "COMPUTE_BACKEND": "local_cpu",
        }
    ):
        get_settings.cache_clear()
        celery_app.conf.task_always_eager = True
        celery_app.conf.task_eager_propagates = True

        await dispose_db()
        engine, session_factory = init_db(db_url)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        password = f"TestPass-{secrets.token_hex(6)}!"
        pw_hash = hash_password(password)

        async with session_factory() as session:
            tenant_a = Tenant(name="Polymer Lab Alpha", slug="alpha-lab", plan="enterprise")
            tenant_b = Tenant(name="Polymer Lab Beta", slug="beta-lab", plan="saas_pro")
            session.add_all([tenant_a, tenant_b])
            await session.flush()

            admin_a = User(
                tenant_id=tenant_a.id,
                email="admin@alpha.local",
                full_name="Alpha Admin",
                role="admin",
                password_hash=pw_hash,
                is_active=True,
            )
            tech_a = User(
                tenant_id=tenant_a.id,
                email="tech@alpha.local",
                full_name="Alpha Technologist",
                role="technologist",
                password_hash=pw_hash,
                is_active=True,
            )
            viewer_a = User(
                tenant_id=tenant_a.id,
                email="viewer@alpha.local",
                full_name="Alpha Viewer",
                role="viewer",
                password_hash=pw_hash,
                is_active=True,
            )
            tech_b = User(
                tenant_id=tenant_b.id,
                email="tech@beta.local",
                full_name="Beta Technologist",
                role="technologist",
                password_hash=pw_hash,
                is_active=True,
            )
            session.add_all([admin_a, tech_a, viewer_a, tech_b])
            await session.commit()

            env = SeededTestEnv(
                tenant_a_id=tenant_a.id,
                tenant_a_slug=tenant_a.slug,
                tenant_b_id=tenant_b.id,
                tenant_b_slug=tenant_b.slug,
                admin_a_email=admin_a.email,
                tech_a_email=tech_a.email,
                viewer_a_email=viewer_a.email,
                tech_b_email=tech_b.email,
                password=password,
                db_url=db_url,
                storage_dir=storage_dir,
            )

        app = create_app()
        transport = ASGITransport(app=app)
        try:
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                yield client, env
        finally:
            await dispose_db()
            get_settings.cache_clear()


async def login_headers(
    client: AsyncClient,
    *,
    email: str,
    password: str,
    tenant_slug: str | None = None,
) -> dict[str, str]:
    """Authenticate via POST /api/v1/auth/login and return Authorization header dict."""
    resp = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password, "tenant_slug": tenant_slug},
    )
    assert resp.status_code == 200, f"Login failed ({resp.status_code}): {resp.text}"
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


async def get_test_session() -> AsyncSession:
    """Open a fresh AsyncSession bound to the current test DB."""
    factory = get_session_factory()
    return factory()
