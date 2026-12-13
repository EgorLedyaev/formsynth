"""Bootstrap an isolated Windows local-dev SQLite environment for FormSynth.

Strictly isolated to `.local_dev/` (gitignored). Preserves PostgreSQL 16 + Alembic RLS
migrations completely untouched. Zero hardcoded secrets or passwords.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _path_entry in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from app.core.security import hash_password, verify_password  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Tenant, User  # noqa: E402
from app.db.session import create_engine_and_sessionmaker  # noqa: E402
from sqlalchemy import select  # noqa: E402

DEFAULT_TENANT_NAME = "FormSynth Local Lab"
DEFAULT_TENANT_SLUG = "local-lab"
DEFAULT_DEMO_EMAIL = "demo@formsynth.local"
DEFAULT_DEMO_FULL_NAME = "Local Lab Admin"

LOCAL_DEV_NOTICE = (
    "[NOTICE] Local Windows SQLite dev mode active "
    "(COMPUTE_BACKEND=local_cpu, CELERY_TASK_ALWAYS_EAGER=true). "
    "Physical PostgreSQL 16 Row-Level Security (RLS) requires "
    "PostgreSQL 16 + TEST_DATABASE_URL."
)


@dataclass(frozen=True, slots=True)
class LocalDevBootstrapResult:
    """Paths and non-hardcoded runtime configuration created for local SQLite dev mode."""

    base_dir: Path
    db_path: Path
    database_url: str
    storage_dir: Path
    credentials_path: Path
    tenant_slug: str
    email: str


def _load_existing_credentials(credentials_path: Path) -> dict[str, Any]:
    if not credentials_path.is_file():
        return {}
    try:
        parsed = json.loads(credentials_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def _resolve_secret(env_key: str, existing: dict[str, Any], json_key: str, nbytes: int) -> str:
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return env_val
    stored = existing.get(json_key)
    if isinstance(stored, str) and len(stored.strip()) >= 12:
        return stored.strip()
    return secrets.token_urlsafe(nbytes)


async def bootstrap_local_dev(
    base_dir: Path | None = None,
) -> LocalDevBootstrapResult:
    """Create `.local_dev/` SQLite DB, ORM tables, uploads dir, and seeded demo admin."""
    resolved_base = (base_dir if base_dir is not None else (_REPO_ROOT / ".local_dev")).resolve()
    uploads_dir = resolved_base / "uploads"
    resolved_base.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    db_path = resolved_base / "formsynth_dev.sqlite3"
    database_url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    credentials_path = resolved_base / "dev_credentials.json"

    existing_creds = _load_existing_credentials(credentials_path)
    jwt_secret_key = _resolve_secret("JWT_SECRET_KEY", existing_creds, "jwt_secret_key", 48)
    demo_password = _resolve_secret("LOCAL_DEV_DEMO_PASSWORD", existing_creds, "password", 16)

    engine, session_factory = create_engine_and_sessionmaker(database_url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async with session_factory() as session:
            tenant = (
                await session.execute(select(Tenant).where(Tenant.slug == DEFAULT_TENANT_SLUG))
            ).scalar_one_or_none()
            if tenant is None:
                tenant = Tenant(
                    name=DEFAULT_TENANT_NAME,
                    slug=DEFAULT_TENANT_SLUG,
                    plan="enterprise",
                )
                session.add(tenant)
                await session.flush()

            user = (
                await session.execute(
                    select(User).where(
                        User.tenant_id == tenant.id,
                        User.email == DEFAULT_DEMO_EMAIL,
                    )
                )
            ).scalar_one_or_none()
            if user is None:
                user = User(
                    tenant_id=tenant.id,
                    email=DEFAULT_DEMO_EMAIL,
                    full_name=DEFAULT_DEMO_FULL_NAME,
                    role="admin",
                    password_hash=hash_password(demo_password),
                    is_active=True,
                )
                session.add(user)
            else:
                user.role = "admin"
                user.is_active = True
                if not verify_password(demo_password, user.password_hash):
                    user.password_hash = hash_password(demo_password)

            await session.commit()
    finally:
        await engine.dispose()

    credentials_payload: dict[str, str] = {
        "database_url": database_url,
        "storage_dir": str(uploads_dir),
        "jwt_secret_key": jwt_secret_key,
        "compute_backend": "local_cpu",
        "celery_task_always_eager": "true",
        "tenant_name": DEFAULT_TENANT_NAME,
        "tenant_slug": DEFAULT_TENANT_SLUG,
        "email": DEFAULT_DEMO_EMAIL,
        "password": demo_password,
    }
    credentials_path.write_text(
        json.dumps(credentials_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return LocalDevBootstrapResult(
        base_dir=resolved_base,
        db_path=db_path,
        database_url=database_url,
        storage_dir=uploads_dir,
        credentials_path=credentials_path,
        tenant_slug=DEFAULT_TENANT_SLUG,
        email=DEFAULT_DEMO_EMAIL,
    )


def main() -> int:
    """CLI entrypoint for local Windows SQLite dev environment bootstrap."""
    result = asyncio.run(bootstrap_local_dev())
    print(LOCAL_DEV_NOTICE)
    print(f"SQLite DB:        {result.db_path}")
    print(f"Uploads dir:      {result.storage_dir}")
    print(f"Tenant slug:      {result.tenant_slug}")
    print(f"Login email:      {result.email}")
    print(f"Credentials file: {result.credentials_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
