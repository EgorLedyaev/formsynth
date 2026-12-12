"""FastAPI authentication, RBAC, and tenant-scoped RLS session dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import AuthenticationError, UserRole, decode_token
from app.db.rls import set_tenant_context
from app.db.session import get_db_session

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True, slots=True)
class CurrentUser:
    """Authenticated principal extracted strictly from a validated JWT access token."""

    id: UUID
    tenant_id: UUID
    tenant_slug: str
    role: UserRole


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> CurrentUser:
    """Decode and validate Bearer JWT access token; never trusts external tenant headers."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_token(credentials.credentials, expected_type="access")
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return CurrentUser(
        id=payload.sub,
        tenant_id=payload.tenant_id,
        tenant_slug=payload.tenant_slug,
        role=payload.role,
    )


def require_roles(*allowed_roles: UserRole) -> Callable[[CurrentUser], CurrentUser]:
    """Dependency enforcing RBAC role membership (admin, technologist, viewer)."""
    allowed = frozenset(allowed_roles)

    def _checker(
        current_user: Annotated[CurrentUser, Depends(get_current_user)],
    ) -> CurrentUser:
        if current_user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Role '{current_user.role}' is not permitted for this operation. "
                    f"Required: {', '.join(sorted(allowed))}."
                ),
            )
        return current_user

    return _checker


async def get_tenant_db_session(
    current_user: Annotated[CurrentUser, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession with PostgreSQL RLS tenant context bound to JWT tenant_id."""
    try:
        await set_tenant_context(session, current_user.tenant_id)
        yield session
        if session.in_transaction():
            await session.commit()
    except Exception:
        if session.in_transaction():
            await session.rollback()
        raise


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
CurrentUserDep = Annotated[CurrentUser, Depends(get_current_user)]
TenantSessionDep = Annotated[AsyncSession, Depends(get_tenant_db_session)]
WriteUserDep = Annotated[CurrentUser, Depends(require_roles("admin", "technologist"))]
AdminUserDep = Annotated[CurrentUser, Depends(require_roles("admin"))]
