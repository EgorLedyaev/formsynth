"""Authentication endpoints: login (via PG16 auth_lookup_user), token refresh, and /me."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUserDep, DbSessionDep, TenantSessionDep
from app.api.schemas import (
    LoginRequest,
    LoginResponse,
    RefreshRequest,
    RefreshResponse,
    UserOut,
)
from app.core.security import (
    AuthenticationError,
    UserRole,
    create_access_token,
    create_refresh_token,
    decode_token,
    verify_password,
)
from app.db.models import Tenant, User
from app.db.rls import set_tenant_context

router = APIRouter(prefix="/auth", tags=["auth"])


@dataclass(frozen=True, slots=True)
class _AuthLookupRow:
    user_id: UUID
    tenant_id: UUID
    tenant_slug: str
    email: str
    full_name: str
    role: UserRole
    password_hash: str
    is_active: bool


async def _lookup_user_for_login(
    session: AsyncSession,
    *,
    email: str,
    tenant_slug: str | None,
) -> list[_AuthLookupRow]:
    """Lookup user via SECURITY DEFINER auth_lookup_user() on PG16 or JOIN on SQLite."""
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        result = await session.execute(
            text(
                "SELECT user_id, tenant_id, tenant_slug, email, full_name, role, "
                "password_hash, is_active FROM auth_lookup_user(:email, :tenant_slug)"
            ),
            {"email": email, "tenant_slug": tenant_slug},
        )
        rows = result.mappings().all()
        return [
            _AuthLookupRow(
                user_id=(
                    row["user_id"]
                    if isinstance(row["user_id"], UUID)
                    else UUID(str(row["user_id"]))
                ),
                tenant_id=(
                    row["tenant_id"]
                    if isinstance(row["tenant_id"], UUID)
                    else UUID(str(row["tenant_id"]))
                ),
                tenant_slug=str(row["tenant_slug"]),
                email=str(row["email"]),
                full_name=str(row["full_name"]),
                role=cast(UserRole, str(row["role"])),
                password_hash=str(row["password_hash"]),
                is_active=bool(row["is_active"]),
            )
            for row in rows
        ]

    # SQLite fallback for local unit tests
    stmt = (
        select(
            User.id.label("user_id"),
            User.tenant_id,
            Tenant.slug.label("tenant_slug"),
            User.email,
            User.full_name,
            User.role,
            User.password_hash,
            User.is_active,
        )
        .join(Tenant, Tenant.id == User.tenant_id)
        .where(func.lower(User.email) == email.lower())
    )
    if tenant_slug is not None:
        stmt = stmt.where(Tenant.slug == tenant_slug)

    result = await session.execute(stmt)
    return [
        _AuthLookupRow(
            user_id=row.user_id,
            tenant_id=row.tenant_id,
            tenant_slug=row.tenant_slug,
            email=row.email,
            full_name=row.full_name,
            role=cast(UserRole, row.role),
            password_hash=row.password_hash,
            is_active=row.is_active,
        )
        for row in result.all()
    ]


@router.post("/login", response_model=LoginResponse)
async def login(
    payload: LoginRequest,
    session: DbSessionDep,
) -> LoginResponse:
    """Authenticate user with email/password and issue HS256 access & refresh tokens."""
    slug = payload.tenant_slug.strip() if payload.tenant_slug else None
    matches = await _lookup_user_for_login(
        session,
        email=payload.email.strip(),
        tenant_slug=slug,
    )

    if len(matches) > 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Multiple tenants match this email; please specify tenant_slug.",
        )

    if not matches:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    user_row = matches[0]
    if not user_row.is_active or not verify_password(payload.password, user_row.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    access_token = create_access_token(
        user_id=user_row.user_id,
        tenant_id=user_row.tenant_id,
        tenant_slug=user_row.tenant_slug,
        role=user_row.role,
    )
    refresh_token = create_refresh_token(
        user_id=user_row.user_id,
        tenant_id=user_row.tenant_id,
        tenant_slug=user_row.tenant_slug,
        role=user_row.role,
    )

    return LoginResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        user=UserOut(
            id=user_row.user_id,
            tenant_id=user_row.tenant_id,
            tenant_slug=user_row.tenant_slug,
            email=user_row.email,
            full_name=user_row.full_name,
            role=user_row.role,
            is_active=user_row.is_active,
        ),
    )


@router.post("/refresh", response_model=RefreshResponse)
async def refresh_tokens(
    payload: RefreshRequest,
    session: DbSessionDep,
) -> RefreshResponse:
    """Validate a refresh token and rotate access/refresh tokens under tenant RLS."""
    try:
        claims = decode_token(payload.refresh_token, expected_type="refresh")
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    await set_tenant_context(session, claims.tenant_id)
    user = (
        await session.execute(
            select(User).where(
                User.id == claims.sub,
                User.tenant_id == claims.tenant_id,
            )
        )
    ).scalar_one_or_none()

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or no longer exists.",
        )

    role = cast(UserRole, user.role)
    new_access = create_access_token(
        user_id=user.id,
        tenant_id=user.tenant_id,
        tenant_slug=claims.tenant_slug,
        role=role,
    )
    new_refresh = create_refresh_token(
        user_id=user.id,
        tenant_id=user.tenant_id,
        tenant_slug=claims.tenant_slug,
        role=role,
    )
    return RefreshResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        token_type="bearer",
    )


@router.get("/me", response_model=UserOut)
async def get_me(
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> UserOut:
    """Return the authenticated user's profile within their tenant scope."""
    user = (
        await session.execute(
            select(User).where(
                User.id == current_user.id,
                User.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user not found.",
        )
    return UserOut(
        id=user.id,
        tenant_id=user.tenant_id,
        tenant_slug=current_user.tenant_slug,
        email=user.email,
        full_name=user.full_name,
        role=cast(UserRole, user.role),
        is_active=user.is_active,
    )
