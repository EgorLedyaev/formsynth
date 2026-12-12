"""Password hashing (direct bcrypt) and PyJWT HS256 token management."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import bcrypt
import jwt
from jwt import InvalidTokenError

from app.core.config import Settings, get_settings

UserRole = Literal["admin", "technologist", "viewer"]
TokenType = Literal["access", "refresh"]

VALID_ROLES: frozenset[str] = frozenset({"admin", "technologist", "viewer"})


class AuthenticationError(Exception):
    """Raised when credentials or JWT tokens are missing, malformed, or expired."""


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """Validated JWT claims carrying user identity, tenant scope, and RBAC role."""

    sub: UUID
    tenant_id: UUID
    tenant_slug: str
    role: UserRole
    type: TokenType
    exp: int
    iat: int


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt with an auto-generated salt."""
    if not plain_password:
        raise ValueError("Password must not be empty.")
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        return False


def _create_token(
    *,
    user_id: UUID,
    tenant_id: UUID,
    tenant_slug: str,
    role: UserRole,
    token_type: TokenType,
    expires_delta: timedelta,
    settings: Settings | None = None,
) -> str:
    cfg = settings if settings is not None else get_settings()
    secret_key = cfg.require_jwt_secret_key()
    now = datetime.now(UTC)
    exp = now + expires_delta
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "tenant_id": str(tenant_id),
        "tenant_slug": tenant_slug,
        "role": role,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    encoded: str = jwt.encode(claims, secret_key, algorithm=cfg.jwt_algorithm)
    return encoded


def create_access_token(
    *,
    user_id: UUID,
    tenant_id: UUID,
    tenant_slug: str,
    role: UserRole,
    settings: Settings | None = None,
) -> str:
    """Issue an HS256 JWT access token (default TTL: 30 minutes)."""
    cfg = settings if settings is not None else get_settings()
    return _create_token(
        user_id=user_id,
        tenant_id=tenant_id,
        tenant_slug=tenant_slug,
        role=role,
        token_type="access",
        expires_delta=timedelta(minutes=cfg.jwt_access_token_expire_minutes),
        settings=cfg,
    )


def create_refresh_token(
    *,
    user_id: UUID,
    tenant_id: UUID,
    tenant_slug: str,
    role: UserRole,
    settings: Settings | None = None,
) -> str:
    """Issue an HS256 JWT refresh token (default TTL: 7 days)."""
    cfg = settings if settings is not None else get_settings()
    return _create_token(
        user_id=user_id,
        tenant_id=tenant_id,
        tenant_slug=tenant_slug,
        role=role,
        token_type="refresh",
        expires_delta=timedelta(days=cfg.jwt_refresh_token_expire_days),
        settings=cfg,
    )


def decode_token(
    token: str,
    *,
    expected_type: TokenType,
    settings: Settings | None = None,
) -> TokenPayload:
    """Decode and strictly validate an HS256 JWT token."""
    cfg = settings if settings is not None else get_settings()
    secret_key = cfg.require_jwt_secret_key()
    try:
        raw_claims: dict[str, Any] = jwt.decode(
            token,
            secret_key,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["sub", "tenant_id", "tenant_slug", "role", "type", "exp", "iat"]},
        )
    except InvalidTokenError as exc:
        raise AuthenticationError(f"Invalid or expired token: {exc}") from exc

    token_type = raw_claims.get("type")
    if token_type != expected_type:
        raise AuthenticationError(f"Expected '{expected_type}' token, got '{token_type}'.")

    role_raw = raw_claims.get("role")
    if role_raw not in VALID_ROLES:
        raise AuthenticationError(f"Invalid role claim: {role_raw!r}.")

    try:
        sub_uuid = UUID(str(raw_claims["sub"]))
        tenant_uuid = UUID(str(raw_claims["tenant_id"]))
        exp_int = int(raw_claims["exp"])
        iat_int = int(raw_claims["iat"])
    except (ValueError, TypeError) as exc:
        raise AuthenticationError("Malformed identity claims in token.") from exc

    tenant_slug = str(raw_claims.get("tenant_slug", "")).strip()
    if not tenant_slug:
        raise AuthenticationError("Missing tenant_slug claim in token.")

    return TokenPayload(
        sub=sub_uuid,
        tenant_id=tenant_uuid,
        tenant_slug=tenant_slug,
        role=role_raw,
        type=expected_type,
        exp=exp_int,
        iat=iat_int,
    )
