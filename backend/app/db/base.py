"""SQLAlchemy 2.0 declarative base and dialect-safe column types."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, MetaData
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator, TypeEngine

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


JSONBType: TypeEngine[Any] = JSON().with_variant(JSONB(), "postgresql")


class UUIDArrayType(TypeDecorator[list[UUID] | None]):
    """Native PostgreSQL UUID[] column with transparent JSON fallback for SQLite tests."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_ARRAY(PG_UUID(as_uuid=True)))
        return dialect.type_descriptor(JSON())

    def process_bind_param(
        self,
        value: list[UUID] | None,
        dialect: Dialect,
    ) -> list[UUID] | list[str] | None:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return [item if isinstance(item, UUID) else UUID(str(item)) for item in value]
        return [str(item) for item in value]

    def process_result_value(
        self,
        value: list[Any] | None,
        dialect: Dialect,
    ) -> list[UUID] | None:
        if value is None:
            return None
        return [item if isinstance(item, UUID) else UUID(str(item)) for item in value]


class Base(DeclarativeBase):
    """Declarative base shared by all FormSynth ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
