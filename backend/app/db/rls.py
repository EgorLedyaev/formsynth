"""PostgreSQL 16 Row-Level Security (RLS) tenant context helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import text

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

TENANT_SETTING_KEY: str = "app.current_tenant_id"
TENANTS_TABLE: str = "tenants"

RLS_TABLES: tuple[str, ...] = (
    "users",
    "projects",
    "ingredients",
    "ingredient_synonyms",
    "forbidden_ingredient_pairs",
    "ingredient_group_constraints",
    "ingredient_ratio_constraints",
    "target_specs",
    "process_param_definitions",
    "etl_uploads",
    "experiment_batches",
    "batch_ingredients",
    "batch_process_params",
    "batch_properties",
    "synonym_audit_logs",
    "molecules",
    "background_jobs",
    "retrotest_runs",
    "optimization_runs",
    "optimization_candidates",
    "molecular_runs",
    "molecular_candidates",
)

ALL_RLS_TABLES: tuple[str, ...] = (TENANTS_TABLE, *RLS_TABLES)


async def set_tenant_context(session: AsyncSession, tenant_id: UUID) -> None:
    """Bind transaction-local tenant context for PostgreSQL RLS enforcement.

    Uses ``set_config('app.current_tenant_id', :tid, true)`` which is equivalent
    to ``SET LOCAL`` and automatically clears at transaction end. No-ops cleanly
    on non-PostgreSQL dialects (e.g. SQLite in-memory unit tests).
    """
    bind = session.get_bind()
    if bind.dialect.name != "postgresql":
        return
    await session.execute(
        text("SELECT set_config('app.current_tenant_id', :tid, true)"),
        {"tid": str(tenant_id)},
    )


async def clear_tenant_context(session: AsyncSession) -> None:
    """Reset transaction-local tenant context on PostgreSQL sessions."""
    bind = session.get_bind()
    if bind.dialect.name != "postgresql":
        return
    await session.execute(
        text("SELECT set_config('app.current_tenant_id', '', true)"),
    )
