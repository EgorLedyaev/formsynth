"""Add ingredient_ratio_constraints table and PostgreSQL 16 RLS policy (Package V).

Revision ID: 0005_ratio_constraints
Revises: 0004_molecular_design
Create Date: 2026-12-15 22:50:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_ratio_constraints"
down_revision: str | None = "0004_molecular_design"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ingredient_ratio_constraints",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("numerator_ingredient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("denominator_ingredient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("min_ratio", sa.Float(), nullable=True),
        sa.Column("max_ratio", sa.Float(), nullable=True),
        sa.CheckConstraint(
            "numerator_ingredient_id != denominator_ingredient_id",
            name="ck_ratio_constraints_distinct_ingredients",
        ),
        sa.CheckConstraint(
            "min_ratio IS NULL OR min_ratio >= 0",
            name="ck_ratio_constraints_min_non_neg",
        ),
        sa.CheckConstraint(
            "max_ratio IS NULL OR max_ratio >= 0",
            name="ck_ratio_constraints_max_non_neg",
        ),
        sa.CheckConstraint(
            "min_ratio IS NULL OR max_ratio IS NULL OR min_ratio <= max_ratio",
            name="ck_ratio_constraints_bounds_ordered",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_ratio_constraints_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_ratio_constraints_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["numerator_ingredient_id"],
            ["ingredients.id"],
            name="fk_ratio_constraints_num_ing_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["denominator_ingredient_id"],
            ["ingredients.id"],
            name="fk_ratio_constraints_den_ing_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingredient_ratio_constraints"),
    )
    op.create_index(
        "ix_ratio_constraints_tenant_project",
        "ingredient_ratio_constraints",
        ["tenant_id", "project_id"],
    )
    op.create_index(
        "ix_ratio_constraints_project_id",
        "ingredient_ratio_constraints",
        ["project_id"],
    )

    table_name = "ingredient_ratio_constraints"
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table_name} TO formsynth_app;")
    op.execute(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;")
    op.execute(f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY;")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_{table_name} ON {table_name}
            FOR ALL
            TO formsynth_app
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
            );
        """
    )


def downgrade() -> None:
    table_name = "ingredient_ratio_constraints"
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table_name} ON {table_name};")
    op.execute(f"ALTER TABLE {table_name} NO FORCE ROW LEVEL SECURITY;")
    op.execute(f"ALTER TABLE {table_name} DISABLE ROW LEVEL SECURITY;")
    op.drop_table(table_name)
