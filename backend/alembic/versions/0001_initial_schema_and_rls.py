"""Initial FormSynth multi-tenant schema, updated_at triggers, auth lookup, and RLS.

Revision ID: 0001_initial_schema_and_rls
Revises:
Create Date: 2026-12-12 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema_and_rls"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RLS_BUSINESS_TABLES: tuple[str, ...] = (
    "users",
    "projects",
    "ingredients",
    "ingredient_synonyms",
    "forbidden_ingredient_pairs",
    "ingredient_group_constraints",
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
)

UPDATED_AT_TABLES: tuple[str, ...] = (
    "projects",
    "ingredients",
    "experiment_batches",
    "background_jobs",
)


def upgrade() -> None:
    # 1. tenants
    op.create_table(
        "tenants",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("slug", sa.String(length=120), nullable=False),
        sa.Column(
            "plan",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'saas_pro'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_tenants"),
        sa.UniqueConstraint("slug", name="uq_tenants_slug"),
    )
    op.create_index("ix_tenants_slug", "tenants", ["slug"], unique=True)

    # 2. users
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "role IN ('admin', 'technologist', 'viewer')",
            name="ck_users_role_valid",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_users_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
    )
    op.create_index("ix_users_tenant_id", "users", ["tenant_id"])
    op.execute(
        "CREATE UNIQUE INDEX uq_users_tenant_email_lower ON users (tenant_id, lower(email))"
    )

    # 3. projects
    op.create_table(
        "projects",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("vertical", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "mass_balance_epsilon",
            sa.Numeric(precision=5, scale=2),
            nullable=False,
            server_default=sa.text("0.50"),
        ),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_projects_created_by_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_projects_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_projects"),
    )
    op.create_index("ix_projects_tenant_id", "projects", ["tenant_id"])
    op.create_index("ix_projects_created_by", "projects", ["created_by"])

    # 4. ingredients
    op.create_table(
        "ingredients",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canonical_code", sa.String(length=128), nullable=False),
        sa.Column("canonical_name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=True),
        sa.Column(
            "price_rub_per_kg",
            sa.Numeric(precision=12, scale=2),
            nullable=False,
            server_default=sa.text("0.00"),
        ),
        sa.Column(
            "min_pct",
            sa.Numeric(precision=6, scale=3),
            nullable=False,
            server_default=sa.text("0.000"),
        ),
        sa.Column(
            "max_pct",
            sa.Numeric(precision=6, scale=3),
            nullable=False,
            server_default=sa.text("100.000"),
        ),
        sa.Column(
            "is_import_replaced",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "min_pct >= 0 AND max_pct <= 100 AND min_pct <= max_pct",
            name="ck_ingredients_pct_bounds",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_ingredients_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_ingredients_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingredients"),
        sa.UniqueConstraint(
            "tenant_id",
            "project_id",
            "canonical_code",
            name="uq_ingredients_tenant_project_code",
        ),
    )
    op.create_index("ix_ingredients_tenant_project", "ingredients", ["tenant_id", "project_id"])
    op.create_index("ix_ingredients_project_id", "ingredients", ["project_id"])

    # 5. ingredient_synonyms
    op.create_table(
        "ingredient_synonyms",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ingredient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("synonym_text", sa.String(length=255), nullable=False),
        sa.Column("normalized_text", sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(
            ["ingredient_id"],
            ["ingredients.id"],
            name="fk_ingredient_synonyms_ingredient_id_ingredients",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_ingredient_synonyms_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_ingredient_synonyms_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingredient_synonyms"),
        sa.UniqueConstraint(
            "tenant_id",
            "project_id",
            "normalized_text",
            name="uq_ingredient_synonyms_tenant_project_norm",
        ),
    )
    op.create_index(
        "ix_ingredient_synonyms_tenant_project",
        "ingredient_synonyms",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_ingredient_synonyms_project_id", "ingredient_synonyms", ["project_id"])
    op.create_index(
        "ix_ingredient_synonyms_ingredient_id",
        "ingredient_synonyms",
        ["ingredient_id"],
    )

    # 6. forbidden_ingredient_pairs
    op.create_table(
        "forbidden_ingredient_pairs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ingredient_a_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ingredient_b_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "ingredient_a_id < ingredient_b_id",
            name="ck_forbidden_ingredient_pairs_ordered_pair",
        ),
        sa.ForeignKeyConstraint(
            ["ingredient_a_id"],
            ["ingredients.id"],
            name="fk_forbidden_ingredient_pairs_ingredient_a_id_ingredients",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ingredient_b_id"],
            ["ingredients.id"],
            name="fk_forbidden_ingredient_pairs_ingredient_b_id_ingredients",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_forbidden_ingredient_pairs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_forbidden_ingredient_pairs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_forbidden_ingredient_pairs"),
        sa.UniqueConstraint(
            "tenant_id",
            "project_id",
            "ingredient_a_id",
            "ingredient_b_id",
            name="uq_forbidden_pairs_tenant_project_ab",
        ),
    )
    op.create_index(
        "ix_forbidden_pairs_tenant_project",
        "forbidden_ingredient_pairs",
        ["tenant_id", "project_id"],
    )
    op.create_index(
        "ix_forbidden_pairs_project_id",
        "forbidden_ingredient_pairs",
        ["project_id"],
    )
    op.create_index(
        "ix_forbidden_pairs_ingredient_a_id",
        "forbidden_ingredient_pairs",
        ["ingredient_a_id"],
    )
    op.create_index(
        "ix_forbidden_pairs_ingredient_b_id",
        "forbidden_ingredient_pairs",
        ["ingredient_b_id"],
    )

    # 7. ingredient_group_constraints
    op.create_table(
        "ingredient_group_constraints",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=True),
        sa.Column(
            "ingredient_ids",
            postgresql.ARRAY(postgresql.UUID(as_uuid=True)),
            nullable=True,
        ),
        sa.Column(
            "min_sum_pct",
            sa.Numeric(precision=6, scale=3),
            nullable=False,
            server_default=sa.text("0.000"),
        ),
        sa.Column(
            "max_sum_pct",
            sa.Numeric(precision=6, scale=3),
            nullable=False,
            server_default=sa.text("100.000"),
        ),
        sa.CheckConstraint(
            "min_sum_pct >= 0 AND max_sum_pct <= 100 AND min_sum_pct <= max_sum_pct",
            name="ck_ingredient_group_constraints_sum_pct_bounds",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_ingredient_group_constraints_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_ingredient_group_constraints_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingredient_group_constraints"),
    )
    op.create_index(
        "ix_group_constraints_tenant_project",
        "ingredient_group_constraints",
        ["tenant_id", "project_id"],
    )
    op.create_index(
        "ix_group_constraints_project_id",
        "ingredient_group_constraints",
        ["project_id"],
    )

    # 8. target_specs
    op.create_table(
        "target_specs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("property_name", sa.String(length=255), nullable=False),
        sa.Column("unit", sa.String(length=64), nullable=True),
        sa.Column("min_limit", sa.Float(), nullable=True),
        sa.Column("max_limit", sa.Float(), nullable=True),
        sa.Column("direction", sa.String(length=32), nullable=False),
        sa.Column(
            "is_cost_target",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.CheckConstraint(
            "direction IN ('maximize', 'minimize', 'target_range')",
            name="ck_target_specs_direction_valid",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_target_specs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_target_specs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_target_specs"),
        sa.UniqueConstraint(
            "tenant_id",
            "project_id",
            "property_name",
            name="uq_target_specs_tenant_project_prop",
        ),
    )
    op.create_index("ix_target_specs_tenant_project", "target_specs", ["tenant_id", "project_id"])
    op.create_index("ix_target_specs_project_id", "target_specs", ["project_id"])

    # 9. process_param_definitions
    op.create_table(
        "process_param_definitions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("unit", sa.String(length=64), nullable=True),
        sa.Column("min_value", sa.Float(), nullable=True),
        sa.Column("max_value", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_process_param_definitions_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_process_param_definitions_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_process_param_definitions"),
        sa.UniqueConstraint(
            "tenant_id",
            "project_id",
            "name",
            name="uq_process_param_defs_tenant_project_name",
        ),
    )
    op.create_index(
        "ix_process_param_defs_tenant_project",
        "process_param_definitions",
        ["tenant_id", "project_id"],
    )
    op.create_index(
        "ix_process_param_defs_project_id",
        "process_param_definitions",
        ["project_id"],
    )

    # 10. etl_uploads
    op.create_table(
        "etl_uploads",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("filename", sa.String(length=512), nullable=False),
        sa.Column("file_format", sa.String(length=16), nullable=False),
        sa.Column("storage_path", sa.String(length=1024), nullable=False),
        sa.Column("selected_sheet", sa.String(length=255), nullable=True),
        sa.Column("header_row_index", sa.Integer(), nullable=True),
        sa.Column("column_mapping_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "status",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'UPLOADED'"),
        ),
        sa.Column("summary_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("uploaded_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "file_format IN ('xlsx', 'csv', 'pdf')",
            name="ck_etl_uploads_file_format_valid",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_etl_uploads_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_etl_uploads_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["uploaded_by"],
            ["users.id"],
            name="fk_etl_uploads_uploaded_by_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_etl_uploads"),
    )
    op.create_index("ix_etl_uploads_tenant_project", "etl_uploads", ["tenant_id", "project_id"])
    op.create_index("ix_etl_uploads_project_id", "etl_uploads", ["project_id"])
    op.create_index("ix_etl_uploads_uploaded_by", "etl_uploads", ["uploaded_by"])

    # 11. experiment_batches
    op.create_table(
        "experiment_batches",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("upload_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("batch_code", sa.String(length=255), nullable=False),
        sa.Column("experiment_date", sa.Date(), nullable=True),
        sa.Column("mass_sum_pct", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column(
            "mass_balance_error",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "mass_normalized",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "outlier_suspect",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("outlier_details_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("passed_spec", sa.Boolean(), nullable=True),
        sa.Column(
            "excluded_from_training",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("cost_per_ton_rub", sa.Numeric(precision=14, scale=2), nullable=True),
        sa.Column("technologist_note", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_experiment_batches_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_experiment_batches_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["upload_id"],
            ["etl_uploads.id"],
            name="fk_experiment_batches_upload_id_etl_uploads",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_experiment_batches"),
    )
    op.create_index(
        "ix_experiment_batches_tenant_project",
        "experiment_batches",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_experiment_batches_project_id", "experiment_batches", ["project_id"])
    op.create_index("ix_experiment_batches_upload_id", "experiment_batches", ["upload_id"])

    # 12. batch_ingredients
    op.create_table(
        "batch_ingredients",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ingredient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("raw_share_pct", sa.Numeric(precision=8, scale=4), nullable=False),
        sa.Column("effective_share_pct", sa.Numeric(precision=8, scale=4), nullable=False),
        sa.Column(
            "out_of_bounds_flag",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("raw_column_name", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "raw_share_pct >= 0 AND effective_share_pct >= 0",
            name="ck_batch_ingredients_shares_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["batch_id"],
            ["experiment_batches.id"],
            name="fk_batch_ingredients_batch_id_experiment_batches",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ingredient_id"],
            ["ingredients.id"],
            name="fk_batch_ingredients_ingredient_id_ingredients",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_batch_ingredients_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_batch_ingredients"),
    )
    op.create_index(
        "ix_batch_ingredients_tenant_batch",
        "batch_ingredients",
        ["tenant_id", "batch_id"],
    )
    op.create_index("ix_batch_ingredients_batch_id", "batch_ingredients", ["batch_id"])
    op.create_index("ix_batch_ingredients_ingredient_id", "batch_ingredients", ["ingredient_id"])

    # 13. batch_process_params
    op.create_table(
        "batch_process_params",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("param_def_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("raw_value", sa.Text(), nullable=True),
        sa.Column(
            "is_missing",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.ForeignKeyConstraint(
            ["batch_id"],
            ["experiment_batches.id"],
            name="fk_batch_process_params_batch_id_experiment_batches",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["param_def_id"],
            ["process_param_definitions.id"],
            name="fk_batch_process_params_param_def_id_process_param_definitions",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_batch_process_params_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_batch_process_params"),
    )
    op.create_index(
        "ix_batch_process_params_tenant_batch",
        "batch_process_params",
        ["tenant_id", "batch_id"],
    )
    op.create_index("ix_batch_process_params_batch_id", "batch_process_params", ["batch_id"])
    op.create_index(
        "ix_batch_process_params_param_def_id",
        "batch_process_params",
        ["param_def_id"],
    )

    # 14. batch_properties
    op.create_table(
        "batch_properties",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("target_spec_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("property_name", sa.String(length=255), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("raw_value", sa.Text(), nullable=True),
        sa.Column(
            "is_missing",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("censored_flag", sa.Text(), nullable=True),
        sa.Column("censored_limit", sa.Float(), nullable=True),
        sa.Column(
            "outlier_suspect",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("modified_z_score", sa.Float(), nullable=True),
        sa.CheckConstraint(
            "censored_flag IS NULL OR censored_flag IN ('lt', 'gt')",
            name="ck_batch_properties_censored_flag_valid",
        ),
        sa.ForeignKeyConstraint(
            ["batch_id"],
            ["experiment_batches.id"],
            name="fk_batch_properties_batch_id_experiment_batches",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["target_spec_id"],
            ["target_specs.id"],
            name="fk_batch_properties_target_spec_id_target_specs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_batch_properties_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_batch_properties"),
    )
    op.create_index(
        "ix_batch_properties_tenant_batch",
        "batch_properties",
        ["tenant_id", "batch_id"],
    )
    op.create_index("ix_batch_properties_batch_id", "batch_properties", ["batch_id"])
    op.create_index(
        "ix_batch_properties_target_spec_id",
        "batch_properties",
        ["target_spec_id"],
    )

    # 15. synonym_audit_logs
    op.create_table(
        "synonym_audit_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("upload_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("raw_name", sa.String(length=255), nullable=False),
        sa.Column("canonical_ingredient_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("match_method", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "match_method IN ('exact', 'normalized', 'token_fuzzy', 'manual')",
            name="ck_synonym_audit_logs_match_method_valid",
        ),
        sa.ForeignKeyConstraint(
            ["canonical_ingredient_id"],
            ["ingredients.id"],
            name="fk_synonym_audit_logs_canonical_ingredient_id_ingredients",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_synonym_audit_logs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_synonym_audit_logs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["upload_id"],
            ["etl_uploads.id"],
            name="fk_synonym_audit_logs_upload_id_etl_uploads",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_synonym_audit_logs"),
    )
    op.create_index(
        "ix_synonym_audit_logs_tenant_project",
        "synonym_audit_logs",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_synonym_audit_logs_project_id", "synonym_audit_logs", ["project_id"])
    op.create_index("ix_synonym_audit_logs_upload_id", "synonym_audit_logs", ["upload_id"])
    op.create_index(
        "ix_synonym_audit_logs_canonical_ingredient_id",
        "synonym_audit_logs",
        ["canonical_ingredient_id"],
    )

    # 16. molecules
    op.create_table(
        "molecules",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=True),
        sa.Column("raw_smiles", sa.Text(), nullable=False),
        sa.Column("canonical_smiles", sa.Text(), nullable=False),
        sa.Column("inchikey", sa.String(length=64), nullable=False),
        sa.Column("properties_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("is_solved", sa.Boolean(), nullable=True),
        sa.Column("synthesis_steps", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_molecules_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_molecules_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_molecules"),
    )
    op.create_index("ix_molecules_tenant_project", "molecules", ["tenant_id", "project_id"])
    op.create_index("ix_molecules_project_id", "molecules", ["project_id"])
    op.create_index("ix_molecules_tenant_inchikey", "molecules", ["tenant_id", "inchikey"])

    # 17. background_jobs
    op.create_table(
        "background_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("celery_task_id", sa.String(length=255), nullable=True),
        sa.Column("queue_name", sa.String(length=32), nullable=False),
        sa.Column("job_type", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'PENDING'"),
        ),
        sa.Column(
            "progress_pct",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("result_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "queue_name IN ('cpu_etl', 'gpu_compute')",
            name="ck_background_jobs_queue_name_valid",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="ck_background_jobs_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_background_jobs_created_by_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_background_jobs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_background_jobs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_background_jobs"),
    )
    op.create_index(
        "ix_background_jobs_tenant_project",
        "background_jobs",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_background_jobs_project_id", "background_jobs", ["project_id"])
    op.create_index("ix_background_jobs_created_by", "background_jobs", ["created_by"])
    op.create_index("ix_background_jobs_celery_task_id", "background_jobs", ["celery_task_id"])

    # --- updated_at trigger function & triggers ---
    op.execute(
        """
        CREATE OR REPLACE FUNCTION set_updated_at()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$;
        """
    )
    for table_name in UPDATED_AT_TABLES:
        op.execute(
            f"""
            CREATE TRIGGER trg_{table_name}_set_updated_at
            BEFORE UPDATE ON {table_name}
            FOR EACH ROW
            EXECUTE FUNCTION set_updated_at();
            """
        )

    # --- SECURITY DEFINER authentication lookup function ---
    op.execute(
        """
        CREATE OR REPLACE FUNCTION auth_lookup_user(
            p_email text,
            p_tenant_slug text DEFAULT NULL
        )
        RETURNS TABLE (
            user_id uuid,
            tenant_id uuid,
            tenant_slug text,
            email text,
            full_name text,
            role text,
            password_hash text,
            is_active boolean
        )
        LANGUAGE sql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
            SELECT
                u.id AS user_id,
                u.tenant_id,
                t.slug::text AS tenant_slug,
                u.email::text,
                u.full_name::text,
                u.role::text,
                u.password_hash::text,
                u.is_active
            FROM public.users u
            INNER JOIN public.tenants t ON t.id = u.tenant_id
            WHERE lower(u.email) = lower(p_email)
              AND (p_tenant_slug IS NULL OR t.slug = p_tenant_slug);
        $$;
        """
    )
    op.execute("REVOKE ALL ON FUNCTION auth_lookup_user(text, text) FROM PUBLIC;")
    op.execute("GRANT EXECUTE ON FUNCTION auth_lookup_user(text, text) TO formsynth_app;")

    # --- Row-Level Security (ENABLE + FORCE) & DML grants for formsynth_app ---
    op.execute("GRANT USAGE ON SCHEMA public TO formsynth_app;")
    op.execute(
        "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO formsynth_app;"
    )
    op.execute("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO formsynth_app;")

    op.execute("ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE tenants FORCE ROW LEVEL SECURITY;")
    op.execute(
        """
        CREATE POLICY tenants_tenant_isolation ON tenants
            FOR ALL
            TO formsynth_app
            USING (id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
            WITH CHECK (id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid);
        """
    )

    for table_name in RLS_BUSINESS_TABLES:
        op.execute(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY;")
        op.execute(
            f"""
            CREATE POLICY {table_name}_tenant_isolation ON {table_name}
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
    # 1. Drop RLS policies and disable RLS
    for table_name in reversed(RLS_BUSINESS_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table_name}_tenant_isolation ON {table_name};")
        op.execute(f"ALTER TABLE {table_name} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table_name} DISABLE ROW LEVEL SECURITY;")

    op.execute("DROP POLICY IF EXISTS tenants_tenant_isolation ON tenants;")
    op.execute("ALTER TABLE tenants NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE tenants DISABLE ROW LEVEL SECURITY;")

    # 2. Drop SECURITY DEFINER auth lookup function
    op.execute("DROP FUNCTION IF EXISTS auth_lookup_user(text, text);")

    # 3. Drop updated_at triggers and function
    for table_name in reversed(UPDATED_AT_TABLES):
        op.execute(f"DROP TRIGGER IF EXISTS trg_{table_name}_set_updated_at ON {table_name};")
    op.execute("DROP FUNCTION IF EXISTS set_updated_at();")

    # 4. Drop tables in reverse dependency order
    op.drop_table("background_jobs")
    op.drop_table("molecules")
    op.drop_table("synonym_audit_logs")
    op.drop_table("batch_properties")
    op.drop_table("batch_process_params")
    op.drop_table("batch_ingredients")
    op.drop_table("experiment_batches")
    op.drop_table("etl_uploads")
    op.drop_table("process_param_definitions")
    op.drop_table("target_specs")
    op.drop_table("ingredient_group_constraints")
    op.drop_table("forbidden_ingredient_pairs")
    op.drop_table("ingredient_synonyms")
    op.drop_table("ingredients")
    op.drop_table("projects")
    op.drop_table("users")
    op.drop_table("tenants")
