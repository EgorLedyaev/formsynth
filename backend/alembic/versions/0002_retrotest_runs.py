"""Add retrotest_runs table with updated_at trigger and PostgreSQL 16 RLS isolation.

Revision ID: 0002_retrotest_runs
Revises: 0001_initial_schema_and_rls
Create Date: 2026-12-12 18:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_retrotest_runs"
down_revision: str | None = "0001_initial_schema_and_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "retrotest_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column(
            "alpha",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.10"),
        ),
        sa.Column(
            "n_splits",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("5"),
        ),
        sa.Column("compute_backend", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=True),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'PENDING'"),
        ),
        sa.Column(
            "n_batches_used",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "n_excluded_batches",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("feature_names_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("target_names_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("batch_id_map_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("metrics_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("predictions_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("ood_summary_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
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
            "mode IN ('kfold', 'time_split')",
            name="mode_valid",
        ),
        sa.CheckConstraint(
            "alpha > 0 AND alpha < 1",
            name="alpha_valid",
        ),
        sa.CheckConstraint(
            "n_splits >= 2 AND n_splits <= 20",
            name="n_splits_valid",
        ),
        sa.CheckConstraint(
            "compute_backend IN ('local_cpu', 'colab_remote', 'gpu_worker')",
            name="compute_backend_valid",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_retrotest_runs_created_by_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name="fk_retrotest_runs_job_id_background_jobs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_retrotest_runs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_retrotest_runs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_retrotest_runs"),
    )
    op.create_index(
        "ix_retrotest_runs_tenant_project",
        "retrotest_runs",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_retrotest_runs_project_id", "retrotest_runs", ["project_id"])
    op.create_index("ix_retrotest_runs_job_id", "retrotest_runs", ["job_id"])
    op.create_index("ix_retrotest_runs_created_by", "retrotest_runs", ["created_by"])
    op.create_index(
        "ix_retrotest_runs_project_created_at",
        "retrotest_runs",
        ["project_id", "created_at"],
    )

    op.execute(
        """
        CREATE TRIGGER trg_retrotest_runs_set_updated_at
        BEFORE UPDATE ON retrotest_runs
        FOR EACH ROW
        EXECUTE FUNCTION set_updated_at();
        """
    )

    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE retrotest_runs TO formsynth_app;")
    op.execute("ALTER TABLE retrotest_runs ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE retrotest_runs FORCE ROW LEVEL SECURITY;")
    op.execute(
        """
        CREATE POLICY retrotest_runs_tenant_isolation ON retrotest_runs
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
    op.execute("DROP POLICY IF EXISTS retrotest_runs_tenant_isolation ON retrotest_runs;")
    op.execute("ALTER TABLE retrotest_runs NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE retrotest_runs DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TRIGGER IF EXISTS trg_retrotest_runs_set_updated_at ON retrotest_runs;")
    op.drop_table("retrotest_runs")
