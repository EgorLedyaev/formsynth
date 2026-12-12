"""Add optimization_runs, optimization_candidates, active learning FK, and PG16 RLS.

Revision ID: 0003_optimization_and_active_learning
Revises: 0002_retrotest_runs
Create Date: 2026-12-12 18:45:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_optimization_and_active_learning"
down_revision: str | None = "0002_retrotest_runs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "optimization_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("retrotest_run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("parent_run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "iteration_number",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("baseline_batch_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("baseline_cost_per_ton_rub", sa.Float(), nullable=True),
        sa.Column("baseline_property_value", sa.Float(), nullable=True),
        sa.Column("primary_property_name", sa.String(length=255), nullable=True),
        sa.Column(
            "n_candidates",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("10"),
        ),
        sa.Column(
            "alpha",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.10"),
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
            "n_training_samples",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("warnings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("pareto_points_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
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
            "n_candidates >= 5 AND n_candidates <= 15",
            name="n_candidates_valid",
        ),
        sa.CheckConstraint(
            "alpha > 0 AND alpha < 1",
            name="alpha_valid",
        ),
        sa.CheckConstraint(
            "iteration_number >= 1",
            name="iteration_number_valid",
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
            ["baseline_batch_id"],
            ["experiment_batches.id"],
            name="fk_optimization_runs_baseline_batch_id_experiment_batches",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_optimization_runs_created_by_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name="fk_optimization_runs_job_id_background_jobs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["parent_run_id"],
            ["optimization_runs.id"],
            name="fk_optimization_runs_parent_run_id_optimization_runs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_optimization_runs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["retrotest_run_id"],
            ["retrotest_runs.id"],
            name="fk_optimization_runs_retrotest_run_id_retrotest_runs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_optimization_runs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_optimization_runs"),
    )
    op.create_index(
        "ix_optimization_runs_tenant_project",
        "optimization_runs",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_optimization_runs_project_id", "optimization_runs", ["project_id"])
    op.create_index("ix_optimization_runs_job_id", "optimization_runs", ["job_id"])
    op.create_index(
        "ix_optimization_runs_retrotest_run_id",
        "optimization_runs",
        ["retrotest_run_id"],
    )
    op.create_index("ix_optimization_runs_parent_run_id", "optimization_runs", ["parent_run_id"])
    op.create_index(
        "ix_optimization_runs_baseline_batch_id",
        "optimization_runs",
        ["baseline_batch_id"],
    )
    op.create_index("ix_optimization_runs_created_by", "optimization_runs", ["created_by"])
    op.create_index(
        "ix_optimization_runs_project_created_at",
        "optimization_runs",
        ["project_id", "created_at"],
    )

    op.create_table(
        "optimization_candidates",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("candidate_code", sa.String(length=64), nullable=False),
        sa.Column(
            "ingredient_shares_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("mass_sum_pct", sa.Float(), nullable=False),
        sa.Column(
            "process_params_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "predictions_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "compliance_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("cost_per_ton_rub", sa.Float(), nullable=False),
        sa.Column("savings_rub_per_ton", sa.Float(), nullable=True),
        sa.Column("savings_pct", sa.Float(), nullable=True),
        sa.Column("ood_status", sa.String(length=32), nullable=False),
        sa.Column("ood_distance", sa.Float(), nullable=False),
        sa.Column("feedback_batch_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("rank >= 1", name="rank_valid"),
        sa.CheckConstraint("cost_per_ton_rub >= 0", name="cost_non_negative"),
        sa.CheckConstraint(
            "ood_status IN ('IN_DOMAIN', 'BORDERLINE', 'OOD_HIGH_RISK')",
            name="ood_status_valid",
        ),
        sa.CheckConstraint("ood_distance >= 0", name="ood_distance_non_negative"),
        sa.ForeignKeyConstraint(
            ["feedback_batch_id"],
            ["experiment_batches.id"],
            name="fk_optimization_candidates_feedback_batch_id_experiment_batches",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_optimization_candidates_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["optimization_runs.id"],
            name="fk_optimization_candidates_run_id_optimization_runs",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_optimization_candidates_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_optimization_candidates"),
        sa.UniqueConstraint("run_id", "rank", name="uq_optimization_candidates_run_rank"),
        sa.UniqueConstraint("run_id", "candidate_code", name="uq_optimization_candidates_run_code"),
    )
    op.create_index(
        "ix_optimization_candidates_tenant_project",
        "optimization_candidates",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_optimization_candidates_run_id", "optimization_candidates", ["run_id"])
    op.create_index(
        "ix_optimization_candidates_feedback_batch_id",
        "optimization_candidates",
        ["feedback_batch_id"],
    )

    op.add_column(
        "experiment_batches",
        sa.Column("source_candidate_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_experiment_batches_source_cand_id",
        "experiment_batches",
        "optimization_candidates",
        ["source_candidate_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_experiment_batches_source_candidate_id",
        "experiment_batches",
        ["source_candidate_id"],
    )

    op.execute(
        """
        CREATE TRIGGER trg_optimization_runs_set_updated_at
        BEFORE UPDATE ON optimization_runs
        FOR EACH ROW
        EXECUTE FUNCTION set_updated_at();
        """
    )

    for table_name in ("optimization_runs", "optimization_candidates"):
        op.execute(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table_name} TO formsynth_app;"
        )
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
    op.drop_index("ix_experiment_batches_source_candidate_id", table_name="experiment_batches")
    op.drop_constraint(
        "fk_experiment_batches_source_cand_id",
        "experiment_batches",
        type_="foreignkey",
    )
    op.drop_column("experiment_batches", "source_candidate_id")

    op.execute(
        "DROP POLICY IF EXISTS optimization_candidates_tenant_isolation "
        "ON optimization_candidates;"
    )
    op.execute("ALTER TABLE optimization_candidates NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE optimization_candidates DISABLE ROW LEVEL SECURITY;")
    op.drop_table("optimization_candidates")

    op.execute("DROP POLICY IF EXISTS optimization_runs_tenant_isolation ON optimization_runs;")
    op.execute("ALTER TABLE optimization_runs NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE optimization_runs DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TRIGGER IF EXISTS trg_optimization_runs_set_updated_at ON optimization_runs;")
    op.drop_table("optimization_runs")
