"""Add molecular_runs, molecular_candidates, and PG16 RLS policies (Stage 4 Core 2).

Revision ID: 0004_molecular_design
Revises: 0003_optimization_and_active_learning
Create Date: 2026-12-13 10:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_molecular_design"
down_revision: str | None = "0003_optimization_and_active_learning"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "molecular_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("seed_smiles_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "excluded_smiles_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "n_candidates",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("8"),
        ),
        sa.Column(
            "apply_pains_filter",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "apply_brenk_filter",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "min_tanimoto",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.20"),
        ),
        sa.Column(
            "max_tanimoto",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.90"),
        ),
        sa.Column(
            "novelty_tanimoto_threshold",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.85"),
        ),
        sa.Column(
            "max_sa_score",
            sa.Float(),
            nullable=False,
            server_default=sa.text("6.0"),
        ),
        sa.Column(
            "alpha",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.10"),
        ),
        sa.Column(
            "target_constraints_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("compute_backend", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=True),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'PENDING'"),
        ),
        sa.Column("esol_cv_r2", sa.Float(), nullable=True),
        sa.Column("warnings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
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
            "n_candidates >= 1 AND n_candidates <= 50",
            name="ck_molecular_runs_n_cand",
        ),
        sa.CheckConstraint(
            "alpha > 0 AND alpha < 1",
            name="ck_molecular_runs_alpha",
        ),
        sa.CheckConstraint(
            "min_tanimoto >= 0 AND max_tanimoto <= 1 AND min_tanimoto <= max_tanimoto",
            name="ck_molecular_runs_tanimoto",
        ),
        sa.CheckConstraint(
            "novelty_tanimoto_threshold >= 0 AND novelty_tanimoto_threshold <= 1",
            name="ck_molecular_runs_novelty",
        ),
        sa.CheckConstraint(
            "max_sa_score >= 1 AND max_sa_score <= 10",
            name="ck_molecular_runs_sa",
        ),
        sa.CheckConstraint(
            "compute_backend IN ('local_cpu', 'colab_remote', 'gpu_worker')",
            name="ck_molecular_runs_backend",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="ck_molecular_runs_status",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_molecular_runs_tenant_id_tenants",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_molecular_runs_project_id_projects",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["background_jobs.id"],
            name="fk_molecular_runs_job_id_background_jobs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_molecular_runs_created_by_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_molecular_runs"),
    )
    op.create_index(
        "ix_molecular_runs_tenant_project",
        "molecular_runs",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_molecular_runs_project_id", "molecular_runs", ["project_id"])
    op.create_index("ix_molecular_runs_job_id", "molecular_runs", ["job_id"])
    op.create_index("ix_molecular_runs_created_by", "molecular_runs", ["created_by"])
    op.create_index(
        "ix_molecular_runs_project_created_at",
        "molecular_runs",
        ["project_id", "created_at"],
    )

    op.create_table(
        "molecular_candidates",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("candidate_code", sa.String(length=64), nullable=False),
        sa.Column("canonical_smiles", sa.Text(), nullable=False),
        sa.Column("inchikey", sa.String(length=64), nullable=False),
        sa.Column("svg_markup", sa.Text(), nullable=False),
        sa.Column("descriptors_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "predicted_properties_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("pains_alerts_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("brenk_alerts_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("tanimoto_to_seed", sa.Float(), nullable=True),
        sa.Column("max_tanimoto_excluded", sa.Float(), nullable=True),
        sa.Column(
            "novelty_passed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "is_solved",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("synthesis_steps", sa.Integer(), nullable=True),
        sa.Column("precursors_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("route_tree_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "composite_score",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.0"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("rank >= 1", name="ck_mol_candidates_rank"),
        sa.CheckConstraint(
            "synthesis_steps IS NULL OR synthesis_steps >= 0",
            name="ck_mol_candidates_steps",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_mol_candidates_tenant_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name="fk_mol_candidates_project_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["molecular_runs.id"],
            name="fk_mol_candidates_run_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_molecular_candidates"),
        sa.UniqueConstraint("run_id", "rank", name="uq_mol_candidates_run_rank"),
        sa.UniqueConstraint("run_id", "candidate_code", name="uq_mol_candidates_run_code"),
    )
    op.create_index(
        "ix_mol_candidates_tenant_project",
        "molecular_candidates",
        ["tenant_id", "project_id"],
    )
    op.create_index("ix_mol_candidates_run_id", "molecular_candidates", ["run_id"])
    op.create_index("ix_mol_candidates_inchikey", "molecular_candidates", ["inchikey"])

    op.execute(
        """
        CREATE TRIGGER trg_molecular_runs_set_updated_at
        BEFORE UPDATE ON molecular_runs
        FOR EACH ROW
        EXECUTE FUNCTION set_updated_at();
        """
    )

    for table_name in ("molecular_runs", "molecular_candidates"):
        op.execute(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table_name} TO formsynth_app;"
        )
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
    op.execute(
        "DROP POLICY IF EXISTS tenant_isolation_molecular_candidates ON molecular_candidates;"
    )
    op.execute("ALTER TABLE molecular_candidates NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE molecular_candidates DISABLE ROW LEVEL SECURITY;")
    op.drop_table("molecular_candidates")

    op.execute("DROP POLICY IF EXISTS tenant_isolation_molecular_runs ON molecular_runs;")
    op.execute("ALTER TABLE molecular_runs NO FORCE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE molecular_runs DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TRIGGER IF EXISTS trg_molecular_runs_set_updated_at ON molecular_runs;")
    op.drop_table("molecular_runs")
