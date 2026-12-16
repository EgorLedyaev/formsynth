"""SQLAlchemy 2.0 ORM models for FormSynth (22 multi-tenant tables)."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, JSONBType, UUIDArrayType, utcnow


class Tenant(Base):
    """Multi-tenant organization root entity."""

    __tablename__ = "tenants"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), nullable=False, unique=True, index=True)
    plan: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="saas_pro",
        server_default=text("'saas_pro'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


class User(Base):
    """Tenant-scoped application user with RBAC role."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'technologist', 'viewer')", name="role_valid"),
        Index("ix_users_tenant_id", "tenant_id"),
        Index("uq_users_tenant_email_lower", "tenant_id", text("lower(email)"), unique=True),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


class Project(Base):
    """Formulation / molecular R&D project scoped to a tenant."""

    __tablename__ = "projects"
    __table_args__ = (
        Index("ix_projects_tenant_id", "tenant_id"),
        Index("ix_projects_created_by", "created_by"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    vertical: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    mass_balance_epsilon: Mapped[Decimal] = mapped_column(
        Numeric(5, 2),
        nullable=False,
        default=Decimal("0.50"),
        server_default=text("0.50"),
    )
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )


class Ingredient(Base):
    """Canonical raw material with pricing and simplex dosage bounds."""

    __tablename__ = "ingredients"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "project_id",
            "canonical_code",
            name="uq_ingredients_tenant_project_code",
        ),
        CheckConstraint(
            "min_pct >= 0 AND max_pct <= 100 AND min_pct <= max_pct",
            name="pct_bounds",
        ),
        Index("ix_ingredients_tenant_project", "tenant_id", "project_id"),
        Index("ix_ingredients_project_id", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    canonical_code: Mapped[str] = mapped_column(String(128), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    price_rub_per_kg: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
        default=Decimal("0.00"),
        server_default=text("0.00"),
    )
    min_pct: Mapped[Decimal] = mapped_column(
        Numeric(6, 3),
        nullable=False,
        default=Decimal("0.000"),
        server_default=text("0.000"),
    )
    max_pct: Mapped[Decimal] = mapped_column(
        Numeric(6, 3),
        nullable=False,
        default=Decimal("100.000"),
        server_default=text("100.000"),
    )
    is_import_replaced: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    properties_json: Mapped[dict[str, float] | None] = mapped_column(JSONBType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    synonyms: Mapped[list[IngredientSynonym]] = relationship(
        back_populates="ingredient",
        cascade="all, delete-orphan",
    )


class IngredientSynonym(Base):
    """Normalized spelling variant mapped to a canonical ingredient."""

    __tablename__ = "ingredient_synonyms"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "project_id",
            "normalized_text",
            name="uq_ingredient_synonyms_tenant_project_norm",
        ),
        Index("ix_ingredient_synonyms_tenant_project", "tenant_id", "project_id"),
        Index("ix_ingredient_synonyms_project_id", "project_id"),
        Index("ix_ingredient_synonyms_ingredient_id", "ingredient_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    ingredient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    synonym_text: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_text: Mapped[str] = mapped_column(String(255), nullable=False)

    ingredient: Mapped[Ingredient] = relationship(back_populates="synonyms")


class ForbiddenIngredientPair(Base):
    """Hard incompatibility constraint between two raw materials."""

    __tablename__ = "forbidden_ingredient_pairs"
    __table_args__ = (
        CheckConstraint("ingredient_a_id < ingredient_b_id", name="ordered_pair"),
        UniqueConstraint(
            "tenant_id",
            "project_id",
            "ingredient_a_id",
            "ingredient_b_id",
            name="uq_forbidden_pairs_tenant_project_ab",
        ),
        Index("ix_forbidden_pairs_tenant_project", "tenant_id", "project_id"),
        Index("ix_forbidden_pairs_project_id", "project_id"),
        Index("ix_forbidden_pairs_ingredient_a_id", "ingredient_a_id"),
        Index("ix_forbidden_pairs_ingredient_b_id", "ingredient_b_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    ingredient_a_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    ingredient_b_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class IngredientGroupConstraint(Base):
    """Aggregate dosage bounds across a category or explicit list of ingredients."""

    __tablename__ = "ingredient_group_constraints"
    __table_args__ = (
        CheckConstraint(
            "min_sum_pct >= 0 AND max_sum_pct <= 100 AND min_sum_pct <= max_sum_pct",
            name="sum_pct_bounds",
        ),
        Index("ix_group_constraints_tenant_project", "tenant_id", "project_id"),
        Index("ix_group_constraints_project_id", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    ingredient_ids: Mapped[list[UUID] | None] = mapped_column(UUIDArrayType(), nullable=True)
    min_sum_pct: Mapped[Decimal] = mapped_column(
        Numeric(6, 3),
        nullable=False,
        default=Decimal("0.000"),
        server_default=text("0.000"),
    )
    max_sum_pct: Mapped[Decimal] = mapped_column(
        Numeric(6, 3),
        nullable=False,
        default=Decimal("100.000"),
        server_default=text("100.000"),
    )


class IngredientRatioConstraint(Base):
    """Hard linear ratio bounds between two ingredients: ``min_ratio <= A / B <= max_ratio``."""

    __tablename__ = "ingredient_ratio_constraints"
    __table_args__ = (
        CheckConstraint(
            "numerator_ingredient_id != denominator_ingredient_id",
            name="distinct_ratio_ingredients",
        ),
        CheckConstraint(
            "min_ratio IS NULL OR min_ratio >= 0",
            name="min_ratio_non_neg",
        ),
        CheckConstraint(
            "max_ratio IS NULL OR max_ratio >= 0",
            name="max_ratio_non_neg",
        ),
        CheckConstraint(
            "min_ratio IS NULL OR max_ratio IS NULL OR min_ratio <= max_ratio",
            name="ratio_bounds_ordered",
        ),
        Index("ix_ratio_constraints_tenant_project", "tenant_id", "project_id"),
        Index("ix_ratio_constraints_project_id", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    numerator_ingredient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    denominator_ingredient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    min_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)


class TargetSpec(Base):
    """GOST / TU target property specification and optimization direction."""

    __tablename__ = "target_specs"
    __table_args__ = (
        CheckConstraint(
            "direction IN ('maximize', 'minimize', 'target_range')",
            name="direction_valid",
        ),
        UniqueConstraint(
            "tenant_id",
            "project_id",
            "property_name",
            name="uq_target_specs_tenant_project_prop",
        ),
        Index("ix_target_specs_tenant_project", "tenant_id", "project_id"),
        Index("ix_target_specs_project_id", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    property_name: Mapped[str] = mapped_column(String(255), nullable=False)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    min_limit: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_limit: Mapped[float | None] = mapped_column(Float, nullable=True)
    direction: Mapped[str] = mapped_column(String(32), nullable=False)
    is_cost_target: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )


class ProcessParamDefinition(Base):
    """Definition of a technological process parameter (temperature, rpm, etc.)."""

    __tablename__ = "process_param_definitions"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "project_id",
            "name",
            name="uq_process_param_defs_tenant_project_name",
        ),
        Index("ix_process_param_defs_tenant_project", "tenant_id", "project_id"),
        Index("ix_process_param_defs_project_id", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    min_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_value: Mapped[float | None] = mapped_column(Float, nullable=True)


class EtlUpload(Base):
    """Uploaded factory lab log file and interactive column mapping state."""

    __tablename__ = "etl_uploads"
    __table_args__ = (
        CheckConstraint("file_format IN ('xlsx', 'csv', 'pdf')", name="file_format_valid"),
        Index("ix_etl_uploads_tenant_project", "tenant_id", "project_id"),
        Index("ix_etl_uploads_project_id", "project_id"),
        Index("ix_etl_uploads_uploaded_by", "uploaded_by"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    selected_sheet: Mapped[str | None] = mapped_column(String(255), nullable=True)
    header_row_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_mapping_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="UPLOADED",
        server_default=text("'UPLOADED'"),
    )
    summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    uploaded_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


class ExperimentBatch(Base):
    """Historical or active-learning laboratory formulation batch."""

    __tablename__ = "experiment_batches"
    __table_args__ = (
        Index("ix_experiment_batches_tenant_project", "tenant_id", "project_id"),
        Index("ix_experiment_batches_project_id", "project_id"),
        Index("ix_experiment_batches_upload_id", "upload_id"),
        Index("ix_experiment_batches_source_candidate_id", "source_candidate_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    upload_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("etl_uploads.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_candidate_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "optimization_candidates.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_experiment_batches_source_cand_id",
        ),
        nullable=True,
    )
    batch_code: Mapped[str] = mapped_column(String(255), nullable=False)
    experiment_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    mass_sum_pct: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    mass_balance_error: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    mass_normalized: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    outlier_suspect: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    outlier_details_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    passed_spec: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    excluded_from_training: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    cost_per_ton_rub: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    technologist_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    ingredients: Mapped[list[BatchIngredient]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )
    process_params: Mapped[list[BatchProcessParam]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )
    properties: Mapped[list[BatchProperty]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )


class BatchIngredient(Base):
    """Mass percentage of an ingredient within a specific experiment batch."""

    __tablename__ = "batch_ingredients"
    __table_args__ = (
        CheckConstraint(
            "raw_share_pct >= 0 AND effective_share_pct >= 0",
            name="shares_non_negative",
        ),
        Index("ix_batch_ingredients_tenant_batch", "tenant_id", "batch_id"),
        Index("ix_batch_ingredients_batch_id", "batch_id"),
        Index("ix_batch_ingredients_ingredient_id", "ingredient_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    batch_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_batches.id", ondelete="CASCADE"),
        nullable=False,
    )
    ingredient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    raw_share_pct: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=False)
    effective_share_pct: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=False)
    out_of_bounds_flag: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    raw_column_name: Mapped[str | None] = mapped_column(Text, nullable=True)

    batch: Mapped[ExperimentBatch] = relationship(back_populates="ingredients")


class BatchProcessParam(Base):
    """Observed process parameter value for an experiment batch."""

    __tablename__ = "batch_process_params"
    __table_args__ = (
        Index("ix_batch_process_params_tenant_batch", "tenant_id", "batch_id"),
        Index("ix_batch_process_params_batch_id", "batch_id"),
        Index("ix_batch_process_params_param_def_id", "param_def_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    batch_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_batches.id", ondelete="CASCADE"),
        nullable=False,
    )
    param_def_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("process_param_definitions.id", ondelete="CASCADE"),
        nullable=False,
    )
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_missing: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )

    batch: Mapped[ExperimentBatch] = relationship(back_populates="process_params")


class BatchProperty(Base):
    """Measured target property with missingness, censoring, and outlier flags."""

    __tablename__ = "batch_properties"
    __table_args__ = (
        CheckConstraint(
            "censored_flag IS NULL OR censored_flag IN ('lt', 'gt')",
            name="censored_flag_valid",
        ),
        Index("ix_batch_properties_tenant_batch", "tenant_id", "batch_id"),
        Index("ix_batch_properties_batch_id", "batch_id"),
        Index("ix_batch_properties_target_spec_id", "target_spec_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    batch_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_batches.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_spec_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("target_specs.id", ondelete="SET NULL"),
        nullable=True,
    )
    property_name: Mapped[str] = mapped_column(String(255), nullable=False)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_missing: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    censored_flag: Mapped[str | None] = mapped_column(Text, nullable=True)
    censored_limit: Mapped[float | None] = mapped_column(Float, nullable=True)
    outlier_suspect: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    modified_z_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    batch: Mapped[ExperimentBatch] = relationship(back_populates="properties")


class SynonymAuditLog(Base):
    """Audit trail recording how raw ingredient names were resolved to canonical IDs."""

    __tablename__ = "synonym_audit_logs"
    __table_args__ = (
        CheckConstraint(
            "match_method IN ('exact', 'normalized', 'token_fuzzy', 'manual')",
            name="match_method_valid",
        ),
        Index("ix_synonym_audit_logs_tenant_project", "tenant_id", "project_id"),
        Index("ix_synonym_audit_logs_project_id", "project_id"),
        Index("ix_synonym_audit_logs_upload_id", "upload_id"),
        Index("ix_synonym_audit_logs_canonical_ingredient_id", "canonical_ingredient_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    upload_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("etl_uploads.id", ondelete="SET NULL"),
        nullable=True,
    )
    raw_name: Mapped[str] = mapped_column(String(255), nullable=False)
    canonical_ingredient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ingredients.id", ondelete="CASCADE"),
        nullable=False,
    )
    match_method: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


class Molecule(Base):
    """Canonicalized molecular candidate (RDKit SMILES/InChIKey + retrosynthesis status)."""

    __tablename__ = "molecules"
    __table_args__ = (
        Index("ix_molecules_tenant_project", "tenant_id", "project_id"),
        Index("ix_molecules_project_id", "project_id"),
        Index("ix_molecules_tenant_inchikey", "tenant_id", "inchikey"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    raw_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    inchikey: Mapped[str] = mapped_column(String(64), nullable=False)
    properties_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    is_solved: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    synthesis_steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


class BackgroundJob(Base):
    """Tracked asynchronous ETL or GPU ML compute job."""

    __tablename__ = "background_jobs"
    __table_args__ = (
        CheckConstraint("queue_name IN ('cpu_etl', 'gpu_compute')", name="queue_name_valid"),
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="status_valid",
        ),
        Index("ix_background_jobs_tenant_project", "tenant_id", "project_id"),
        Index("ix_background_jobs_project_id", "project_id"),
        Index("ix_background_jobs_created_by", "created_by"),
        Index("ix_background_jobs_celery_task_id", "celery_task_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=True,
    )
    celery_task_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    queue_name: Mapped[str] = mapped_column(String(32), nullable=False)
    job_type: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default=text("'PENDING'"),
    )
    progress_pct: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )


class RetrotestRun(Base):
    """Persisted blind retrotest execution, conformal intervals, OOD summary, and local ID map."""

    __tablename__ = "retrotest_runs"
    __table_args__ = (
        CheckConstraint("mode IN ('kfold', 'time_split')", name="mode_valid"),
        CheckConstraint("alpha > 0 AND alpha < 1", name="alpha_valid"),
        CheckConstraint("n_splits >= 2 AND n_splits <= 20", name="n_splits_valid"),
        CheckConstraint(
            "compute_backend IN ('local_cpu', 'colab_remote', 'gpu_worker')",
            name="compute_backend_valid",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="status_valid",
        ),
        Index("ix_retrotest_runs_tenant_project", "tenant_id", "project_id"),
        Index("ix_retrotest_runs_project_id", "project_id"),
        Index("ix_retrotest_runs_job_id", "job_id"),
        Index("ix_retrotest_runs_created_by", "created_by"),
        Index("ix_retrotest_runs_project_created_at", "project_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    job_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("background_jobs.id", ondelete="SET NULL"),
        nullable=True,
    )
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    alpha: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.10,
        server_default=text("0.10"),
    )
    n_splits: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=5,
        server_default=text("5"),
    )
    compute_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default=text("'PENDING'"),
    )
    n_batches_used: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    n_excluded_batches: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    feature_names_json: Mapped[list[str] | None] = mapped_column(JSONBType, nullable=True)
    target_names_json: Mapped[list[str] | None] = mapped_column(JSONBType, nullable=True)
    batch_id_map_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    metrics_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONBType, nullable=True)
    predictions_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    ood_summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )


class OptimizationRun(Base):
    """Multi-objective formulation optimization run (Stage 3 Pareto + Active Learning)."""

    __tablename__ = "optimization_runs"
    __table_args__ = (
        CheckConstraint("n_candidates >= 5 AND n_candidates <= 15", name="n_candidates_valid"),
        CheckConstraint("alpha > 0 AND alpha < 1", name="alpha_valid"),
        CheckConstraint("iteration_number >= 1", name="iteration_number_valid"),
        CheckConstraint(
            "compute_backend IN ('local_cpu', 'colab_remote', 'gpu_worker')",
            name="compute_backend_valid",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="status_valid",
        ),
        Index("ix_optimization_runs_tenant_project", "tenant_id", "project_id"),
        Index("ix_optimization_runs_project_id", "project_id"),
        Index("ix_optimization_runs_job_id", "job_id"),
        Index("ix_optimization_runs_retrotest_run_id", "retrotest_run_id"),
        Index("ix_optimization_runs_parent_run_id", "parent_run_id"),
        Index("ix_optimization_runs_baseline_batch_id", "baseline_batch_id"),
        Index("ix_optimization_runs_created_by", "created_by"),
        Index("ix_optimization_runs_project_created_at", "project_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    job_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("background_jobs.id", ondelete="SET NULL"),
        nullable=True,
    )
    retrotest_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("retrotest_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    parent_run_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("optimization_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    iteration_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default=text("1"),
    )
    baseline_batch_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_batches.id", ondelete="SET NULL"),
        nullable=True,
    )
    baseline_cost_per_ton_rub: Mapped[float | None] = mapped_column(Float, nullable=True)
    baseline_property_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    primary_property_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    n_candidates: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=10,
        server_default=text("10"),
    )
    alpha: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.10,
        server_default=text("0.10"),
    )
    compute_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default=text("'PENDING'"),
    )
    n_training_samples: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    warnings_json: Mapped[list[str] | None] = mapped_column(JSONBType, nullable=True)
    pareto_points_json: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSONBType, nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    candidates: Mapped[list[OptimizationCandidate]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="OptimizationCandidate.rank.asc()",
    )


class OptimizationCandidate(Base):
    """Ranked candidate formulation obeying 100% simplex and incompatibility constraints."""

    __tablename__ = "optimization_candidates"
    __table_args__ = (
        UniqueConstraint("run_id", "rank", name="uq_optimization_candidates_run_rank"),
        UniqueConstraint("run_id", "candidate_code", name="uq_optimization_candidates_run_code"),
        CheckConstraint("rank >= 1", name="rank_valid"),
        CheckConstraint("cost_per_ton_rub >= 0", name="cost_non_negative"),
        CheckConstraint(
            "ood_status IN ('IN_DOMAIN', 'BORDERLINE', 'OOD_HIGH_RISK')",
            name="ood_status_valid",
        ),
        CheckConstraint("ood_distance >= 0", name="ood_distance_non_negative"),
        Index("ix_optimization_candidates_tenant_project", "tenant_id", "project_id"),
        Index("ix_optimization_candidates_run_id", "run_id"),
        Index("ix_optimization_candidates_feedback_batch_id", "feedback_batch_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("optimization_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_code: Mapped[str] = mapped_column(String(64), nullable=False)
    ingredient_shares_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    mass_sum_pct: Mapped[float] = mapped_column(Float, nullable=False)
    process_params_json: Mapped[dict[str, float]] = mapped_column(JSONBType, nullable=False)
    predictions_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    compliance_json: Mapped[dict[str, str]] = mapped_column(JSONBType, nullable=False)
    cost_per_ton_rub: Mapped[float] = mapped_column(Float, nullable=False)
    savings_rub_per_ton: Mapped[float | None] = mapped_column(Float, nullable=True)
    savings_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    ood_status: Mapped[str] = mapped_column(String(32), nullable=False)
    ood_distance: Mapped[float] = mapped_column(Float, nullable=False)
    feedback_batch_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_batches.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    run: Mapped[OptimizationRun] = relationship(back_populates="candidates")


class MolecularRun(Base):
    """Molecular design & retrosynthesis generation run (Stage 4 Core 2)."""

    __tablename__ = "molecular_runs"
    __table_args__ = (
        CheckConstraint("n_candidates >= 1 AND n_candidates <= 50", name="n_cand"),
        CheckConstraint("alpha > 0 AND alpha < 1", name="alpha"),
        CheckConstraint(
            "min_tanimoto >= 0 AND max_tanimoto <= 1 AND min_tanimoto <= max_tanimoto",
            name="tanimoto",
        ),
        CheckConstraint(
            "novelty_tanimoto_threshold >= 0 AND novelty_tanimoto_threshold <= 1",
            name="novelty",
        ),
        CheckConstraint("max_sa_score >= 1 AND max_sa_score <= 10", name="sa"),
        CheckConstraint(
            "compute_backend IN ('local_cpu', 'colab_remote', 'gpu_worker')",
            name="backend",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED')",
            name="status",
        ),
        Index("ix_molecular_runs_tenant_project", "tenant_id", "project_id"),
        Index("ix_molecular_runs_project_id", "project_id"),
        Index("ix_molecular_runs_job_id", "job_id"),
        Index("ix_molecular_runs_created_by", "created_by"),
        Index("ix_molecular_runs_project_created_at", "project_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE", name="fk_molecular_runs_tenant_id_tenants"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE", name="fk_molecular_runs_project_id_projects"),
        nullable=False,
    )
    job_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "background_jobs.id",
            ondelete="SET NULL",
            name="fk_molecular_runs_job_id_background_jobs",
        ),
        nullable=True,
    )
    created_by: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL", name="fk_molecular_runs_created_by_users"),
        nullable=True,
    )
    seed_smiles_json: Mapped[list[str]] = mapped_column(JSONBType, nullable=False)
    excluded_smiles_json: Mapped[list[str]] = mapped_column(JSONBType, nullable=False)
    n_candidates: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=8,
        server_default=text("8"),
    )
    apply_pains_filter: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    apply_brenk_filter: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    min_tanimoto: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.20,
        server_default=text("0.20"),
    )
    max_tanimoto: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.90,
        server_default=text("0.90"),
    )
    novelty_tanimoto_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.85,
        server_default=text("0.85"),
    )
    max_sa_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=6.0,
        server_default=text("6.0"),
    )
    alpha: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.10,
        server_default=text("0.10"),
    )
    target_constraints_json: Mapped[dict[str, list[float | None]]] = mapped_column(
        JSONBType, nullable=False
    )
    compute_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default=text("'PENDING'"),
    )
    esol_cv_r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    warnings_json: Mapped[list[str] | None] = mapped_column(JSONBType, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    candidates: Mapped[list[MolecularCandidate]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="MolecularCandidate.rank.asc()",
    )


class MolecularCandidate(Base):
    """Ranked molecular candidate with RDKit descriptors, MAPIE logS, and retrosynthesis."""

    __tablename__ = "molecular_candidates"
    __table_args__ = (
        UniqueConstraint("run_id", "rank", name="uq_mol_candidates_run_rank"),
        UniqueConstraint("run_id", "candidate_code", name="uq_mol_candidates_run_code"),
        CheckConstraint("rank >= 1", name="rank"),
        CheckConstraint("synthesis_steps IS NULL OR synthesis_steps >= 0", name="steps"),
        Index("ix_mol_candidates_tenant_project", "tenant_id", "project_id"),
        Index("ix_mol_candidates_run_id", "run_id"),
        Index("ix_mol_candidates_inchikey", "inchikey"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE", name="fk_mol_candidates_tenant_id"),
        nullable=False,
    )
    project_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE", name="fk_mol_candidates_project_id"),
        nullable=False,
    )
    run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("molecular_runs.id", ondelete="CASCADE", name="fk_mol_candidates_run_id"),
        nullable=False,
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_code: Mapped[str] = mapped_column(String(64), nullable=False)
    canonical_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    inchikey: Mapped[str] = mapped_column(String(64), nullable=False)
    svg_markup: Mapped[str] = mapped_column(Text, nullable=False)
    descriptors_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    predicted_properties_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    pains_alerts_json: Mapped[list[str]] = mapped_column(JSONBType, nullable=False)
    brenk_alerts_json: Mapped[list[str]] = mapped_column(JSONBType, nullable=False)
    tanimoto_to_seed: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tanimoto_excluded: Mapped[float | None] = mapped_column(Float, nullable=True)
    novelty_passed: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    is_solved: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    synthesis_steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    precursors_json: Mapped[list[str]] = mapped_column(JSONBType, nullable=False)
    route_tree_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBType, nullable=True)
    composite_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
        server_default=text("0.0"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    run: Mapped[MolecularRun] = relationship(back_populates="candidates")
