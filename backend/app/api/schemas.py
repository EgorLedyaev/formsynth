"""Pydantic v2 API schemas matching frontend/src/api/types.ts 1:1."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from ml_core.schemas.molecules import (
    ConformalInterval as ConformalInterval,
)
from ml_core.schemas.molecules import (
    MoleculeDescriptors as MoleculeDescriptors,
)
from ml_core.schemas.molecules import (
    MoleculeValidateRequest as MoleculeValidateRequest,
)
from ml_core.schemas.molecules import (
    MoleculeValidateResponse as MoleculeValidateResponse,
)
from ml_core.schemas.molecules import (
    RetrosynthesisNode as RetrosynthesisNode,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ComputeBackendMode = Literal["local_cpu", "colab_remote", "colab_api", "gpu_worker"]
ComputeBackendType = ComputeBackendMode
UserRole = Literal["admin", "technologist", "viewer"]
TargetDirection = Literal["maximize", "minimize", "target_range"]
ColumnRole = Literal[
    "batch_code",
    "experiment_date",
    "ingredient",
    "process_param",
    "target_property",
    "note",
    "ignore",
]
MatchMethod = Literal["exact", "normalized", "token_fuzzy", "manual"]
CensoredFlag = Literal["lt", "gt"]
JobQueueName = Literal["cpu_etl", "gpu_compute"]
JobStatus = Literal["PENDING", "RUNNING", "SUCCEEDED", "FAILED"]
OodStatus = Literal["IN_DOMAIN", "BORDERLINE", "OOD_HIGH_RISK"]
EsolOodStatus = Literal["IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"]
SplitMode = Literal["kfold", "time_split"]
GoalComplianceStatus = Literal["PASS", "RISK"]
WhatIfComplianceStatus = Literal["PASS", "RISK", "FAIL"]
DataProvenance = Literal["open_real_lab", "synthetic_demo"]


# --- Health ---


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db: str
    redis: str
    compute_backend: ComputeBackendMode


# --- Auth ---


class UserOut(BaseModel):
    id: UUID
    tenant_id: UUID
    tenant_slug: str
    email: str
    full_name: str
    role: UserRole
    is_active: bool


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1)
    tenant_slug: str | None = None

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        cleaned = value.strip()
        if "@" not in cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("Invalid email address format.")
        return cleaned


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserOut


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class RefreshResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"


# --- Projects ---


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    name: str
    vertical: str
    description: str | None
    mass_balance_epsilon: float
    created_at: datetime
    updated_at: datetime


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    vertical: str = Field(min_length=1, max_length=120)
    description: str | None = None
    mass_balance_epsilon: float = Field(default=0.5, gt=0.0, le=5.0)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    vertical: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = None
    mass_balance_epsilon: float | None = Field(default=None, gt=0.0, le=5.0)


# --- Ingredients & Constraints ---


def _clean_ingredient_properties(value: dict[str, float]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for raw_key, raw_val in value.items():
        key = raw_key.strip()
        if not key:
            raise ValueError("Ingredient property keys must be non-empty after stripping.")
        if key in cleaned:
            raise ValueError(f"Ingredient properties contain duplicate key '{key}'.")
        if isinstance(raw_val, bool):
            raise ValueError(f"Ingredient property '{key}' must be a finite number, not bool.")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Ingredient property '{key}' must be finite (got {raw_val}).")
        cleaned[key] = val
    return cleaned


class IngredientOut(BaseModel):
    id: UUID
    project_id: UUID
    canonical_code: str
    canonical_name: str
    category: str | None
    price_rub_per_kg: float
    min_pct: float
    max_pct: float
    is_import_replaced: bool
    synonyms: list[str]
    properties: dict[str, float] = Field(default_factory=dict)


class IngredientCreate(BaseModel):
    canonical_code: str = Field(min_length=1, max_length=128)
    canonical_name: str = Field(min_length=1, max_length=255)
    category: str | None = Field(default=None, max_length=128)
    price_rub_per_kg: float = Field(ge=0.0)
    min_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    max_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    is_import_replaced: bool = False
    synonyms: list[str] = Field(default_factory=list)
    properties: dict[str, float] = Field(default_factory=dict)

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: dict[str, float]) -> dict[str, float]:
        return _clean_ingredient_properties(value)

    @model_validator(mode="after")
    def _check_bounds(self) -> IngredientCreate:
        if self.min_pct > self.max_pct:
            raise ValueError("min_pct must be <= max_pct")
        return self


class IngredientUpdate(BaseModel):
    canonical_code: str | None = Field(default=None, min_length=1, max_length=128)
    canonical_name: str | None = Field(default=None, min_length=1, max_length=255)
    category: str | None = Field(default=None, max_length=128)
    price_rub_per_kg: float | None = Field(default=None, ge=0.0)
    min_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    max_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    is_import_replaced: bool | None = None
    synonyms: list[str] | None = None
    properties: dict[str, float] | None = None

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        return _clean_ingredient_properties(value)


class IngredientCsvImportOut(BaseModel):
    imported_ingredients: int
    imported_synonyms: int
    imported_forbidden_pairs: int
    ingredients: list[IngredientOut]


class ForbiddenPairOut(BaseModel):
    id: UUID
    project_id: UUID
    ingredient_a_id: UUID
    ingredient_b_id: UUID
    ingredient_a_code: str
    ingredient_b_code: str
    reason: str | None


class ForbiddenPairCreate(BaseModel):
    ingredient_a_id: UUID
    ingredient_b_id: UUID
    reason: str | None = None

    @model_validator(mode="after")
    def _check_distinct(self) -> ForbiddenPairCreate:
        if self.ingredient_a_id == self.ingredient_b_id:
            raise ValueError("ingredient_a_id and ingredient_b_id must be distinct")
        return self


class GroupConstraintOut(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    category: str | None
    ingredient_ids: list[UUID]
    min_sum_pct: float
    max_sum_pct: float


class GroupConstraintCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    category: str | None = Field(default=None, max_length=128)
    ingredient_ids: list[UUID] = Field(default_factory=list)
    min_sum_pct: float = Field(ge=0.0, le=100.0)
    max_sum_pct: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_sum_bounds(self) -> GroupConstraintCreate:
        if self.min_sum_pct > self.max_sum_pct:
            raise ValueError("min_sum_pct must be <= max_sum_pct")
        return self


class RatioConstraintOut(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    numerator_ingredient_id: UUID
    denominator_ingredient_id: UUID
    numerator_code: str
    denominator_code: str
    min_ratio: float | None
    max_ratio: float | None


class RatioConstraintCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    numerator_ingredient_id: UUID
    denominator_ingredient_id: UUID
    min_ratio: float | None = Field(default=None, ge=0.0)
    max_ratio: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _check_ratio_bounds(self) -> RatioConstraintCreate:
        if self.numerator_ingredient_id == self.denominator_ingredient_id:
            raise ValueError(
                "numerator_ingredient_id and denominator_ingredient_id must be distinct"
            )
        if self.min_ratio is None and self.max_ratio is None:
            raise ValueError("At least one of min_ratio or max_ratio must be specified")
        if (
            self.min_ratio is not None
            and self.max_ratio is not None
            and self.min_ratio > self.max_ratio
        ):
            raise ValueError("min_ratio must be <= max_ratio")
        return self


class TargetSpecOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID
    property_name: str
    unit: str | None
    min_limit: float | None
    max_limit: float | None
    direction: TargetDirection
    is_cost_target: bool


class TargetSpecCreate(BaseModel):
    property_name: str = Field(min_length=1, max_length=255)
    unit: str | None = Field(default=None, max_length=64)
    min_limit: float | None = None
    max_limit: float | None = None
    direction: TargetDirection
    is_cost_target: bool = False

    @model_validator(mode="after")
    def _check_limits(self) -> TargetSpecCreate:
        if (
            self.min_limit is not None
            and self.max_limit is not None
            and self.min_limit > self.max_limit
        ):
            raise ValueError("min_limit must be <= max_limit")
        return self


class TargetSpecUpdate(BaseModel):
    property_name: str | None = Field(default=None, min_length=1, max_length=255)
    unit: str | None = Field(default=None, max_length=64)
    min_limit: float | None = None
    max_limit: float | None = None
    direction: TargetDirection | None = None
    is_cost_target: bool | None = None


# --- ETL Upload & Batches ---


class ColumnMappingItem(BaseModel):
    column_name: str
    role: ColumnRole
    canonical_ingredient_id: UUID | None = None
    canonical_code: str | None = None
    match_method: MatchMethod | None = None
    confidence: float | None = None
    unit: str | None = None


class DetectedTargetOut(BaseModel):
    property_name: str
    min_limit: float | None
    max_limit: float | None
    direction: TargetDirection
    unit: str | None
    is_cost_target: bool


class UploadPreviewOut(BaseModel):
    upload_id: UUID
    filename: str
    file_format: Literal["xlsx", "csv", "pdf"]
    sheets: list[str]
    selected_sheet: str | None
    detected_header_row: int
    columns: list[str]
    preview_rows: list[dict[str, str | int | float | None]]
    suggested_mapping: list[ColumnMappingItem]
    detected_targets: list[DetectedTargetOut]


EtlUploadResponse = UploadPreviewOut


class UploadCommitRequest(BaseModel):
    sheet_name: str | None = None
    header_row_index: int = Field(ge=0)
    column_mapping: list[ColumnMappingItem]
    import_detected_targets: bool = True
    mass_balance_epsilon: float | None = Field(default=None, gt=0.0, le=5.0)
    gt_multiplier: float = Field(default=1.0, gt=0.0, le=10.0)
    auto_create_missing_entities: bool = True
    auto_normalize_shares_to_100: bool | None = None


EtlCommitRequest = UploadCommitRequest


class UploadCommitResponse(BaseModel):
    job_id: UUID
    celery_task_id: str | None
    queue: Literal["cpu_etl"] = "cpu_etl"
    status: str


class OutlierDetail(BaseModel):
    property_name: str
    value: float
    modified_z_score: float
    reason: str


class BatchIngredientOut(BaseModel):
    ingredient_id: UUID
    canonical_code: str
    canonical_name: str
    raw_column_name: str | None
    raw_share_pct: float
    effective_share_pct: float
    out_of_bounds_flag: bool


class BatchProcessParamOut(BaseModel):
    name: str
    unit: str | None
    value: float | None
    raw_value: str | None
    is_missing: bool


class BatchPropertyOut(BaseModel):
    property_name: str
    value: float | None
    raw_value: str | None
    is_missing: bool
    censored_flag: CensoredFlag | None
    censored_limit: float | None
    outlier_suspect: bool
    modified_z_score: float | None


class BatchOut(BaseModel):
    id: UUID
    project_id: UUID
    upload_id: UUID | None
    batch_code: str
    experiment_date: date | None
    mass_sum_pct: float | None
    mass_balance_error: bool
    mass_normalized: bool
    outlier_suspect: bool
    outlier_details: list[OutlierDetail]
    passed_spec: bool | None
    excluded_from_training: bool
    cost_per_ton_rub: float | None
    technologist_note: str | None
    ingredients: list[BatchIngredientOut]
    process_params: list[BatchProcessParamOut]
    properties: list[BatchPropertyOut]


class BatchListOut(BaseModel):
    total: int
    items: list[BatchOut]


class BatchUpdateRequest(BaseModel):
    excluded_from_training: bool | None = None
    normalize_mass_balance: bool | None = None
    updated_shares: dict[str, float] | None = None


class SynonymAuditItem(BaseModel):
    id: UUID
    raw_name: str
    canonical_ingredient_id: UUID
    canonical_code: str
    canonical_name: str
    match_method: str
    confidence: float
    created_at: datetime


class EtlSummaryOut(BaseModel):
    total_batches: int
    failed_spec_batches: int
    mass_balance_error_count: int
    outlier_suspect_count: int
    censored_value_count: int
    excluded_from_training_count: int
    missing_ratio_by_column: dict[str, float]
    synonym_audit: list[SynonymAuditItem]


# --- Jobs ---


class BackgroundJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID | None
    celery_task_id: str | None
    queue_name: JobQueueName
    job_type: str
    status: JobStatus
    progress_pct: int
    result_json: dict[str, Any] | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


# --- Blind Retrotesting (Stage 2) ---


class RetrotestRunCreate(BaseModel):
    mode: SplitMode = "kfold"
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    n_splits: int = Field(default=5, ge=2, le=20)
    target_names: list[str] | None = None
    exclude_mass_balance_errors: bool = False


class RetrotestRunAcceptedOut(BaseModel):
    run_id: UUID
    job_id: UUID
    celery_task_id: str | None
    queue: Literal["gpu_compute"] = "gpu_compute"
    status: JobStatus


class RetrotestMetricOut(BaseModel):
    property_name: str
    r2: float
    mae: float
    rmse: float
    picp: float
    baseline_r2: float
    baseline_mae: float
    n_evaluated: int


class OodSummaryOut(BaseModel):
    p90_threshold: float
    p97_threshold: float
    in_domain_count: int
    borderline_count: int
    ood_high_risk_count: int


class RetrotestPointOut(BaseModel):
    row_index: int
    batch_id: UUID | None
    batch_code: str
    experiment_date: date | None
    y_true: float
    y_hat: float
    y_low: float
    y_high: float
    alpha: float
    abs_error: float
    rel_error_pct: float | None
    inside_interval: bool
    ood_status: OodStatus | None
    ood_distance: float | None
    is_censored: bool


class RetrotestRunSummaryOut(BaseModel):
    id: UUID
    project_id: UUID
    job_id: UUID | None
    mode: SplitMode
    alpha: float
    n_splits: int
    compute_backend: ComputeBackendMode
    actual_engine: str | None = None
    model_version: str | None
    status: JobStatus
    n_batches_used: int
    n_excluded_batches: int
    target_names: list[str]
    metrics: list[RetrotestMetricOut]
    error_message: str | None
    split_strategy_applied: str | None = None
    n_unique_formulations: int | None = None
    duplicate_formulation_rows: int | None = None
    overlap_formulations_pct: float | None = None
    created_at: datetime
    updated_at: datetime


class RetrotestRunDetailOut(RetrotestRunSummaryOut):
    feature_names: list[str]
    ood_summary: OodSummaryOut | None
    predictions: dict[str, list[RetrotestPointOut]]
    top_errors: dict[str, list[RetrotestPointOut]]


# --- Multi-Objective Optimization & Active Learning (Stage 3) ---


class PredictionIntervalOut(BaseModel):
    y_hat: float
    y_low: float
    y_high: float
    alpha: float


class OptimizationRunCreate(BaseModel):
    baseline_batch_id: UUID | None = None
    baseline_cost_per_ton_rub: float | None = Field(default=None, ge=0.0)
    n_candidates: int = Field(default=10, ge=5, le=15)
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    retrotest_run_id: UUID | None = None
    parent_run_id: UUID | None = None
    primary_property_name: str | None = None
    exclude_mass_balance_errors: bool = False


class OptimizationRunAcceptedOut(BaseModel):
    run_id: UUID
    job_id: UUID
    celery_task_id: str | None
    queue: Literal["gpu_compute"] = "gpu_compute"
    status: JobStatus
    iteration_number: int


class OptimizationCandidateOut(BaseModel):
    id: UUID
    rank: int
    candidate_code: str
    ingredient_shares: dict[str, float]
    mass_sum_pct: float
    process_params: dict[str, float]
    predictions: dict[str, PredictionIntervalOut]
    compliance: dict[str, GoalComplianceStatus]
    cost_per_ton_rub: float
    savings_rub_per_ton: float | None
    savings_pct: float | None
    ood_status: OodStatus
    ood_distance: float
    feedback_batch_id: UUID | None
    feature_contributions: dict[str, dict[str, float]] = Field(default_factory=dict)


class ParetoPointOut(BaseModel):
    candidate_id: str
    is_baseline: bool
    cost_per_ton_rub: float
    primary_property_name: str
    primary_property_value: float
    ood_status: OodStatus


class OptimizationRunSummaryOut(BaseModel):
    id: UUID
    project_id: UUID
    job_id: UUID | None
    retrotest_run_id: UUID | None
    parent_run_id: UUID | None
    iteration_number: int
    baseline_batch_id: UUID | None
    baseline_cost_per_ton_rub: float | None
    n_candidates: int
    alpha: float
    compute_backend: ComputeBackendMode
    actual_engine: str | None = None
    model_version: str | None
    status: JobStatus
    n_training_samples: int
    candidate_count: int
    feedback_count: int
    best_savings_rub_per_ton: float | None = None
    best_savings_pct: float | None = None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class WhatIfPredictRequest(BaseModel):
    ingredient_shares: dict[str, float]
    process_params: dict[str, float] = Field(default_factory=dict)
    baseline_batch_id: UUID | None = None
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)


class WhatIfPropertyPredictionOut(BaseModel):
    y_hat: float
    y_low: float
    y_high: float
    alpha: float
    status: WhatIfComplianceStatus


class WhatIfPredictResponse(BaseModel):
    predictions: dict[str, WhatIfPropertyPredictionOut]
    cost_per_ton_rub: float
    savings_vs_baseline_rub: float | None
    savings_pct: float | None = None
    ood_status: OodStatus
    ood_distance: float
    constraint_violations: list[str]
    feature_contributions: dict[str, dict[str, float]]
    actual_engine: str
    cache_hit: bool = False


class OptimizationRunDetailOut(OptimizationRunSummaryOut):
    warnings: list[str]
    pareto_points: list[ParetoPointOut]
    candidates: list[OptimizationCandidateOut]
    retrotest_metrics: list[RetrotestMetricOut]
    primary_property_name: str | None


class ActiveLearningFeedbackItemCreate(BaseModel):
    candidate_code: str = Field(min_length=1)
    experiment_date: date | None = None
    measured_properties: dict[str, float | str | None]
    actual_process_params: dict[str, float | None] = Field(default_factory=dict)
    technologist_note: str | None = None


class ActiveLearningFeedbackRequest(BaseModel):
    items: list[ActiveLearningFeedbackItemCreate] = Field(min_length=1)
    trigger_next_iteration: bool = False


class ActiveLearningFeedbackOut(BaseModel):
    recorded_batches: int
    batch_ids: list[UUID]
    linked_candidate_codes: list[str]
    next_run: OptimizationRunAcceptedOut | None = None


# --- Cold-Start Design of Experiments (DoE) ---


class DoeGenerateRequest(BaseModel):
    n_experiments: int = Field(default=12, ge=8, le=30)
    random_seed: int = Field(default=42, ge=0)


class DoeExperimentPointOut(BaseModel):
    run_order: int = Field(ge=1)
    experiment_code: str
    ingredient_shares: dict[str, float]
    mass_sum_pct: float
    process_params: dict[str, float] = Field(default_factory=dict)
    cost_per_ton_rub: float
    min_dist_to_others: float


class DoeGenerateResponse(BaseModel):
    n_experiments: int
    experiments: list[DoeExperimentPointOut]
    min_pairwise_distance: float
    mean_nearest_neighbor_distance: float
    space_filling_score: float
    warnings: list[str] = Field(default_factory=list)


# --- Demo Templates & Benchmark Projects (Stage 3.5) ---


class DemoTemplateOut(BaseModel):
    template_id: str
    title: str
    vertical: str
    vertical_label_ru: str
    description: str
    data_provenance: DataProvenance
    source_name: str
    source_url: str | None
    license: str
    n_batches_demo: int
    n_batches_full: int
    ingredient_count: int
    target_names: list[str]
    has_forbidden_pairs: bool
    highlights: list[str]
    normalization_note: str
    tags: list[str]


class CreateDemoProjectRequest(BaseModel):
    project_name: str | None = Field(default=None, max_length=255)
    run_retrotest: bool = True
    run_optimization: bool = True
    retrotest_mode: SplitMode = "kfold"
    n_candidates: int = Field(default=8, ge=5, le=15)


class CreateDemoProjectResponse(BaseModel):
    project: ProjectOut
    template_id: str
    data_provenance: DataProvenance
    imported_ingredients: int
    imported_batches: int
    imported_targets: int
    retrotest_run: RetrotestRunAcceptedOut | None = None
    optimization_run: OptimizationRunAcceptedOut | None = None


# --- Molecular Design Engine (Stage 4 / Core 2) ---


class CustomQsarModelOut(BaseModel):
    model_id: str
    property_name: str
    target_column: str
    smiles_column: str
    unit: str | None = None
    alpha: float
    n_samples: int
    n_unique_inchikeys: int
    cv_r2: float
    cv_mae: float
    cv_rmse: float
    cv_picp: float
    created_at: str


class CustomQsarPredictionOut(BaseModel):
    property_name: str
    unit: str | None = None
    interval: ConformalInterval
    max_tanimoto: float
    ood_status: EsolOodStatus


class MoleculeValidateApiRequest(MoleculeValidateRequest):
    project_id: UUID | None = None


class MolecularDesignRunCreateRequest(BaseModel):
    seed_smiles: list[str] = Field(min_length=1)
    n_candidates: int = Field(default=8, ge=1, le=50)
    target_constraints: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    excluded_smiles: list[str] = Field(default_factory=list)
    apply_pains_filter: bool = True
    apply_brenk_filter: bool = False
    min_tanimoto: float = Field(default=0.20, ge=0.0, le=1.0)
    max_tanimoto: float = Field(default=0.90, ge=0.0, le=1.0)
    novelty_tanimoto_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    max_sa_score: float = Field(default=6.0, ge=1.0, le=10.0)
    alpha: float = Field(default=0.10, gt=0.0, lt=0.5)

    @field_validator("seed_smiles")
    @classmethod
    def _clean_seed_smiles(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("seed_smiles must not contain empty strings.")
            cleaned.append(stripped)
        return cleaned

    @field_validator("excluded_smiles")
    @classmethod
    def _clean_excluded_smiles(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]

    @field_validator("target_constraints")
    @classmethod
    def _validate_target_constraints(
        cls,
        value: dict[str, tuple[float | None, float | None]],
    ) -> dict[str, tuple[float | None, float | None]]:
        for prop_name, (low, high) in value.items():
            if not prop_name.strip():
                raise ValueError("target_constraints property names must not be empty.")
            if low is not None and high is not None and low > high:
                raise ValueError(
                    f"target_constraints['{prop_name}'] lower bound ({low}) "
                    f"must be <= upper bound ({high})."
                )
        return value

    @model_validator(mode="after")
    def _validate_tanimoto_window(self) -> MolecularDesignRunCreateRequest:
        if self.min_tanimoto > self.max_tanimoto:
            raise ValueError(
                f"min_tanimoto ({self.min_tanimoto}) must be <= max_tanimoto ({self.max_tanimoto})."
            )
        return self


class MolecularDesignRunSummaryOut(BaseModel):
    id: UUID
    project_id: UUID
    job_id: UUID | None
    status: JobStatus
    compute_backend: ComputeBackendMode
    actual_engine: str | None = None
    model_version: str | None
    seed_smiles: list[str]
    n_candidates: int
    candidate_count: int
    solved_count: int
    apply_pains_filter: bool
    apply_brenk_filter: bool
    min_tanimoto: float
    max_tanimoto: float
    novelty_tanimoto_threshold: float
    max_sa_score: float
    esol_cv_r2: float | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class MolecularCandidateOut(BaseModel):
    id: UUID
    run_id: UUID
    rank: int
    candidate_code: str
    canonical_smiles: str
    inchikey: str
    svg_markup: str
    descriptors: MoleculeDescriptors | None
    predicted_properties: dict[str, ConformalInterval]
    pains_alerts: list[str]
    brenk_alerts: list[str]
    tanimoto_to_seed: float | None
    max_tanimoto_excluded: float | None
    max_tanimoto_esol: float | None = None
    esol_ood_status: EsolOodStatus | None = None
    custom_qsar_predictions: dict[str, CustomQsarPredictionOut] = Field(default_factory=dict)
    novelty_passed: bool
    is_solved: bool
    synthesis_steps: int | None
    precursors: list[str]
    precursor_cost_rub_per_kg: float | None = None
    route_tree: RetrosynthesisNode | None
    composite_score: float
    created_at: datetime


class MolecularDesignRunDetailOut(MolecularDesignRunSummaryOut):
    excluded_smiles: list[str]
    target_constraints: dict[str, tuple[float | None, float | None]]
    warnings: list[str]
    candidates: list[MolecularCandidateOut]


class MolecularDesignStartResponse(BaseModel):
    run: MolecularDesignRunSummaryOut
    job_id: UUID
    status: JobStatus
