"""Formulation Engine (Core 1) domain schemas, validators, and invariants."""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml_core.schemas.common import (
    GoalComplianceStatus,
    OODStatus,
    OptimizationDirection,
    SplitMode,
)

DEFAULT_MASS_BALANCE_EPSILON = 0.5
_MASS_SUM_CONSISTENCY_TOL = 1e-3


def compute_cost_per_ton(
    shares_pct: dict[str, float],
    prices_rub_per_kg: dict[str, float],
) -> float:
    """Compute formulation raw-material cost in RUB per metric ton.

    Implements the domain invariant from ``docs/03_domain_invariants.md``:
    ``cost_per_ton = sum((x_i / 100.0) * price_per_kg_i * 1000.0)``.
    """
    total = 0.0
    for code, share in shares_pct.items():
        if not math.isfinite(share) or share < 0.0:
            raise ValueError(
                f"Ingredient '{code}' share must be a finite non-negative number, got {share}."
            )
        if code not in prices_rub_per_kg:
            raise KeyError(f"Missing price in prices_rub_per_kg for ingredient '{code}'.")
        price = prices_rub_per_kg[code]
        if not math.isfinite(price) or price < 0.0:
            raise ValueError(
                f"Ingredient '{code}' price must be a finite non-negative number, got {price}."
            )
        total += (share / 100.0) * price * 1000.0
    return total


class IngredientConstraintSchema(BaseModel):
    """Raw material bounds and pricing constraints for simplex optimization."""

    model_config = ConfigDict(extra="forbid")

    canonical_code: str = Field(min_length=1)
    price_rub_per_kg: float = Field(ge=0.0)
    min_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    max_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    category: str | None = None
    is_import_replaced: bool = False
    properties: dict[str, float] = Field(default_factory=dict)

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for raw_key, raw_val in value.items():
            key = raw_key.strip()
            if not key:
                raise ValueError(
                    "IngredientConstraintSchema.properties keys must be non-empty after stripping."
                )
            if key in cleaned:
                raise ValueError(
                    f"IngredientConstraintSchema.properties contains duplicate key '{key}'."
                )
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(
                    f"IngredientConstraintSchema.properties['{key}'] must be finite "
                    f"(got {raw_val})."
                )
            cleaned[key] = val
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self) -> IngredientConstraintSchema:
        if not (0.0 <= self.min_pct <= self.max_pct <= 100.0):
            raise ValueError(
                f"Bounds must satisfy 0 <= min_pct <= max_pct <= 100 "
                f"(got min_pct={self.min_pct}, max_pct={self.max_pct})."
            )
        return self


class ForbiddenPairSchema(BaseModel):
    """Hard constraint forbidding two incompatible ingredients in the same batch."""

    model_config = ConfigDict(extra="forbid")

    ingredient_a_code: str = Field(min_length=1)
    ingredient_b_code: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_distinct_pair(self) -> ForbiddenPairSchema:
        if self.ingredient_a_code == self.ingredient_b_code:
            raise ValueError(
                "ForbiddenPairSchema requires two distinct ingredient codes "
                f"(got '{self.ingredient_a_code}' for both)."
            )
        return self


class GroupConstraintSchema(BaseModel):
    """Sum-share bounds across a named group of ingredients (e.g., total fillers)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    ingredient_codes: list[str] = Field(min_length=1)
    min_sum_pct: float = Field(ge=0.0, le=100.0)
    max_sum_pct: float = Field(ge=0.0, le=100.0)

    @field_validator("ingredient_codes")
    @classmethod
    def _validate_codes(cls, value: list[str]) -> list[str]:
        if any(not code.strip() for code in value):
            raise ValueError("GroupConstraintSchema.ingredient_codes must not contain blank items.")
        if len(set(value)) != len(value):
            raise ValueError("GroupConstraintSchema.ingredient_codes must be unique.")
        return value

    @model_validator(mode="after")
    def _validate_sum_bounds(self) -> GroupConstraintSchema:
        if not (0.0 <= self.min_sum_pct <= self.max_sum_pct <= 100.0):
            raise ValueError(
                f"Group bounds must satisfy 0 <= min_sum_pct <= max_sum_pct <= 100 "
                f"(got min_sum_pct={self.min_sum_pct}, max_sum_pct={self.max_sum_pct})."
            )
        return self


class RatioConstraintSchema(BaseModel):
    """Hard linear ratio constraint between two ingredients: ``min_ratio <= A / B <= max_ratio``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    numerator_code: str = Field(min_length=1)
    denominator_code: str = Field(min_length=1)
    min_ratio: float | None = Field(default=None, ge=0.0)
    max_ratio: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_ratio_bounds(self) -> RatioConstraintSchema:
        num = self.numerator_code.strip()
        den = self.denominator_code.strip()
        if not num or not den:
            raise ValueError(
                "RatioConstraintSchema numerator_code and denominator_code must not be blank."
            )
        if num == den:
            raise ValueError(
                "RatioConstraintSchema requires distinct numerator_code and denominator_code "
                f"(got '{num}' for both)."
            )
        if self.min_ratio is None and self.max_ratio is None:
            raise ValueError(
                f"RatioConstraintSchema '{self.name}' must specify min_ratio and/or max_ratio."
            )
        if self.min_ratio is not None and not math.isfinite(self.min_ratio):
            raise ValueError(f"RatioConstraintSchema '{self.name}' min_ratio must be finite.")
        if self.max_ratio is not None and not math.isfinite(self.max_ratio):
            raise ValueError(f"RatioConstraintSchema '{self.name}' max_ratio must be finite.")
        if (
            self.min_ratio is not None
            and self.max_ratio is not None
            and self.min_ratio > self.max_ratio
        ):
            raise ValueError(
                f"RatioConstraintSchema '{self.name}' min_ratio ({self.min_ratio}) "
                f"must be <= max_ratio ({self.max_ratio})."
            )
        return self


class ProcessParamBoundsSchema(BaseModel):
    """Hard bounds for a continuous manufacturing process parameter (e.g., extrusion temp)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    min_value: float | None = None
    max_value: float | None = None
    unit: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> ProcessParamBoundsSchema:
        if self.min_value is not None and not math.isfinite(self.min_value):
            raise ValueError(f"ProcessParamBoundsSchema.min_value must be finite ({self.name}).")
        if self.max_value is not None and not math.isfinite(self.max_value):
            raise ValueError(f"ProcessParamBoundsSchema.max_value must be finite ({self.name}).")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"ProcessParamBoundsSchema '{self.name}' min_value ({self.min_value}) "
                f"must be <= max_value ({self.max_value})."
            )
        return self


class TargetSpecSchema(BaseModel):
    """GOST/TU target specification for an optimization objective."""

    model_config = ConfigDict(extra="forbid")

    property_name: str = Field(min_length=1)
    unit: str | None = None
    min_limit: float | None = None
    max_limit: float | None = None
    direction: OptimizationDirection
    is_cost_target: bool = False

    @model_validator(mode="after")
    def _validate_limits(self) -> TargetSpecSchema:
        if (
            self.min_limit is not None
            and self.max_limit is not None
            and self.min_limit > self.max_limit
        ):
            raise ValueError(
                f"TargetSpecSchema min_limit ({self.min_limit}) must be <= "
                f"max_limit ({self.max_limit})."
            )
        return self


class PropertyPredictionInterval(BaseModel):
    """Conformal prediction interval (MAPIE-compatible) for a single target property."""

    model_config = ConfigDict(extra="forbid")

    y_hat: float
    y_low: float
    y_high: float
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_interval(self) -> PropertyPredictionInterval:
        if not (
            math.isfinite(self.y_low) and math.isfinite(self.y_hat) and math.isfinite(self.y_high)
        ):
            raise ValueError("Prediction interval bounds and point estimate must be finite.")
        if not (self.y_low <= self.y_hat <= self.y_high):
            raise ValueError(
                "Prediction interval must satisfy y_low <= y_hat <= y_high "
                f"(got y_low={self.y_low}, y_hat={self.y_hat}, y_high={self.y_high})."
            )
        return self


class FormulationSampleSchema(BaseModel):
    """De-identified historical laboratory batch (numeric/canonical codes only, zero PII)."""

    model_config = ConfigDict(extra="forbid")

    sample_index: int = Field(ge=0)
    experiment_date: date | None = None
    ingredient_shares: dict[str, float]
    process_params: dict[str, float | None] = Field(default_factory=dict)
    targets: dict[str, float | None] = Field(default_factory=dict)
    mass_sum_pct: float = Field(ge=0.0)
    mass_balance_error: bool = False
    outlier_suspect: bool = False
    passed_spec: bool | None = None

    @field_validator("ingredient_shares")
    @classmethod
    def _validate_shares(cls, value: dict[str, float]) -> dict[str, float]:
        for code, share in value.items():
            if not code.strip():
                raise ValueError("Ingredient canonical code must not be empty.")
            if not math.isfinite(share) or share < 0.0:
                raise ValueError(
                    f"Ingredient '{code}' share must be finite and >= 0 (got {share})."
                )
        return value


class RetrotestRequest(BaseModel):
    """De-identified numeric matrix payload for blind retrotesting."""

    model_config = ConfigDict(extra="forbid")

    feature_names: list[str] = Field(min_length=1)
    target_names: list[str] = Field(min_length=1)
    X: list[list[float | None]]
    y: dict[str, list[float | None]]
    censored_masks: dict[str, list[bool]] | None = None
    censored_directions: dict[str, list[Literal["lt", "gt"] | None]] | None = None
    dates: list[date | None] | None = None
    mode: SplitMode = SplitMode.KFOLD
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    n_splits: int = Field(default=5, ge=2, le=20)
    ingredient_properties: dict[str, dict[str, float]] | None = None

    @field_validator("ingredient_properties")
    @classmethod
    def _validate_ingredient_properties(
        cls,
        value: dict[str, dict[str, float]] | None,
    ) -> dict[str, dict[str, float]] | None:
        if value is None:
            return None
        cleaned_outer: dict[str, dict[str, float]] = {}
        for raw_code, raw_props in value.items():
            code = raw_code.strip()
            if not code:
                raise ValueError(
                    "RetrotestRequest.ingredient_properties ingredient codes must not be empty."
                )
            cleaned_props: dict[str, float] = {}
            for raw_k, raw_v in raw_props.items():
                key = raw_k.strip()
                if not key:
                    raise ValueError(
                        f"RetrotestRequest.ingredient_properties['{code}'] contains blank key."
                    )
                val = float(raw_v)
                if not math.isfinite(val):
                    raise ValueError(
                        f"RetrotestRequest.ingredient_properties['{code}']['{key}'] "
                        f"must be finite (got {raw_v})."
                    )
                cleaned_props[key] = val
            cleaned_outer[code] = cleaned_props
        return cleaned_outer

    @model_validator(mode="after")
    def _validate_matrix_consistency(self) -> RetrotestRequest:
        n_rows = len(self.X)
        if n_rows < 5:
            raise ValueError(f"RetrotestRequest requires at least 5 rows in X (got {n_rows}).")

        n_features = len(self.feature_names)
        if len(set(self.feature_names)) != n_features:
            raise ValueError("RetrotestRequest.feature_names must be unique.")

        for row_idx, row in enumerate(self.X):
            if len(row) != n_features:
                raise ValueError(
                    f"Row {row_idx} in X has width {len(row)}, expected {n_features}."
                )
            for col_idx, val in enumerate(row):
                if val is not None and not math.isfinite(val):
                    raise ValueError(
                        f"Row {row_idx}, col {col_idx} in X contains non-finite value."
                    )

        if len(set(self.target_names)) != len(self.target_names):
            raise ValueError("RetrotestRequest.target_names must be unique.")

        valid_target_set = set(self.target_names)
        missing_targets = [name for name in self.target_names if name not in self.y]
        if missing_targets:
            raise ValueError(f"Targets missing from y mapping: {missing_targets}.")

        for target_name, values in self.y.items():
            if len(values) != n_rows:
                raise ValueError(
                    f"Target '{target_name}' has length {len(values)}, expected {n_rows}."
                )
            for idx, val in enumerate(values):
                if val is not None and not math.isfinite(val):
                    raise ValueError(
                        f"Target '{target_name}' contains non-finite value at row {idx}."
                    )

        if self.censored_masks is not None:
            for target_name, mask in self.censored_masks.items():
                if target_name not in valid_target_set:
                    raise ValueError(
                        f"censored_masks contains unknown target '{target_name}'; "
                        f"expected one of {self.target_names}."
                    )
                if len(mask) != n_rows:
                    raise ValueError(
                        f"censored_masks['{target_name}'] has length {len(mask)}, "
                        f"expected {n_rows}."
                    )

        if self.censored_directions is not None:
            for target_name, dirs in self.censored_directions.items():
                if target_name not in valid_target_set:
                    raise ValueError(
                        f"censored_directions contains unknown target '{target_name}'; "
                        f"expected one of {self.target_names}."
                    )
                if len(dirs) != n_rows:
                    raise ValueError(
                        f"censored_directions['{target_name}'] has length {len(dirs)}, "
                        f"expected {n_rows}."
                    )

        if self.dates is not None and len(self.dates) != n_rows:
            raise ValueError(f"dates has length {len(self.dates)}, expected {n_rows}.")

        if self.mode == SplitMode.KFOLD and self.n_splits > n_rows:
            raise ValueError(
                f"n_splits ({self.n_splits}) cannot exceed number of rows ({n_rows})."
            )

        return self


class RetrotestPredictionPoint(BaseModel):
    """Single out-of-sample actual-vs-predicted point from blind retrotesting."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    y_true: float
    y_pred: PropertyPredictionInterval
    ood_status: OODStatus | None = None
    ood_distance: float | None = Field(default=None, ge=0.0)
    is_censored: bool = False

    @model_validator(mode="after")
    def _validate_finite_fields(self) -> RetrotestPredictionPoint:
        if not math.isfinite(self.y_true):
            raise ValueError(f"y_true must be finite (got {self.y_true}).")
        if self.ood_distance is not None and not math.isfinite(self.ood_distance):
            raise ValueError(f"ood_distance must be finite (got {self.ood_distance}).")
        return self


class OODSummarySchema(BaseModel):
    """Out-of-distribution threshold and domain coverage summary for a retrotest run."""

    model_config = ConfigDict(extra="forbid")

    p90_threshold: float = Field(ge=0.0)
    p97_threshold: float = Field(ge=0.0)
    in_domain_count: int = Field(ge=0)
    borderline_count: int = Field(ge=0)
    ood_high_risk_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> OODSummarySchema:
        if not (math.isfinite(self.p90_threshold) and math.isfinite(self.p97_threshold)):
            raise ValueError("OOD thresholds p90_threshold and p97_threshold must be finite.")
        if self.p97_threshold < self.p90_threshold:
            raise ValueError(
                f"OOD p97_threshold ({self.p97_threshold}) must be >= "
                f"p90_threshold ({self.p90_threshold})."
            )
        return self


class RetrotestMetricRow(BaseModel):
    """Aggregated blind retrotest quality metrics for one target property."""

    model_config = ConfigDict(extra="forbid")

    property_name: str = Field(min_length=1)
    r2: float
    mae: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    picp: float = Field(ge=0.0, le=1.0)
    baseline_r2: float
    baseline_mae: float = Field(ge=0.0)
    n_evaluated: int = Field(ge=1)


class RetrotestResponse(BaseModel):
    """Complete blind retrotesting report across all requested targets."""

    model_config = ConfigDict(extra="forbid")

    mode: SplitMode
    alpha: float = Field(gt=0.0, lt=1.0)
    model_version: str = Field(min_length=1)
    actual_engine: str = Field(default="catboost_et_hgb_cpu", min_length=1)
    metrics: list[RetrotestMetricRow]
    predictions: dict[str, list[RetrotestPredictionPoint]]
    ood_summary: OODSummarySchema | None = None
    warnings: list[str] = Field(default_factory=list)
    split_strategy_applied: str = Field(default="kfold", min_length=1)
    n_unique_formulations: int | None = Field(default=None, ge=1)
    duplicate_formulation_rows: int = Field(default=0, ge=0)
    overlap_formulations_pct: float | None = Field(default=None, ge=0.0, le=100.0)


class OptimizeRequest(BaseModel):
    """De-identified optimization request for multi-objective Pareto candidate generation."""

    model_config = ConfigDict(extra="forbid")

    ingredients: list[IngredientConstraintSchema] = Field(min_length=1)
    forbidden_pairs: list[ForbiddenPairSchema] = Field(default_factory=list)
    group_constraints: list[GroupConstraintSchema] = Field(default_factory=list)
    ratio_constraints: list[RatioConstraintSchema] = Field(default_factory=list)
    targets: list[TargetSpecSchema] = Field(min_length=1)
    historical_samples: list[FormulationSampleSchema] = Field(min_length=1)
    baseline_cost_per_ton_rub: float | None = Field(default=None, ge=0.0)
    baseline_ingredient_shares: dict[str, float] | None = None
    baseline_process_params: dict[str, float | None] | None = None
    n_candidates: int = Field(default=10, ge=5, le=15)
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    mass_balance_epsilon: float = Field(default=DEFAULT_MASS_BALANCE_EPSILON, gt=0.0, le=5.0)
    process_param_bounds: list[ProcessParamBoundsSchema] = Field(default_factory=list)
    random_seed: int = Field(default=42, ge=0)
    candidate_id_prefix: str = Field(default="FS-2026", min_length=1)
    primary_property_name: str | None = None

    @model_validator(mode="after")
    def _validate_simplex_feasibility(self) -> OptimizeRequest:
        codes = [item.canonical_code for item in self.ingredients]
        if len(set(codes)) != len(codes):
            raise ValueError("OptimizeRequest.ingredients canonical_code values must be unique.")

        proc_names = [item.name for item in self.process_param_bounds]
        if len(set(proc_names)) != len(proc_names):
            raise ValueError("OptimizeRequest.process_param_bounds name values must be unique.")

        min_total = sum(item.min_pct for item in self.ingredients)
        max_total = sum(item.max_pct for item in self.ingredients)
        if min_total > 100.0 + self.mass_balance_epsilon:
            raise ValueError(
                f"Infeasible simplex bounds: sum(min_pct)={min_total:.3f}% exceeds "
                f"100% + epsilon ({100.0 + self.mass_balance_epsilon:.3f}%)."
            )
        if max_total < 100.0 - self.mass_balance_epsilon:
            raise ValueError(
                f"Infeasible simplex bounds: sum(max_pct)={max_total:.3f}% is below "
                f"100% - epsilon ({100.0 - self.mass_balance_epsilon:.3f}%)."
            )
        return self


class CandidateFormulation(BaseModel):
    """Single recommended candidate formulation obeying the 100% simplex invariant."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    candidate_id: str = Field(min_length=1)
    ingredient_shares: dict[str, float]
    mass_sum_pct: float
    process_params: dict[str, float] = Field(default_factory=dict)
    predictions: dict[str, PropertyPredictionInterval]
    compliance: dict[str, GoalComplianceStatus]
    cost_per_ton_rub: float = Field(ge=0.0)
    savings_rub_per_ton: float | None = None
    savings_pct: float | None = None
    ood_status: OODStatus
    ood_distance: float = Field(ge=0.0)
    feature_contributions: dict[str, dict[str, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_simplex_and_shares(self) -> CandidateFormulation:
        if not self.ingredient_shares:
            raise ValueError("CandidateFormulation.ingredient_shares must not be empty.")
        for code, share in self.ingredient_shares.items():
            if not math.isfinite(share) or not (0.0 <= share <= 100.0):
                raise ValueError(
                    f"Candidate '{self.candidate_id}' ingredient '{code}' share "
                    f"must satisfy 0 <= x <= 100 (got {share})."
                )
        computed_sum = sum(self.ingredient_shares.values())
        if abs(self.mass_sum_pct - computed_sum) > _MASS_SUM_CONSISTENCY_TOL:
            raise ValueError(
                f"Candidate '{self.candidate_id}' mass_sum_pct ({self.mass_sum_pct:.4f}) "
                f"does not match sum(ingredient_shares) ({computed_sum:.4f})."
            )
        if abs(self.mass_sum_pct - 100.0) > DEFAULT_MASS_BALANCE_EPSILON:
            raise ValueError(
                f"Candidate '{self.candidate_id}' violates mass balance invariant: "
                f"mass_sum_pct={self.mass_sum_pct:.4f}% is outside 100.0 +/- "
                f"{DEFAULT_MASS_BALANCE_EPSILON}%."
            )
        return self


class OptimizeResponse(BaseModel):
    """Output payload of multi-objective candidate optimization."""

    model_config = ConfigDict(extra="forbid")

    model_version: str = Field(min_length=1)
    actual_engine: str = Field(default="catboost_pareto_cpu", min_length=1)
    n_training_samples: int = Field(ge=1)
    candidates: list[CandidateFormulation]
    warnings: list[str] = Field(default_factory=list)


class DoeRequest(BaseModel):
    """Cold-start Design of Experiments (DoE) request for constrained simplex space-filling."""

    model_config = ConfigDict(extra="forbid")

    ingredients: list[IngredientConstraintSchema] = Field(min_length=1)
    forbidden_pairs: list[ForbiddenPairSchema] = Field(default_factory=list)
    group_constraints: list[GroupConstraintSchema] = Field(default_factory=list)
    ratio_constraints: list[RatioConstraintSchema] = Field(default_factory=list)
    process_param_bounds: list[ProcessParamBoundsSchema] = Field(default_factory=list)
    n_experiments: int = Field(default=12, ge=8, le=30)
    mass_balance_epsilon: float = Field(default=DEFAULT_MASS_BALANCE_EPSILON, gt=0.0, le=5.0)
    random_seed: int = Field(default=42, ge=0)
    experiment_id_prefix: str = Field(default="DOE-2026", min_length=1)

    @model_validator(mode="after")
    def _validate_simplex_feasibility(self) -> DoeRequest:
        codes = [item.canonical_code for item in self.ingredients]
        if len(set(codes)) != len(codes):
            raise ValueError("DoeRequest.ingredients canonical_code values must be unique.")

        proc_names = [item.name for item in self.process_param_bounds]
        if len(set(proc_names)) != len(proc_names):
            raise ValueError("DoeRequest.process_param_bounds name values must be unique.")

        min_total = sum(item.min_pct for item in self.ingredients)
        max_total = sum(item.max_pct for item in self.ingredients)
        if min_total > 100.0 + self.mass_balance_epsilon:
            raise ValueError(
                f"Infeasible simplex bounds: sum(min_pct)={min_total:.3f}% exceeds "
                f"100% + epsilon ({100.0 + self.mass_balance_epsilon:.3f}%)."
            )
        if max_total < 100.0 - self.mass_balance_epsilon:
            raise ValueError(
                f"Infeasible simplex bounds: sum(max_pct)={max_total:.3f}% is below "
                f"100% - epsilon ({100.0 - self.mass_balance_epsilon:.3f}%)."
            )
        return self


class DoeExperimentPoint(BaseModel):
    """Single cold-start DoE formulation experiment obeying the 100% simplex invariant."""

    model_config = ConfigDict(extra="forbid")

    run_order: int = Field(ge=1)
    experiment_code: str = Field(min_length=1)
    ingredient_shares: dict[str, float]
    mass_sum_pct: float
    process_params: dict[str, float] = Field(default_factory=dict)
    cost_per_ton_rub: float = Field(ge=0.0)
    min_dist_to_others: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_simplex_and_shares(self) -> DoeExperimentPoint:
        if not self.ingredient_shares:
            raise ValueError("DoeExperimentPoint.ingredient_shares must not be empty.")
        for code, share in self.ingredient_shares.items():
            if not math.isfinite(share) or not (0.0 <= share <= 100.0):
                raise ValueError(
                    f"Experiment '{self.experiment_code}' ingredient '{code}' share "
                    f"must satisfy 0 <= x <= 100 (got {share})."
                )
        computed_sum = sum(self.ingredient_shares.values())
        if abs(self.mass_sum_pct - computed_sum) > _MASS_SUM_CONSISTENCY_TOL:
            raise ValueError(
                f"Experiment '{self.experiment_code}' mass_sum_pct ({self.mass_sum_pct:.4f}) "
                f"does not match sum(ingredient_shares) ({computed_sum:.4f})."
            )
        if abs(self.mass_sum_pct - 100.0) > DEFAULT_MASS_BALANCE_EPSILON:
            raise ValueError(
                f"Experiment '{self.experiment_code}' violates mass balance invariant: "
                f"mass_sum_pct={self.mass_sum_pct:.4f}% is outside 100.0 +/- "
                f"{DEFAULT_MASS_BALANCE_EPSILON}%."
            )
        return self


class DoeResponse(BaseModel):
    """Output payload of Cold-Start Design of Experiments (Maximin Space-Filling)."""

    model_config = ConfigDict(extra="forbid")

    n_experiments: int = Field(ge=1)
    experiments: list[DoeExperimentPoint]
    min_pairwise_distance: float = Field(ge=0.0)
    mean_nearest_neighbor_distance: float = Field(ge=0.0)
    space_filling_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
