"""Fast single-formulation What-If surrogate predictor with MAPIE intervals, OOD, and attributions.

Designed for in-memory LRU caching inside the API process so interactive slider adjustments
return conformal intervals, GOST/TU status (PASS/RISK/FAIL), OOD status, hard constraint
checks (including ratio constraints), and per-ingredient contributions in < 200 ms.

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, or ``botorch`` at module load time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ml_core.contracts.errors import ComputeBackendError
from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.constraints import (
    resolve_process_param_bounds,
    validate_candidate_constraints,
)
from ml_core.formulation.descriptors import (
    augment_feature_matrix_with_descriptors,
    resolve_eligible_mixture_properties,
)
from ml_core.formulation.ensemble import build_formulation_pipeline
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.physics import is_non_negative_physical_property
from ml_core.formulation.retrotest import compute_formulation_groups
from ml_core.schemas.common import OODStatus
from ml_core.schemas.formulation import (
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    ProcessParamBoundsSchema,
    PropertyPredictionInterval,
    RatioConstraintSchema,
    TargetSpecSchema,
    compute_cost_per_ton,
)

WhatIfComplianceStatus = Literal["PASS", "RISK", "FAIL"]

_MIN_FIT_SAMPLES = 3
_LIMIT_TOL = 1e-9
_ACTIVE_SHARE_EPS = 1e-6


@dataclass(slots=True)
class FormulationWhatIfModel:
    """Cached fitted multi-target surrogate ensemble + OOD detector for instant What-If queries."""

    ingredient_codes: list[str]
    proc_names: list[str]
    non_cost_targets: list[TargetSpecSchema]
    predictors: dict[str, MapieConformalPredictor]
    ood_detector: LedoitWolfKnnOODDetector
    hist_medians: NDArray[np.float64]
    alpha: float
    actual_engine: str
    ingredient_properties: dict[str, dict[str, float]] = field(default_factory=dict)
    eligible_prop_names: list[str] = field(default_factory=list)


@dataclass(slots=True)
class WhatIfPropertyResult:
    """Single predicted target property with 90% conformal interval and PASS/RISK/FAIL status."""

    interval: PropertyPredictionInterval
    status: WhatIfComplianceStatus


@dataclass(slots=True)
class WhatIfPredictionResult:
    """Complete fast What-If evaluation for one hypothetical formulation."""

    predictions: dict[str, WhatIfPropertyResult]
    cost_per_ton_rub: float
    savings_vs_baseline_rub: float | None
    savings_pct: float | None
    ood_status: OODStatus
    ood_distance: float
    constraint_violations: list[str]
    feature_contributions: dict[str, dict[str, float]]
    actual_engine: str


def _classify_what_if_status(
    spec: TargetSpecSchema,
    y_hat: float,
    y_low: float,
    y_high: float,
) -> WhatIfComplianceStatus:
    """Classify PASS (full interval in spec), FAIL (point outside spec), or RISK (interval edge)."""
    if spec.min_limit is not None and y_hat < spec.min_limit - _LIMIT_TOL:
        return "FAIL"
    if spec.max_limit is not None and y_hat > spec.max_limit + _LIMIT_TOL:
        return "FAIL"
    if spec.min_limit is not None and y_low < spec.min_limit - _LIMIT_TOL:
        return "RISK"
    if spec.max_limit is not None and y_high > spec.max_limit + _LIMIT_TOL:
        return "RISK"
    return "PASS"


def fit_what_if_model(
    *,
    ingredients: Sequence[IngredientConstraintSchema],
    targets: Sequence[TargetSpecSchema],
    historical_samples: Sequence[FormulationSampleSchema],
    process_param_bounds: Sequence[ProcessParamBoundsSchema] = (),
    alpha: float = 0.10,
    random_seed: int = 42,
) -> FormulationWhatIfModel:
    """Fit multi-target CPU surrogate ensemble + MAPIE CV+ + Ledoit-Wolf OOD for What-If."""
    if len(historical_samples) < _MIN_FIT_SAMPLES:
        raise ComputeBackendError(
            f"What-If model requires at least {_MIN_FIT_SAMPLES} historical samples, "
            f"got {len(historical_samples)}."
        )

    non_cost_targets = [t for t in targets if not t.is_cost_target]
    if not non_cost_targets:
        raise ComputeBackendError("At least one non-cost target is required for What-If.")

    ingredient_codes = [ing.canonical_code for ing in ingredients]
    ing_props: dict[str, dict[str, float]] = {
        ing.canonical_code: dict(ing.properties) for ing in ingredients if ing.properties
    }
    eligible_props = resolve_eligible_mixture_properties(ingredient_codes, ing_props)
    ing_col_indices = list(range(len(ingredient_codes)))

    resolved_proc = resolve_process_param_bounds(historical_samples, process_param_bounds)
    proc_names = list(resolved_proc.keys())

    x_hist_rows: list[list[float]] = []
    for sample in historical_samples:
        row_vals = [float(sample.ingredient_shares.get(code, 0.0)) for code in ingredient_codes]
        for p_name in proc_names:
            raw_p = sample.process_params.get(p_name)
            row_vals.append(
                float(raw_p) if (raw_p is not None and math.isfinite(raw_p)) else math.nan
            )
        x_hist_rows.append(row_vals)
    x_hist_base = np.asarray(x_hist_rows, dtype=np.float64)
    x_hist, _ = augment_feature_matrix_with_descriptors(
        x_hist_base,
        ing_col_indices,
        ingredient_codes,
        ing_props,
        prop_names=eligible_props,
    )

    hist_medians = np.nanmedian(x_hist, axis=0)
    hist_medians = np.where(np.isfinite(hist_medians), hist_medians, 0.0)

    predictors: dict[str, MapieConformalPredictor] = {}
    fitted_targets: list[TargetSpecSchema] = []
    for target_idx, spec in enumerate(non_cost_targets):
        valid_rows: list[int] = []
        valid_vals: list[float] = []
        for row_idx, sample in enumerate(historical_samples):
            val = sample.targets.get(spec.property_name)
            if val is not None and math.isfinite(val):
                valid_rows.append(row_idx)
                valid_vals.append(float(val))
        if len(valid_rows) < _MIN_FIT_SAMPLES:
            continue

        x_valid = x_hist[valid_rows]
        y_valid = np.asarray(valid_vals, dtype=np.float64)
        groups_valid = compute_formulation_groups(
            x_hist_base[valid_rows][:, : len(ingredient_codes)], decimals=4
        )
        n_valid = len(valid_rows)
        inner_cv = 3 if n_valid >= 1200 else max(2, min(5, n_valid))
        pipe = build_formulation_pipeline(
            use_tabpfn=False,
            device="cpu",
            random_state=random_seed + target_idx,
            allow_cpu_fallback=True,
        )
        lower_bound = (
            0.0
            if is_non_negative_physical_property(
                spec.property_name,
                y_train=y_valid,
                min_limit=spec.min_limit,
            )
            else None
        )
        conformal = MapieConformalPredictor(
            pipe,
            alpha=alpha,
            cv=inner_cv,
            random_state=random_seed + target_idx,
            lower_bound=lower_bound,
        )
        conformal.fit(x_valid, y_valid, groups=groups_valid)
        predictors[spec.property_name] = conformal
        fitted_targets.append(spec)

    if not fitted_targets:
        raise ComputeBackendError(
            "No target property had >= 3 valid historical observations to fit What-If model."
        )

    ood_detector = LedoitWolfKnnOODDetector()
    ood_detector.fit(x_hist)

    return FormulationWhatIfModel(
        ingredient_codes=ingredient_codes,
        proc_names=proc_names,
        non_cost_targets=fitted_targets,
        predictors=predictors,
        ood_detector=ood_detector,
        hist_medians=hist_medians,
        alpha=alpha,
        actual_engine="catboost_et_hgb_cpu",
        ingredient_properties=ing_props,
        eligible_prop_names=eligible_props,
    )


def predict_single_what_if(
    model: FormulationWhatIfModel,
    *,
    ingredient_shares: Mapping[str, float],
    process_params: Mapping[str, float] | None = None,
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    process_param_bounds: Sequence[ProcessParamBoundsSchema] = (),
    baseline_shares: Mapping[str, float] | None = None,
    baseline_process_params: Mapping[str, float | None] | None = None,
    baseline_cost_per_ton_rub: float | None = None,
    simplex_tol: float = 0.5,
) -> WhatIfPredictionResult:
    """Evaluate a single hypothetical formulation in < 200 ms using a cached What-If model."""
    n_ing = len(model.ingredient_codes)
    n_base = n_ing + len(model.proc_names)
    proc_input = process_params or {}

    full_shares: dict[str, float] = {
        code: max(0.0, float(ingredient_shares.get(code, 0.0))) for code in model.ingredient_codes
    }
    base_medians = model.hist_medians[:n_base]
    x_query = base_medians.copy()
    for j, code in enumerate(model.ingredient_codes):
        x_query[j] = full_shares[code]
    effective_proc: dict[str, float] = {}
    for p_idx, p_name in enumerate(model.proc_names):
        raw_p = proc_input.get(p_name)
        if raw_p is not None and math.isfinite(float(raw_p)):
            val = float(raw_p)
            x_query[n_ing + p_idx] = val
            effective_proc[p_name] = val
        else:
            effective_proc[p_name] = float(x_query[n_ing + p_idx])

    # Baseline vector for midpoint per-ingredient contributions
    x_base = base_medians.copy()
    if baseline_shares is not None:
        for j, code in enumerate(model.ingredient_codes):
            x_base[j] = float(baseline_shares.get(code, 0.0))
    if baseline_process_params is not None:
        for p_idx, p_name in enumerate(model.proc_names):
            raw_bp = baseline_process_params.get(p_name)
            if raw_bp is not None and math.isfinite(float(raw_bp)):
                x_base[n_ing + p_idx] = float(raw_bp)

    x_cand_ing = x_base.copy()
    for j, code in enumerate(model.ingredient_codes):
        x_cand_ing[j] = full_shares[code]

    # Single vectorized batch: [x_query, x_base, x_cand_ing, plus_0, minus_0, ...]
    batch_rows: list[NDArray[np.float64]] = [x_query, x_base, x_cand_ing]
    x_mid = 0.5 * (x_base + x_cand_ing)
    changed_pairs: list[tuple[int, int, int]] = []
    for j in range(n_ing):
        if abs(float(x_cand_ing[j] - x_base[j])) <= _ACTIVE_SHARE_EPS:
            continue
        x_plus = x_mid.copy()
        x_plus[j] = x_cand_ing[j]
        x_minus = x_mid.copy()
        x_minus[j] = x_base[j]
        p_idx = len(batch_rows)
        batch_rows.append(x_plus)
        m_idx = len(batch_rows)
        batch_rows.append(x_minus)
        changed_pairs.append((j, p_idx, m_idx))

    x_batch_base = np.vstack(batch_rows)
    if model.eligible_prop_names and model.ingredient_properties:
        x_batch, _ = augment_feature_matrix_with_descriptors(
            x_batch_base,
            list(range(n_ing)),
            model.ingredient_codes,
            model.ingredient_properties,
            prop_names=model.eligible_prop_names,
        )
    else:
        x_batch = x_batch_base

    predictions: dict[str, WhatIfPropertyResult] = {}
    feature_contributions: dict[str, dict[str, float]] = {}

    for spec in model.non_cost_targets:
        y_hat_all, y_low_all, y_high_all = model.predictors[spec.property_name].predict_interval(
            x_batch
        )
        y_hat = float(y_hat_all[0])
        y_low = float(y_low_all[0])
        y_high = float(y_high_all[0])
        interval = PropertyPredictionInterval(
            y_hat=round(y_hat, 4),
            y_low=round(min(y_low, y_hat), 4),
            y_high=round(max(y_high, y_hat), 4),
            alpha=model.alpha,
        )
        status = _classify_what_if_status(spec, interval.y_hat, interval.y_low, interval.y_high)
        predictions[spec.property_name] = WhatIfPropertyResult(interval=interval, status=status)

        y_base = float(y_hat_all[1])
        y_cand_val = float(y_hat_all[2])
        total_delta = y_cand_val - y_base
        prop_contrib: dict[str, float] = {code: 0.0 for code in model.ingredient_codes}
        if changed_pairs:
            raw_effects = [
                (j, float(y_hat_all[p_i] - y_hat_all[m_i])) for j, p_i, m_i in changed_pairs
            ]
            raw_sum = sum(eff for _, eff in raw_effects)
            abs_sum = sum(abs(eff) for _, eff in raw_effects)
            residual = total_delta - raw_sum
            if abs_sum > 1e-9:
                for j, eff in raw_effects:
                    adj = eff + residual * (abs(eff) / abs_sum)
                    prop_contrib[model.ingredient_codes[j]] = round(float(adj), 4)
            else:
                deltas = [
                    (j, abs(float(full_shares[model.ingredient_codes[j]] - x_base[j])))
                    for j, _, _ in changed_pairs
                ]
                delta_sum = sum(d for _, d in deltas)
                if delta_sum > 1e-9:
                    for j, d in deltas:
                        prop_contrib[model.ingredient_codes[j]] = round(
                            float(total_delta * (d / delta_sum)), 4
                        )
        feature_contributions[spec.property_name] = prop_contrib

    ood_status, ood_distance = model.ood_detector.score_points(x_batch[0:1])[0]

    prices_map = {ing.canonical_code: float(ing.price_rub_per_kg) for ing in ingredients}
    cost_val = round(compute_cost_per_ton(full_shares, prices_map), 2)
    savings_rub: float | None = None
    savings_pct: float | None = None
    if baseline_cost_per_ton_rub is not None and math.isfinite(baseline_cost_per_ton_rub):
        savings_rub = round(float(baseline_cost_per_ton_rub - cost_val), 2)
        savings_pct = (
            round(float((savings_rub / baseline_cost_per_ton_rub) * 100.0), 2)
            if baseline_cost_per_ton_rub > 0.0
            else 0.0
        )

    violations = validate_candidate_constraints(
        full_shares,
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        group_constraints=group_constraints,
        ratio_constraints=ratio_constraints,
        process_params=effective_proc if process_param_bounds else None,
        process_param_bounds=process_param_bounds,
        simplex_tol=simplex_tol,
    )

    return WhatIfPredictionResult(
        predictions=predictions,
        cost_per_ton_rub=cost_val,
        savings_vs_baseline_rub=savings_rub,
        savings_pct=savings_pct,
        ood_status=ood_status,
        ood_distance=round(float(ood_distance), 4),
        constraint_violations=violations,
        feature_contributions=feature_contributions,
        actual_engine=model.actual_engine,
    )
