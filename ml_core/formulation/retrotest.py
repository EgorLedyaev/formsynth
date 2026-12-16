"""Blind retrotest engine (K-Fold & Time-Split) with zero data leakage."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_core.contracts.errors import ComputeBackendError
from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.descriptors import augment_feature_matrix_with_descriptors
from ml_core.formulation.ensemble import build_formulation_pipeline
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.physics import is_non_negative_physical_property
from ml_core.schemas.common import OODStatus, SplitMode
from ml_core.schemas.formulation import (
    OODSummarySchema,
    PropertyPredictionInterval,
    RetrotestMetricRow,
    RetrotestPredictionPoint,
    RetrotestRequest,
    RetrotestResponse,
)

DEFAULT_CPU_MODEL_VERSION = "local-cpu-catboost-et-hgb-mapie-v1"
DEFAULT_GPU_MODEL_VERSION = "gpu-tabpfn-catboost-mapie-v1"
_MIN_LABELED_ROWS = 5
_RANDOM_STATE = 42
_OOD_RANK: dict[OODStatus, int] = {
    OODStatus.IN_DOMAIN: 0,
    OODStatus.BORDERLINE: 1,
    OODStatus.OOD_HIGH_RISK: 2,
}


def _build_baseline_pipeline() -> Pipeline:
    """Create a leakage-free Ridge linear baseline pipeline (safe on singular simplex X)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def compute_censored_residuals(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    is_censored: NDArray[np.bool_] | None = None,
    directions: Sequence[Literal["lt", "gt"] | None] | None = None,
) -> NDArray[np.float64]:
    """Compute signed prediction residuals honoring instrument censoring bounds.

    For left-censored measurements (default ``'lt'``, true value ``<= y_true``), any
    prediction ``y_pred <= y_true`` satisfies the censoring bound and incurs ``0.0`` error.
    For right-censored measurements (``'gt'``, true value ``>= y_true``), any prediction
    ``y_pred >= y_true`` incurs ``0.0`` error.
    """
    residuals = np.asarray(y_pred - y_true, dtype=np.float64)
    if is_censored is None or not bool(np.any(is_censored)):
        return residuals

    cens_arr = np.asarray(is_censored, dtype=np.bool_)
    out = residuals.copy()
    for idx in range(out.shape[0]):
        if not cens_arr[idx]:
            continue
        direction = directions[idx] if (directions is not None and idx < len(directions)) else "lt"
        if direction == "gt":
            if y_pred[idx] >= y_true[idx]:
                out[idx] = 0.0
        else:
            # Default: left-censored (<= detection limit)
            if y_pred[idx] <= y_true[idx]:
                out[idx] = 0.0
    return out


def compute_censored_coverage(
    y_true: NDArray[np.float64],
    y_low: NDArray[np.float64],
    y_high: NDArray[np.float64],
    is_censored: NDArray[np.bool_] | None = None,
    directions: Sequence[Literal["lt", "gt"] | None] | None = None,
) -> NDArray[np.bool_]:
    """Check conformal interval coverage while honoring censoring bounds."""
    covered = np.asarray((y_true >= y_low) & (y_true <= y_high), dtype=np.bool_)
    if is_censored is None or not bool(np.any(is_censored)):
        return covered

    cens_arr = np.asarray(is_censored, dtype=np.bool_)
    out = covered.copy()
    for idx in range(out.shape[0]):
        if not cens_arr[idx]:
            continue
        direction = directions[idx] if (directions is not None and idx < len(directions)) else "lt"
        if direction == "gt":
            out[idx] = bool(y_high[idx] >= y_true[idx])
        else:
            out[idx] = bool(y_low[idx] <= y_true[idx])
    return out


def _safe_r2_from_residuals(
    y_true: NDArray[np.float64],
    residuals: NDArray[np.float64],
) -> float:
    """Compute R2 safely from (possibly censored) residuals."""
    if y_true.shape[0] < 2:
        return 1.0 if np.allclose(residuals, 0.0) else 0.0
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot <= 0.0:
        return 1.0 if np.allclose(residuals, 0.0) else 0.0
    ss_res = float(np.sum(residuals**2))
    return float(1.0 - ss_res / ss_tot)


def compute_formulation_groups(
    x_ingredients: ArrayLike,
    decimals: int = 4,
) -> NDArray[np.int64]:
    """Assign deterministic integer group IDs to identical ingredient compositions.

    Two rows share the same formulation group if and only if their rounded ingredient
    share vectors (to ``decimals`` decimal places, normalizing ``-0.0`` to ``0.0`` and
    treating non-finite entries consistently) are identical.
    """
    arr = np.asarray(x_ingredients, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"x_ingredients must be 2D, got shape {arr.shape}.")

    sig_to_id: dict[tuple[float | None, ...], int] = {}
    group_ids = np.empty(arr.shape[0], dtype=np.int64)
    for row_idx in range(arr.shape[0]):
        row = arr[row_idx]
        sig: tuple[float | None, ...] = tuple(
            round(float(val), decimals) + 0.0 if math.isfinite(float(val)) else None
            for val in row
        )
        gid = sig_to_id.get(sig)
        if gid is None:
            gid = len(sig_to_id)
            sig_to_id[sig] = gid
        group_ids[row_idx] = gid
    return group_ids


def _extract_ingredient_column_indices(feature_names: Sequence[str]) -> list[int]:
    """Identify raw ingredient share columns in ``RetrotestRequest.feature_names``."""
    prefixed = [idx for idx, fname in enumerate(feature_names) if fname.startswith("ing:")]
    if prefixed:
        return prefixed
    non_proc = [idx for idx, fname in enumerate(feature_names) if not fname.startswith("proc:")]
    return non_proc if non_proc else list(range(len(feature_names)))


def _build_outer_folds(
    *,
    mode: SplitMode,
    n_valid: int,
    valid_indices: list[int],
    n_splits: int,
    dates: list[date | None] | None,
    groups: NDArray[np.int64] | None = None,
) -> tuple[list[tuple[NDArray[np.intp], NDArray[np.intp]]], str, float]:
    """Generate leakage-free outer ``(train_pos, val_pos)`` splits plus strategy and overlap %."""
    if mode == SplitMode.KFOLD:
        effective_splits = min(n_splits, n_valid)
        if groups is not None:
            n_unique = int(np.unique(groups).size)
            if n_unique < n_valid and n_unique >= effective_splits:
                gkf = GroupKFold(
                    n_splits=effective_splits,
                    shuffle=True,
                    random_state=_RANDOM_STATE,
                )
                folds = [
                    (np.asarray(train_idx, dtype=np.intp), np.asarray(val_idx, dtype=np.intp))
                    for train_idx, val_idx in gkf.split(np.arange(n_valid), groups=groups)
                ]
                return folds, "group_kfold_by_formulation", 0.0

        kf = KFold(n_splits=effective_splits, shuffle=True, random_state=_RANDOM_STATE)
        folds = [
            (np.asarray(train_idx, dtype=np.intp), np.asarray(val_idx, dtype=np.intp))
            for train_idx, val_idx in kf.split(np.arange(n_valid))
        ]
        if groups is not None:
            overlap_rows = 0
            total_val_rows = 0
            for tr_idx, val_idx in folds:
                tr_groups = set(groups[tr_idx].tolist())
                overlap_rows += sum(1 for g in groups[val_idx].tolist() if g in tr_groups)
                total_val_rows += int(val_idx.shape[0])
            overlap_pct = (
                round(100.0 * overlap_rows / total_val_rows, 2) if total_val_rows > 0 else 0.0
            )
        else:
            overlap_pct = 0.0
        return folds, "kfold", overlap_pct

    order = list(range(n_valid))
    if dates is not None:
        # Undated historical rows (None) sort BEFORE dated rows so they enter training,
        # leaving the most recent dated batches in the chronological hold-out test window.
        order.sort(
            key=lambda pos: (
                dates[valid_indices[pos]] is not None,
                dates[valid_indices[pos]] or date.min,
                int(groups[pos]) if groups is not None else 0,
                valid_indices[pos],
            )
        )

    n_test = max(1, int(round(0.20 * n_valid)))
    if n_valid - n_test < 3:
        n_test = max(1, n_valid - 3)

    split_pos = n_valid - n_test

    # Guard against slicing identical-date or identical-(date, formulation) replicates
    # across the 80/20 chronological boundary.
    if 0 < split_pos < n_valid:
        def _same_boundary_tie(left_pos: int, right_pos: int) -> bool:
            l_orig = valid_indices[order[left_pos]]
            r_orig = valid_indices[order[right_pos]]
            l_date = dates[l_orig] if dates is not None else None
            r_date = dates[r_orig] if dates is not None else None
            if l_date is not None and r_date is not None and l_date == r_date:
                return True
            return bool(
                l_date is None
                and r_date is None
                and groups is not None
                and int(groups[order[left_pos]]) == int(groups[order[right_pos]])
            )

        if _same_boundary_tie(split_pos - 1, split_pos):
            left_shift = split_pos - 1
            while left_shift > 3 and _same_boundary_tie(left_shift - 1, left_shift):
                left_shift -= 1
            right_shift = split_pos + 1
            while right_shift < n_valid and _same_boundary_tie(right_shift - 1, right_shift):
                right_shift += 1

            candidates: list[int] = []
            if left_shift >= 3 and left_shift < n_valid and not _same_boundary_tie(
                left_shift - 1, left_shift
            ):
                candidates.append(left_shift)
            if right_shift >= 3 and right_shift < n_valid and not _same_boundary_tie(
                right_shift - 1, right_shift
            ):
                candidates.append(right_shift)
            if candidates:
                split_pos = min(candidates, key=lambda pos: abs(pos - (n_valid - n_test)))

    train_pos = np.asarray(order[:split_pos], dtype=np.intp)
    test_pos = np.asarray(order[split_pos:], dtype=np.intp)

    overlap_pct = 0.0
    if groups is not None and test_pos.shape[0] > 0:
        tr_groups = set(groups[train_pos].tolist())
        n_overlap = sum(1 for g in groups[test_pos].tolist() if g in tr_groups)
        overlap_pct = round(100.0 * n_overlap / float(test_pos.shape[0]), 2)

    return [(train_pos, test_pos)], "time_split", overlap_pct


def run_blind_retrotest(
    request: RetrotestRequest,
    *,
    use_tabpfn: bool = False,
    device: str = "cpu",
    model_version: str | None = None,
    allow_cpu_fallback: bool = False,
) -> RetrotestResponse:
    """Execute a zero-leakage multi-target blind retrotest with MAPIE v1 and OOD scoring.

    Strictly inside every outer training fold ``(X_tr, y_tr)``, fits:
    1. Median imputer + StandardScaler + FormulationEnsembleRegressor inside MAPIE v1 CV+
    2. Median imputer + StandardScaler + Ridge(alpha=1.0) linear baseline
    3. LedoitWolfKnnOODDetector (Mahalanobis + kNN with p90/p97 thresholds)

    ``OODSummarySchema`` counts aggregate over the union of unique evaluated test row
    indices across all targets (retaining the highest-risk OOD status when a row is
    evaluated under multiple targets) with p90/p97 averaged across all evaluated folds.
    """
    x_all = np.array(
        [[np.nan if val is None else float(val) for val in row] for row in request.X],
        dtype=np.float64,
    )

    ing_group_col_indices = _extract_ingredient_column_indices(request.feature_names)
    formulation_groups_all = compute_formulation_groups(x_all[:, ing_group_col_indices], decimals=4)
    n_total_rows = int(x_all.shape[0])
    n_unique_formulations = int(np.unique(formulation_groups_all).size)
    duplicate_formulation_rows = max(0, n_total_rows - n_unique_formulations)

    if request.ingredient_properties:
        ing_col_indices: list[int] = []
        ing_codes: list[str] = []
        for col_idx, fname in enumerate(request.feature_names):
            if fname.startswith("ing:"):
                code = fname[4:]
                if code:
                    ing_col_indices.append(col_idx)
                    ing_codes.append(code)
        if not ing_col_indices:
            for col_idx, fname in enumerate(request.feature_names):
                if fname in request.ingredient_properties:
                    ing_col_indices.append(col_idx)
                    ing_codes.append(fname)
        if ing_col_indices:
            x_all, _ = augment_feature_matrix_with_descriptors(
                x_all,
                ing_col_indices,
                ing_codes,
                request.ingredient_properties,
            )

    metrics: list[RetrotestMetricRow] = []
    predictions: dict[str, list[RetrotestPredictionPoint]] = {}
    warnings: list[str] = []

    row_ood_status: dict[int, OODStatus] = {}
    fold_p90_thresholds: list[float] = []
    fold_p97_thresholds: list[float] = []

    any_used_tabpfn = False
    any_tabpfn_gpu = False
    any_used_mapie = False
    applied_strategies: list[str] = []
    overlap_pcts: list[float] = []
    warned_too_few_groups = False

    for target_name in request.target_names:
        raw_target = request.y[target_name]
        valid_pairs: list[tuple[int, float]] = [
            (idx, val)
            for idx, val in enumerate(raw_target)
            if val is not None and math.isfinite(val)
        ]
        if len(valid_pairs) < _MIN_LABELED_ROWS:
            raise ComputeBackendError(
                f"Target '{target_name}' has only {len(valid_pairs)} valid observations; "
                f"at least {_MIN_LABELED_ROWS} are required for blind retrotesting."
            )

        valid_indices = [idx for idx, _ in valid_pairs]
        x_valid = x_all[valid_indices]
        y_valid = np.asarray([val for _, val in valid_pairs], dtype=np.float64)
        groups_valid = formulation_groups_all[valid_indices]

        censored_mask: list[bool] | None = (
            request.censored_masks.get(target_name)
            if request.censored_masks is not None
            else None
        )
        censored_dir_col: list[Literal["lt", "gt"] | None] | None = (
            request.censored_directions.get(target_name)
            if request.censored_directions is not None
            else None
        )

        outer_folds, target_strategy, target_overlap_pct = _build_outer_folds(
            mode=request.mode,
            n_valid=len(valid_indices),
            valid_indices=valid_indices,
            n_splits=request.n_splits,
            dates=request.dates,
            groups=groups_valid,
        )
        applied_strategies.append(target_strategy)
        overlap_pcts.append(target_overlap_pct)

        if (
            request.mode == SplitMode.KFOLD
            and target_strategy == "kfold"
            and duplicate_formulation_rows > 0
            and not warned_too_few_groups
        ):
            n_unique_target = int(np.unique(groups_valid).size)
            warnings.append(
                f"Dataset has {n_unique_target} unique formulations (< {request.n_splits} folds); "
                "using standard KFold instead of GroupKFold."
            )
            warned_too_few_groups = True

        y_true_list: list[float] = []
        y_hat_list: list[float] = []
        y_low_list: list[float] = []
        y_high_list: list[float] = []
        base_list: list[float] = []
        cens_flag_list: list[bool] = []
        cens_dir_list: list[Literal["lt", "gt"] | None] = []
        target_points: list[RetrotestPredictionPoint] = []

        for train_idx, val_idx in outer_folds:
            x_tr, y_tr = x_valid[train_idx], y_valid[train_idx]
            x_val, y_val = x_valid[val_idx], y_valid[val_idx]
            groups_tr = groups_valid[train_idx]

            n_tr = int(train_idx.shape[0])
            inner_cv = 3 if n_tr >= 1200 else min(5, n_tr)
            primary_pipe = build_formulation_pipeline(
                use_tabpfn=use_tabpfn,
                device=device,
                random_state=_RANDOM_STATE,
                allow_cpu_fallback=allow_cpu_fallback,
            )
            lower_bound = (
                0.0
                if is_non_negative_physical_property(target_name, y_train=y_tr)
                else None
            )
            conformal = MapieConformalPredictor(
                primary_pipe,
                alpha=request.alpha,
                cv=max(2, inner_cv),
                random_state=_RANDOM_STATE,
                lower_bound=lower_bound,
            )
            conformal.fit(x_tr, y_tr, groups=groups_tr)
            if conformal.used_tabpfn:
                any_used_tabpfn = True
                if conformal.actual_engine == "tabpfn_v2_gpu":
                    any_tabpfn_gpu = True
            if conformal.used_mapie:
                any_used_mapie = True

            y_hat_fold, y_low_fold, y_high_fold = conformal.predict_interval(x_val)

            baseline_pipe = _build_baseline_pipeline()
            baseline_pipe.fit(x_tr, y_tr)
            base_preds_fold = np.asarray(baseline_pipe.predict(x_val), dtype=np.float64).reshape(-1)

            ood_detector = LedoitWolfKnnOODDetector()
            ood_detector.fit(x_tr)
            ood_scored_fold = ood_detector.score_points(x_val)

            fold_p90_thresholds.append(ood_detector.p90_threshold)
            fold_p97_thresholds.append(ood_detector.p97_threshold)

            for local_pos, idx_in_valid in enumerate(val_idx):
                orig_idx = valid_indices[int(idx_in_valid)]
                y_true_v = float(y_val[local_pos])
                y_hat_v = float(y_hat_fold[local_pos])
                y_low_v = float(y_low_fold[local_pos])
                y_high_v = float(y_high_fold[local_pos])
                ood_status_v, ood_dist_v = ood_scored_fold[local_pos]
                is_censored_v = (
                    bool(censored_mask[orig_idx]) if censored_mask is not None else False
                )
                cens_dir_v: Literal["lt", "gt"] | None = (
                    censored_dir_col[orig_idx]
                    if (censored_dir_col is not None and orig_idx < len(censored_dir_col))
                    else None
                )

                y_true_list.append(y_true_v)
                y_hat_list.append(y_hat_v)
                y_low_list.append(y_low_v)
                y_high_list.append(y_high_v)
                base_list.append(float(base_preds_fold[local_pos]))
                cens_flag_list.append(is_censored_v)
                cens_dir_list.append(cens_dir_v)

                prev_ood = row_ood_status.get(orig_idx)
                if prev_ood is None or _OOD_RANK[ood_status_v] > _OOD_RANK[prev_ood]:
                    row_ood_status[orig_idx] = ood_status_v

                target_points.append(
                    RetrotestPredictionPoint(
                        row_index=orig_idx,
                        y_true=y_true_v,
                        y_pred=PropertyPredictionInterval(
                            y_hat=y_hat_v,
                            y_low=y_low_v,
                            y_high=y_high_v,
                            alpha=request.alpha,
                        ),
                        ood_status=ood_status_v,
                        ood_distance=ood_dist_v,
                        is_censored=is_censored_v,
                    )
                )

        y_true_arr = np.asarray(y_true_list, dtype=np.float64)
        y_hat_arr = np.asarray(y_hat_list, dtype=np.float64)
        y_low_arr = np.asarray(y_low_list, dtype=np.float64)
        y_high_arr = np.asarray(y_high_list, dtype=np.float64)
        base_arr = np.asarray(base_list, dtype=np.float64)
        cens_arr = np.asarray(cens_flag_list, dtype=np.bool_)

        model_res = compute_censored_residuals(y_true_arr, y_hat_arr, cens_arr, cens_dir_list)
        base_res = compute_censored_residuals(y_true_arr, base_arr, cens_arr, cens_dir_list)
        coverage_arr = compute_censored_coverage(
            y_true_arr, y_low_arr, y_high_arr, cens_arr, cens_dir_list
        )

        r2_val = _safe_r2_from_residuals(y_true_arr, model_res)
        mae_val = float(np.mean(np.abs(model_res)))
        rmse_val = float(math.sqrt(float(np.mean(model_res**2))))
        picp_val = float(np.mean(coverage_arr))
        baseline_r2 = _safe_r2_from_residuals(y_true_arr, base_res)
        baseline_mae = float(np.mean(np.abs(base_res)))

        metrics.append(
            RetrotestMetricRow(
                property_name=target_name,
                r2=r2_val,
                mae=mae_val,
                rmse=rmse_val,
                picp=picp_val,
                baseline_r2=baseline_r2,
                baseline_mae=baseline_mae,
                n_evaluated=int(y_true_arr.shape[0]),
            )
        )

        target_points.sort(key=lambda pt: pt.row_index)
        predictions[target_name] = target_points

    if any_used_tabpfn:
        actual_engine = "tabpfn_v2_gpu" if any_tabpfn_gpu else "tabpfn_v2_cpu"
        resolved_version = model_version or (
            DEFAULT_GPU_MODEL_VERSION if any_tabpfn_gpu else "local-cpu-tabpfn-catboost-mapie-v1"
        )
    else:
        actual_engine = "catboost_et_hgb_cpu"
        claims_gpu_or_tabpfn = model_version is not None and any(
            tok in model_version.lower() for tok in ("gpu", "tabpfn")
        )
        if use_tabpfn or claims_gpu_or_tabpfn:
            resolved_version = DEFAULT_CPU_MODEL_VERSION
            warnings.append(
                "TabPFN v2 did not execute (CPU fallback occurred); actual_engine set to "
                f"'{actual_engine}' and model_version adjusted to '{resolved_version}'."
            )
        else:
            resolved_version = model_version or DEFAULT_CPU_MODEL_VERSION

    if not any_used_mapie:
        warnings.append(
            "Small training fold size triggered inner-CV conformal fallback instead of "
            "MAPIE CrossConformalRegressor."
        )

    mean_p90 = float(np.mean(fold_p90_thresholds)) if fold_p90_thresholds else 0.0
    mean_p97 = max(
        mean_p90,
        float(np.mean(fold_p97_thresholds)) if fold_p97_thresholds else mean_p90,
    )
    in_domain_count = sum(1 for st in row_ood_status.values() if st == OODStatus.IN_DOMAIN)
    borderline_count = sum(1 for st in row_ood_status.values() if st == OODStatus.BORDERLINE)
    ood_high_risk_count = sum(1 for st in row_ood_status.values() if st == OODStatus.OOD_HIGH_RISK)

    ood_summary = OODSummarySchema(
        p90_threshold=max(0.0, mean_p90),
        p97_threshold=max(0.0, mean_p97),
        in_domain_count=in_domain_count,
        borderline_count=borderline_count,
        ood_high_risk_count=ood_high_risk_count,
    )

    if request.mode == SplitMode.TIME_SPLIT:
        split_strategy_applied = "time_split"
    elif "group_kfold_by_formulation" in applied_strategies:
        split_strategy_applied = "group_kfold_by_formulation"
    else:
        split_strategy_applied = "kfold"

    overlap_formulations_pct: float | None = (
        round(float(np.mean(overlap_pcts)), 2) if overlap_pcts else 0.0
    )

    return RetrotestResponse(
        mode=request.mode,
        alpha=request.alpha,
        model_version=resolved_version,
        actual_engine=actual_engine,
        metrics=metrics,
        predictions=predictions,
        ood_summary=ood_summary,
        warnings=warnings,
        split_strategy_applied=split_strategy_applied,
        n_unique_formulations=n_unique_formulations,
        duplicate_formulation_rows=duplicate_formulation_rows,
        overlap_formulations_pct=overlap_formulations_pct,
    )
