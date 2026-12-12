"""Local CPU ComputeBackend implementation using scikit-learn (zero CUDA required)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import (
    ComputeBackendError,
    UnsupportedBackendOperationError,
)
from ml_core.schemas.common import ComputeBackendType, SplitMode, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    PropertyPredictionInterval,
    RetrotestMetricRow,
    RetrotestPredictionPoint,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

LOCAL_CPU_MODEL_VERSION = "local-cpu-sklearn-gbr-v0.1"
_MIN_LABELED_ROWS = 5
_MIN_GBR_TRAIN_ROWS = 8


def _build_primary_pipeline(n_train_rows: int) -> Pipeline:
    """Create a fresh leakage-free preprocessing + regression pipeline."""
    if n_train_rows < _MIN_GBR_TRAIN_ROWS:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        )
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                GradientBoostingRegressor(
                    random_state=42,
                    n_estimators=60,
                    max_depth=3,
                    learning_rate=0.08,
                ),
            ),
        ]
    )


def _build_baseline_pipeline() -> Pipeline:
    """Create the mandatory linear-regression baseline pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def _compute_conformal_radius(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    alpha: float,
) -> float:
    """Estimate split/CV+ conformal half-width strictly inside the training fold.

    Computes out-of-fold absolute residuals via inner K-Fold CV on ``(x_train, y_train)``
    so that held-out validation/test rows are never inspected when calibrating intervals.
    """
    n_train = int(x_train.shape[0])
    if n_train < 4:
        model = _build_primary_pipeline(n_train)
        model.fit(x_train, y_train)
        preds = np.asarray(model.predict(x_train), dtype=np.float64)
        abs_residuals = np.abs(y_train - preds)
        fallback = float(np.std(y_train)) if n_train > 1 else 0.0
        return max(float(np.max(abs_residuals)), fallback)

    inner_splits = min(3, n_train)
    inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=42)
    oof_preds = np.empty(n_train, dtype=np.float64)

    for inner_tr, inner_val in inner_kf.split(x_train):
        inner_pipe = _build_primary_pipeline(len(inner_tr))
        inner_pipe.fit(x_train[inner_tr], y_train[inner_tr])
        oof_preds[inner_val] = np.asarray(inner_pipe.predict(x_train[inner_val]), dtype=np.float64)

    abs_residuals = np.abs(y_train - oof_preds)
    finite_sample_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n_train))
    q_hat = float(np.quantile(abs_residuals, finite_sample_level, method="higher"))
    return max(0.0, q_hat)


def _safe_r2(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute R2 safely even for tiny time-split test windows or constant targets."""
    if y_true.shape[0] < 2:
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    if float(np.var(y_true)) == 0.0:
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    return float(r2_score(y_true, y_pred))


class LocalCPUBackend(ComputeBackend):
    """Autonomous CPU compute backend for local tests, CI, and offline laptop runs."""

    @property
    def backend_type(self) -> ComputeBackendType:
        return ComputeBackendType.LOCAL_CPU

    def health(self) -> WorkerHealthResponse:
        return WorkerHealthResponse(
            status="ok",
            backend=ComputeBackendType.LOCAL_CPU,
            device="cpu",
            gpu_name=None,
            vram_gb=None,
        )

    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        x_all = np.asarray(request.X, dtype=np.float64)
        metrics: list[RetrotestMetricRow] = []
        predictions: dict[str, list[RetrotestPredictionPoint]] = {}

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

            if request.mode == SplitMode.KFOLD:
                eval_orig_indices, y_true_list, y_hat_list, y_low_list, y_high_list, base_list = (
                    self._run_kfold_target(
                        x_valid=x_valid,
                        y_valid=y_valid,
                        valid_indices=valid_indices,
                        n_splits=request.n_splits,
                        alpha=request.alpha,
                    )
                )
            else:
                eval_orig_indices, y_true_list, y_hat_list, y_low_list, y_high_list, base_list = (
                    self._run_time_split_target(
                        x_valid=x_valid,
                        y_valid=y_valid,
                        valid_indices=valid_indices,
                        dates=request.dates,
                        alpha=request.alpha,
                    )
                )

            y_true_arr = np.asarray(y_true_list, dtype=np.float64)
            y_hat_arr = np.asarray(y_hat_list, dtype=np.float64)
            y_low_arr = np.asarray(y_low_list, dtype=np.float64)
            y_high_arr = np.asarray(y_high_list, dtype=np.float64)
            base_arr = np.asarray(base_list, dtype=np.float64)

            r2_val = _safe_r2(y_true_arr, y_hat_arr)
            mae_val = float(mean_absolute_error(y_true_arr, y_hat_arr))
            rmse_val = float(math.sqrt(mean_squared_error(y_true_arr, y_hat_arr)))
            picp_val = float(np.mean((y_true_arr >= y_low_arr) & (y_true_arr <= y_high_arr)))
            baseline_r2 = _safe_r2(y_true_arr, base_arr)
            baseline_mae = float(mean_absolute_error(y_true_arr, base_arr))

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

            points = [
                RetrotestPredictionPoint(
                    row_index=orig_idx,
                    y_true=y_true_v,
                    y_pred=PropertyPredictionInterval(
                        y_hat=y_hat_v,
                        y_low=y_low_v,
                        y_high=y_high_v,
                        alpha=request.alpha,
                    ),
                )
                for orig_idx, y_true_v, y_hat_v, y_low_v, y_high_v in zip(
                    eval_orig_indices,
                    y_true_list,
                    y_hat_list,
                    y_low_list,
                    y_high_list,
                    strict=True,
                )
            ]
            points.sort(key=lambda pt: pt.row_index)
            predictions[target_name] = points

        return RetrotestResponse(
            mode=request.mode,
            alpha=request.alpha,
            model_version=LOCAL_CPU_MODEL_VERSION,
            metrics=metrics,
            predictions=predictions,
        )

    def _run_kfold_target(
        self,
        *,
        x_valid: NDArray[np.float64],
        y_valid: NDArray[np.float64],
        valid_indices: list[int],
        n_splits: int,
        alpha: float,
    ) -> tuple[list[int], list[float], list[float], list[float], list[float], list[float]]:
        effective_splits = min(n_splits, len(valid_indices))
        kf = KFold(n_splits=effective_splits, shuffle=True, random_state=42)

        eval_orig_indices: list[int] = []
        y_true_list: list[float] = []
        y_hat_list: list[float] = []
        y_low_list: list[float] = []
        y_high_list: list[float] = []
        base_list: list[float] = []

        for train_idx, val_idx in kf.split(x_valid):
            x_tr, y_tr = x_valid[train_idx], y_valid[train_idx]
            x_val, y_val = x_valid[val_idx], y_valid[val_idx]

            primary_pipe = _build_primary_pipeline(len(train_idx))
            primary_pipe.fit(x_tr, y_tr)
            val_preds = np.asarray(primary_pipe.predict(x_val), dtype=np.float64)

            baseline_pipe = _build_baseline_pipeline()
            baseline_pipe.fit(x_tr, y_tr)
            base_preds = np.asarray(baseline_pipe.predict(x_val), dtype=np.float64)

            q_hat = _compute_conformal_radius(x_tr, y_tr, alpha)

            for local_pos, idx_in_valid in enumerate(val_idx):
                y_hat_v = float(val_preds[local_pos])
                eval_orig_indices.append(valid_indices[int(idx_in_valid)])
                y_true_list.append(float(y_val[local_pos]))
                y_hat_list.append(y_hat_v)
                y_low_list.append(y_hat_v - q_hat)
                y_high_list.append(y_hat_v + q_hat)
                base_list.append(float(base_preds[local_pos]))

        return eval_orig_indices, y_true_list, y_hat_list, y_low_list, y_high_list, base_list

    def _run_time_split_target(
        self,
        *,
        x_valid: NDArray[np.float64],
        y_valid: NDArray[np.float64],
        valid_indices: list[int],
        dates: list[date | None] | None,
        alpha: float,
    ) -> tuple[list[int], list[float], list[float], list[float], list[float], list[float]]:
        n_valid = len(valid_indices)
        order = list(range(n_valid))
        if dates is not None:
            order.sort(
                key=lambda pos: (
                    dates[valid_indices[pos]] is None,
                    dates[valid_indices[pos]] or date.max,
                    valid_indices[pos],
                )
            )

        n_test = max(1, int(round(0.20 * n_valid)))
        if n_valid - n_test < 3:
            n_test = max(1, n_valid - 3)

        train_pos = order[:-n_test]
        test_pos = order[-n_test:]

        x_tr, y_tr = x_valid[train_pos], y_valid[train_pos]
        x_te, y_te = x_valid[test_pos], y_valid[test_pos]

        primary_pipe = _build_primary_pipeline(len(train_pos))
        primary_pipe.fit(x_tr, y_tr)
        te_preds = np.asarray(primary_pipe.predict(x_te), dtype=np.float64)

        baseline_pipe = _build_baseline_pipeline()
        baseline_pipe.fit(x_tr, y_tr)
        base_preds = np.asarray(baseline_pipe.predict(x_te), dtype=np.float64)

        q_hat = _compute_conformal_radius(x_tr, y_tr, alpha)

        eval_orig_indices: list[int] = []
        y_true_list: list[float] = []
        y_hat_list: list[float] = []
        y_low_list: list[float] = []
        y_high_list: list[float] = []
        base_list: list[float] = []

        for local_pos, pos in enumerate(test_pos):
            y_hat_v = float(te_preds[local_pos])
            eval_orig_indices.append(valid_indices[pos])
            y_true_list.append(float(y_te[local_pos]))
            y_hat_list.append(y_hat_v)
            y_low_list.append(y_hat_v - q_hat)
            y_high_list.append(y_hat_v + q_hat)
            base_list.append(float(base_preds[local_pos]))

        return eval_orig_indices, y_true_list, y_hat_list, y_low_list, y_high_list, base_list

    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        raise UnsupportedBackendOperationError(
            "Multi-objective Bayesian formulation optimization (BayBE / BoTorch qNEHVI) "
            "is scheduled for Stage 3 and is not yet implemented in LocalCPUBackend.",
            operation="run_optimize",
            backend=self.backend_type.value,
            planned_stage="Stage 3",
        )

    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        raise UnsupportedBackendOperationError(
            "Molecular design generation (REINVENT 4 + Chemprop v2 + AiZynthFinder) "
            "is scheduled for Stage 4 and is not yet implemented in LocalCPUBackend.",
            operation="run_molecules_generate",
            backend=self.backend_type.value,
            planned_stage="Stage 4",
        )
