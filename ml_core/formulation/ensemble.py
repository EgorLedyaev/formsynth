"""Leakage-free surrogate ensemble regressor for FormSynth Formulation Engine (Core 1).

CRITICAL INVARIANT (docs/03_domain_invariants.md Section 4.1):
This module MUST NEVER import ``torch``, ``torch.cuda``, or ``tabpfn`` at module import time.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from xgboost import XGBRegressor

from ml_core.contracts.errors import ComputeBackendUnavailableError

_MIN_FULL_ENSEMBLE_ROWS = 10
_MIN_XGB_ROWS = 15
_MIN_RESIDUAL_TREE_ROWS = 4
_CONSTANT_TARGET_TOL = 1e-12


def _has_tabpfn_package() -> bool:
    """Check whether TabPFN is installed without importing torch or tabpfn."""
    return importlib.util.find_spec("tabpfn") is not None


class FormulationEnsembleRegressor(BaseEstimator, RegressorMixin):
    """Small-data regularized surrogate ensemble compatible with sklearn clone and MAPIE v1.

    In ``local_cpu`` mode (``use_tabpfn=False``), fits a Ridge linear trend backbone plus a
    diverse nonlinear residual ensemble (CatBoost + ExtraTrees + XGBoost/HistGradientBoosting)
    regularized for noisy industrial formulation datasets (N=20..500).

    In GPU mode (``use_tabpfn=True``), lazily loads ``TabPFNRegressor`` (0.55 weight) blended
    with ``CatBoostRegressor`` (0.45 weight). Never imports ``torch`` or ``tabpfn`` at module
    import time.
    """

    def __init__(
        self,
        use_tabpfn: bool = False,
        device: str = "cpu",
        random_state: int = 42,
        allow_cpu_fallback: bool = False,
    ) -> None:
        self.use_tabpfn = use_tabpfn
        self.device = device
        self.random_state = random_state
        self.allow_cpu_fallback = allow_cpu_fallback

    def fit(self, X: ArrayLike, y: ArrayLike) -> FormulationEnsembleRegressor:
        """Fit the surrogate ensemble strictly on the provided training fold."""
        x_arr_raw, y_arr_raw = check_X_y(
            X,
            y,
            dtype=np.float64,
            ensure_min_samples=1,
            y_numeric=True,
        )
        x_arr: NDArray[np.float64] = np.asarray(x_arr_raw, dtype=np.float64)
        y_arr: NDArray[np.float64] = np.asarray(y_arr_raw, dtype=np.float64).reshape(-1)
        n_samples = int(x_arr.shape[0])
        self.n_features_in_: int = int(x_arr.shape[1])

        if float(np.ptp(y_arr)) <= _CONSTANT_TARGET_TOL or n_samples < _MIN_RESIDUAL_TREE_ROWS:
            base_ridge = Ridge(alpha=1.0)
            base_ridge.fit(x_arr, y_arr)
            self.base_linear_: Any = base_ridge
            self.estimators_: list[Any] = []
            self.weights_: list[float] = []
            self.used_tabpfn_: bool = False
            self.actual_engine_: str = "catboost_et_hgb_cpu"
            self.is_fitted_: bool = True
            return self

        if self.use_tabpfn:
            if _has_tabpfn_package():
                # Lazy import strictly inside GPU runtime execution path.
                from tabpfn import TabPFNRegressor  # noqa: PLC0415

                tabpfn_model = TabPFNRegressor(device=self.device)
                catboost_model = CatBoostRegressor(
                    iterations=220,
                    depth=4,
                    learning_rate=0.06,
                    l2_leaf_reg=3.0,
                    random_seed=self.random_state,
                    verbose=0,
                    allow_writing_files=False,
                    thread_count=1,
                )
                tabpfn_model.fit(x_arr, y_arr)
                catboost_model.fit(x_arr, y_arr)
                self.base_linear_ = None
                self.estimators_ = [tabpfn_model, catboost_model]
                self.weights_ = [0.55, 0.45]
                self.used_tabpfn_ = True
                self.actual_engine_ = (
                    "tabpfn_v2_gpu"
                    if str(self.device).strip().lower().startswith("cuda")
                    else "tabpfn_v2_cpu"
                )
                self.is_fitted_ = True
                return self

            if not self.allow_cpu_fallback:
                raise ComputeBackendUnavailableError(
                    "TabPFN is not installed in this environment (use_tabpfn=True). "
                    "Install 'tabpfn' on a GPU worker or run with COMPUTE_BACKEND=local_cpu."
                )

        # CPU small-data regularized mode: smooth Ridge trend + diverse nonlinear residual trees.
        base_linear = Ridge(alpha=1.0)
        base_linear.fit(x_arr, y_arr)
        linear_preds = np.asarray(base_linear.predict(x_arr), dtype=np.float64).reshape(-1)
        residuals = y_arr - linear_preds

        self.base_linear_ = base_linear

        if float(np.ptp(residuals)) <= _CONSTANT_TARGET_TOL:
            self.estimators_ = []
            self.weights_ = []
            self.used_tabpfn_ = False
            self.actual_engine_ = "catboost_et_hgb_cpu"
            self.is_fitted_ = True
            return self

        if n_samples < _MIN_FULL_ENSEMBLE_ROWS:
            tiny_et = ExtraTreesRegressor(
                n_estimators=60,
                max_depth=4,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=1,
            )
            tiny_et.fit(x_arr, residuals)
            self.estimators_ = [tiny_et]
            self.weights_ = [1.0]
            self.used_tabpfn_ = False
            self.actual_engine_ = "catboost_et_hgb_cpu"
            self.is_fitted_ = True
            return self

        cb_model = CatBoostRegressor(
            iterations=120,
            depth=4,
            learning_rate=0.06,
            l2_leaf_reg=5.0,
            random_seed=self.random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=1,
        )
        et_model = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=6,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=1,
        )
        third_model: Any
        if n_samples >= _MIN_XGB_ROWS:
            third_model = XGBRegressor(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.06,
                reg_lambda=5.0,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                n_jobs=1,
                verbosity=0,
            )
        else:
            third_model = HistGradientBoostingRegressor(
                max_iter=80,
                max_depth=4,
                learning_rate=0.05,
                min_samples_leaf=3,
                l2_regularization=2.0,
                random_state=self.random_state,
            )

        cb_model.fit(x_arr, residuals)
        et_model.fit(x_arr, residuals)
        third_model.fit(x_arr, residuals)

        self.estimators_ = [cb_model, et_model, third_model]
        self.weights_ = [0.45, 0.30, 0.25]
        self.used_tabpfn_ = False
        self.actual_engine_ = "catboost_et_hgb_cpu"
        self.is_fitted_ = True
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict target values for query formulations."""
        check_is_fitted(self, ["n_features_in_", "estimators_", "weights_", "is_fitted_"])
        x_arr = np.asarray(check_array(X, dtype=np.float64), dtype=np.float64)

        if self.base_linear_ is not None:
            pred = np.asarray(self.base_linear_.predict(x_arr), dtype=np.float64).reshape(-1)
        else:
            pred = np.zeros(x_arr.shape[0], dtype=np.float64)

        for estimator, weight in zip(self.estimators_, self.weights_, strict=True):
            est_pred = np.asarray(estimator.predict(x_arr), dtype=np.float64).reshape(-1)
            pred = pred + weight * est_pred

        return pred


def build_formulation_pipeline(
    *,
    use_tabpfn: bool = False,
    device: str = "cpu",
    random_state: int = 42,
    allow_cpu_fallback: bool = False,
) -> Pipeline:
    """Build a leakage-free sklearn Pipeline with median imputation and scaling inside folds."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "model",
                FormulationEnsembleRegressor(
                    use_tabpfn=use_tabpfn,
                    device=device,
                    random_state=random_state,
                    allow_cpu_fallback=allow_cpu_fallback,
                ),
            ),
        ]
    )
