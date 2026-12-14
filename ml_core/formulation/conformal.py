"""MAPIE v1 cross-conformal prediction intervals (CV+) for FormSynth Formulation Engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from mapie.regression import CrossConformalRegressor
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import KFold

from ml_core.formulation.physics import clip_non_negative_predictions

_MIN_RESIDUAL_SCALE_RATIO = 1e-6
_MIN_RESIDUAL_ABS_FLOOR = 1e-9


class MapieConformalPredictor:
    """Wrapper around MAPIE v1 ``CrossConformalRegressor`` (CV+ method="plus").

    Calibrates finite-sample distribution-free prediction intervals strictly on the
    provided training fold ``(X_train, y_train)`` with zero test-set leakage.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        *,
        alpha: float = 0.10,
        cv: int = 5,
        random_state: int = 42,
        lower_bound: float | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
        if cv < 2:
            raise ValueError(f"cv must be >= 2, got {cv}.")

        self.estimator = estimator
        self.alpha = alpha
        self.cv = cv
        self.random_state = random_state
        self.lower_bound = lower_bound

        self._mapie_model: CrossConformalRegressor | None = None
        self._fallback_model: Any = None
        self._fallback_radius: float = 0.0
        self._y_train_std: float = 0.0
        self._used_mapie: bool = False
        self._is_fitted: bool = False

    @property
    def used_mapie(self) -> bool:
        """Whether MAPIE v1 CrossConformalRegressor was used (vs tiny-fold fallback)."""
        return self._used_mapie

    def _iter_fitted_inner_models(self) -> list[Any]:
        """Extract all fitted inner estimators (unwrapping sklearn Pipelines)."""
        raw_estimators: list[Any] = []
        if self._mapie_model is not None:
            inner_reg = getattr(self._mapie_model, "_mapie_regressor", None)
            ens = getattr(inner_reg, "estimator_", None)
            fold_ests = getattr(ens, "estimators_", None)
            if fold_ests is not None:
                raw_estimators.extend(list(fold_ests))
            single_est = getattr(ens, "single_estimator_", None)
            if single_est is not None:
                raw_estimators.append(single_est)
        elif self._fallback_model is not None:
            raw_estimators.append(self._fallback_model)

        unwrapped: list[Any] = []
        for est in raw_estimators:
            named_steps = getattr(est, "named_steps", None)
            if isinstance(named_steps, dict) and "model" in named_steps:
                unwrapped.append(named_steps["model"])
            elif hasattr(est, "steps") and est.steps:
                unwrapped.append(est.steps[-1][1])
            else:
                unwrapped.append(est)
        return unwrapped

    @property
    def used_tabpfn(self) -> bool:
        """Whether any fitted inner estimator actually executed TabPFN v2."""
        return any(
            bool(getattr(m, "used_tabpfn_", False)) for m in self._iter_fitted_inner_models()
        )

    @property
    def actual_engine(self) -> str:
        """Actual surrogate engine executed inside fitted folds."""
        engines = [
            str(getattr(m, "actual_engine_", "catboost_et_hgb_cpu"))
            for m in self._iter_fitted_inner_models()
        ]
        if "tabpfn_v2_gpu" in engines:
            return "tabpfn_v2_gpu"
        if "tabpfn_v2_cpu" in engines:
            return "tabpfn_v2_cpu"
        return engines[0] if engines else "catboost_et_hgb_cpu"

    def _min_mapie_samples(self) -> int:
        """Minimum training sample count required by MAPIE v1 finite-sample quantile."""
        confidence_level = 1.0 - self.alpha
        required = max(1.0 / confidence_level, 1.0 / self.alpha)
        return max(2, math.ceil(required))

    def fit(self, X_train: ArrayLike, y_train: ArrayLike) -> MapieConformalPredictor:
        """Fit estimator and calibrate conformal intervals strictly inside training data."""
        x_arr = np.asarray(X_train, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] < 2:
            raise ValueError(
                "MapieConformalPredictor.fit requires a 2D X_train array with at least 2 rows."
            )
        y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(
                f"X_train rows ({x_arr.shape[0]}) and y_train length ({y_arr.shape[0]}) must match."
            )
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y_train must contain only finite numeric values.")

        n_train = int(x_arr.shape[0])
        self._y_train_std = float(np.std(y_arr)) if n_train > 1 else 0.0
        self._mapie_model = None
        self._fallback_model = None
        self._fallback_radius = 0.0
        self._used_mapie = False

        inner_cv = min(self.cv, n_train)
        can_try_mapie = n_train >= self._min_mapie_samples() and inner_cv >= 2

        if can_try_mapie:
            confidence_level = 1.0 - self.alpha
            mapie_reg = CrossConformalRegressor(
                estimator=clone(self.estimator),
                confidence_level=confidence_level,
                conformity_score="absolute",
                method="plus",
                cv=inner_cv,
                random_state=self.random_state,
            )
            try:
                mapie_reg.fit_conformalize(x_arr, y_arr)
                self._mapie_model = mapie_reg
                self._used_mapie = True
                self._is_fitted = True
                return self
            except ValueError:
                # Finite-sample boundary safeguard: fall back cleanly to inner-CV quantile.
                pass

        self._fit_tiny_fold_fallback(x_arr, y_arr)
        self._is_fitted = True
        return self

    def _fit_tiny_fold_fallback(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
    ) -> None:
        """Leakage-free inner-CV conformal calibration for ultra-tiny folds (n_train < 1/alpha)."""
        n_train = int(x_train.shape[0])
        point_model = clone(self.estimator)
        point_model.fit(x_train, y_train)
        self._fallback_model = point_model

        if n_train < 4:
            preds = np.asarray(point_model.predict(x_train), dtype=np.float64).reshape(-1)
            abs_residuals = np.abs(y_train - preds)
            self._fallback_radius = max(float(np.max(abs_residuals)), self._y_train_std)
            return

        inner_splits = min(self.cv, 3, n_train)
        inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=self.random_state)
        oof_preds = np.empty(n_train, dtype=np.float64)

        for inner_tr, inner_val in inner_kf.split(x_train):
            fold_model = clone(self.estimator)
            fold_model.fit(x_train[inner_tr], y_train[inner_tr])
            oof_preds[inner_val] = np.asarray(
                fold_model.predict(x_train[inner_val]),
                dtype=np.float64,
            ).reshape(-1)

        abs_residuals = np.abs(y_train - oof_preds)
        finite_sample_level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n_train))
        q_hat = float(np.quantile(abs_residuals, finite_sample_level, method="higher"))
        self._fallback_radius = max(0.0, q_hat)

    def predict_interval(
        self,
        X_test: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Predict point estimates and conformal intervals ``(y_hat, y_low, y_high)``."""
        if not self._is_fitted:
            raise RuntimeError("MapieConformalPredictor must be fitted before calling predict.")

        x_arr = np.asarray(X_test, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        if self._mapie_model is not None:
            y_pred_raw, y_pis_raw = self._mapie_model.predict_interval(
                x_arr,
                aggregate_point_predictions="mean",
            )
            y_hat = np.asarray(y_pred_raw, dtype=np.float64).reshape(-1)
            y_pis = np.asarray(y_pis_raw, dtype=np.float64)
            y_low = y_pis[:, 0, 0].astype(np.float64, copy=True)
            y_high = y_pis[:, 1, 0].astype(np.float64, copy=True)
        else:
            y_hat = np.asarray(self._fallback_model.predict(x_arr), dtype=np.float64).reshape(-1)
            y_low = y_hat - self._fallback_radius
            y_high = y_hat + self._fallback_radius

        if not (
            np.all(np.isfinite(y_hat))
            and np.all(np.isfinite(y_low))
            and np.all(np.isfinite(y_high))
        ):
            raise RuntimeError("Conformal predictor produced non-finite predictions or bounds.")

        # Enforce y_low <= y_hat <= y_high invariant.
        y_low = np.minimum(y_low, y_hat)
        y_high = np.maximum(y_high, y_hat)

        # Guarantee non-degenerate intervals whenever training targets have non-zero variance.
        if self._y_train_std > 0.0:
            min_half_width = max(
                _MIN_RESIDUAL_SCALE_RATIO * self._y_train_std,
                _MIN_RESIDUAL_ABS_FLOOR,
            )
            y_low = np.minimum(y_low, y_hat - min_half_width)
            y_high = np.maximum(y_high, y_hat + min_half_width)

        if self.lower_bound is not None:
            y_hat, y_low, y_high = clip_non_negative_predictions(
                y_hat,
                y_low,
                y_high,
                lower_bound=self.lower_bound,
            )

        return y_hat, y_low, y_high
