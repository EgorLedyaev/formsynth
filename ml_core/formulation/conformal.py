"""Heteroscedastic & MAPIE v1 cross-conformal prediction intervals (CV+) for Core 1."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
from mapie.regression import CrossConformalRegressor
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GroupKFold, KFold

from ml_core.formulation.physics import clip_non_negative_predictions

_MIN_RESIDUAL_SCALE_RATIO = 1e-6
_MIN_RESIDUAL_ABS_FLOOR = 1e-9
_SIGMA_STD_FLOOR_RATIO = 0.30
_SIGMA_RESIDUAL_FLOOR_RATIO = 0.20


def _unwrap_terminal_model(estimator: Any) -> Any:
    """Return the terminal regressor inside an sklearn Pipeline (or the estimator itself)."""
    named_steps = getattr(estimator, "named_steps", None)
    if isinstance(named_steps, dict) and "model" in named_steps:
        return named_steps["model"]
    if hasattr(estimator, "steps") and estimator.steps:
        return estimator.steps[-1][1]
    return estimator


def _supports_member_std(estimator: Any) -> bool:
    """Return True if the estimator (or its Pipeline terminal step) exposes predict_member_std."""
    terminal = _unwrap_terminal_model(estimator)
    return callable(getattr(terminal, "predict_member_std", None))


def _accepts_groups_param(estimator: Any) -> bool:
    """Return True if ``estimator.fit`` accepts a ``groups`` keyword argument."""
    fit_fn = getattr(estimator, "fit", None)
    if not callable(fit_fn):
        return False
    try:
        sig = inspect.signature(fit_fn)
    except (TypeError, ValueError):
        return False
    return "groups" in sig.parameters


def _fit_estimator_with_groups(
    estimator: Any,
    x_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    groups_arr: NDArray[Any] | None,
) -> None:
    """Fit ``estimator``, forwarding ``groups`` into a Pipeline terminal step when supported."""
    if groups_arr is None:
        estimator.fit(x_arr, y_arr)
        return
    if hasattr(estimator, "steps") and estimator.steps:
        step_name, terminal = estimator.steps[-1]
        if _accepts_groups_param(terminal):
            estimator.fit(x_arr, y_arr, **{f"{step_name}__groups": groups_arr})
            return
        estimator.fit(x_arr, y_arr)
        return
    if _accepts_groups_param(estimator):
        estimator.fit(x_arr, y_arr, groups=groups_arr)
        return
    estimator.fit(x_arr, y_arr)


def _resolve_cv_splitter(
    n_samples: int,
    n_splits: int,
    groups_arr: NDArray[Any] | None,
    random_state: int,
) -> tuple[GroupKFold | KFold, bool]:
    """Select ``GroupKFold`` when replicate groups exist with >= ``n_splits`` unique groups."""
    if groups_arr is not None and len(groups_arr) == n_samples:
        n_unique = int(np.unique(groups_arr).size)
        if n_unique < n_samples and n_unique >= n_splits:
            return GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state), True
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state), False


def _predict_estimator_with_std(
    fitted_estimator: Any,
    x_arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute point predictions and epistemic std in one pass through Pipeline transformers."""
    if hasattr(fitted_estimator, "steps") and len(fitted_estimator.steps) >= 1:
        x_transformed: Any = x_arr
        for _, transformer in fitted_estimator.steps[:-1]:
            if transformer is not None and transformer != "passthrough":
                x_transformed = transformer.transform(x_transformed)
        terminal = fitted_estimator.steps[-1][1]
    else:
        x_transformed = x_arr
        terminal = fitted_estimator

    if callable(getattr(terminal, "predict_with_std", None)):
        pred_vals, std_vals = terminal.predict_with_std(x_transformed)
    else:
        pred_vals = terminal.predict(x_transformed)
        std_vals = terminal.predict_member_std(x_transformed)

    return (
        np.asarray(pred_vals, dtype=np.float64).reshape(-1),
        np.clip(np.asarray(std_vals, dtype=np.float64).reshape(-1), 0.0, None),
    )


def _predict_estimator_member_std(
    fitted_estimator: Any,
    x_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute per-sample epistemic std through any preceding Pipeline transformers."""
    if hasattr(fitted_estimator, "steps") and len(fitted_estimator.steps) >= 1:
        x_transformed: Any = x_arr
        for _, transformer in fitted_estimator.steps[:-1]:
            if transformer is not None and transformer != "passthrough":
                x_transformed = transformer.transform(x_transformed)
        terminal = fitted_estimator.steps[-1][1]
        std_vals = terminal.predict_member_std(x_transformed)
    else:
        std_vals = fitted_estimator.predict_member_std(x_arr)
    return np.clip(np.asarray(std_vals, dtype=np.float64).reshape(-1), 0.0, None)


class MapieConformalPredictor:
    """Locally-adaptive (heteroscedastic) CV+ and MAPIE v1 conformal predictor.

    When the wrapped estimator exposes ``predict_member_std(X)`` (such as
    ``FormulationEnsembleRegressor`` inside ``build_formulation_pipeline``), performs
    leakage-free locally-weighted CV+ calibration using normalized residuals
    ``s_i = |y_i - y_hat_{-k(i)}(x_i)| / sigma_{-k(i)}(x_i)``, where ``sigma(x)`` combines
    per-sample ensemble dispersion with a robust floor estimated strictly on the training fold.

    For plain sklearn regressors without ``predict_member_std`` (e.g., standalone ``Ridge``),
    delegates to MAPIE v1 ``CrossConformalRegressor(conformity_score="absolute", method="plus")``.
    Ultra-small folds (``n_train < 1/alpha``) fall back cleanly to inner-CV finite-sample
    conformal quantiles without touching test rows.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        *,
        alpha: float = 0.10,
        cv: int = 5,
        random_state: int = 42,
        lower_bound: float | None = None,
        heteroscedastic: bool = True,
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
        self.heteroscedastic = heteroscedastic

        self._mapie_model: CrossConformalRegressor | None = None
        self._cv_fold_models: list[Any] = []
        self._cv_sample_folds: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._cv_norm_scores: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._sigma_floor: float = 1.0
        self._fallback_model: Any = None
        self._fallback_radius: float = 0.0
        self._y_train_std: float = 0.0
        self._used_mapie: bool = False
        self._used_heteroscedastic: bool = False
        self._is_fitted: bool = False

    @property
    def used_mapie(self) -> bool:
        """Whether full CV+ conformal calibration was used (vs tiny-fold fallback)."""
        return self._used_mapie

    @property
    def is_heteroscedastic(self) -> bool:
        """Whether locally-adaptive normalized residuals were calibrated on this fit."""
        return self._used_heteroscedastic

    def _iter_fitted_inner_models(self) -> list[Any]:
        """Extract all fitted inner estimators (unwrapping sklearn Pipelines)."""
        raw_estimators: list[Any] = []
        if self._cv_fold_models:
            raw_estimators.extend(self._cv_fold_models)
        elif self._mapie_model is not None:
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

        return [_unwrap_terminal_model(est) for est in raw_estimators]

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
        """Minimum training sample count required by finite-sample CV+ quantiles."""
        confidence_level = 1.0 - self.alpha
        required = max(1.0 / confidence_level, 1.0 / self.alpha)
        return max(2, math.ceil(required))

    def _compute_sigma(self, raw_std: NDArray[np.float64], floor: float) -> NDArray[np.float64]:
        """Combine raw epistemic std with a strictly positive train-fold floor."""
        return np.asarray(
            np.sqrt(np.clip(raw_std, 0.0, None) ** 2 + (floor**2)),
            dtype=np.float64,
        )

    def _fit_heteroscedastic_cv_plus(
        self,
        x_arr: NDArray[np.float64],
        y_arr: NDArray[np.float64],
        inner_cv: int,
        groups_arr: NDArray[Any] | None = None,
    ) -> None:
        """Fit locally-weighted CV+ strictly inside ``(x_arr, y_arr)``."""
        n_train = int(x_arr.shape[0])
        splitter, use_groups = _resolve_cv_splitter(
            n_train, inner_cv, groups_arr, self.random_state
        )
        split_iter = (
            splitter.split(x_arr, y_arr, groups=groups_arr)
            if use_groups
            else splitter.split(x_arr)
        )

        fold_models: list[Any] = []
        oof_preds = np.empty(n_train, dtype=np.float64)
        oof_raw_std = np.empty(n_train, dtype=np.float64)
        sample_folds = np.empty(n_train, dtype=np.int64)

        for fold_idx, (tr_idx, val_idx) in enumerate(split_iter):
            fold_model = clone(self.estimator)
            g_tr = groups_arr[tr_idx] if groups_arr is not None else None
            _fit_estimator_with_groups(fold_model, x_arr[tr_idx], y_arr[tr_idx], g_tr)
            fold_models.append(fold_model)

            if n_train >= 800:
                val_pred, val_std = _predict_estimator_with_std(fold_model, x_arr[val_idx])
                oof_preds[val_idx] = val_pred
                oof_raw_std[val_idx] = val_std
            else:
                oof_preds[val_idx] = np.asarray(
                    fold_model.predict(x_arr[val_idx]), dtype=np.float64
                ).reshape(-1)
                oof_raw_std[val_idx] = _predict_estimator_member_std(fold_model, x_arr[val_idx])
            sample_folds[val_idx] = fold_idx

        abs_residuals = np.abs(y_arr - oof_preds)
        positive_stds = oof_raw_std[oof_raw_std > _MIN_RESIDUAL_ABS_FLOOR]
        med_std = float(np.median(positive_stds)) if positive_stds.size > 0 else 0.0
        med_res = float(np.median(abs_residuals)) if abs_residuals.size > 0 else 0.0
        scale_floor = max(
            _SIGMA_STD_FLOOR_RATIO * med_std,
            _SIGMA_RESIDUAL_FLOOR_RATIO * med_res,
            _MIN_RESIDUAL_SCALE_RATIO * max(self._y_train_std, 1.0),
            _MIN_RESIDUAL_ABS_FLOOR,
        )

        oof_sigma = self._compute_sigma(oof_raw_std, scale_floor)
        norm_scores = abs_residuals / oof_sigma

        self._cv_fold_models = fold_models
        self._cv_sample_folds = sample_folds
        self._cv_norm_scores = norm_scores
        self._sigma_floor = scale_floor
        self._used_mapie = True
        self._used_heteroscedastic = True

    def fit(
        self,
        X_train: ArrayLike,
        y_train: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> MapieConformalPredictor:
        """Fit estimator and calibrate conformal intervals strictly inside training data.

        When ``groups`` is provided and contains repeated entities (formulations or
        molecular ``InChIKey``s) with at least ``inner_cv`` unique groups, inner CV+
        calibration automatically uses ``GroupKFold`` and forwards ``groups`` into
        nested learners so replicates never leak across calibration folds.
        """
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
        groups_arr: NDArray[Any] | None = None
        if groups is not None:
            g_cand = np.asarray(groups).reshape(-1)
            if g_cand.shape[0] != n_train:
                raise ValueError(
                    f"groups length ({g_cand.shape[0]}) must match X_train rows ({n_train})."
                )
            groups_arr = g_cand

        self._y_train_std = float(np.std(y_arr)) if n_train > 1 else 0.0
        self._mapie_model = None
        self._cv_fold_models = []
        self._cv_sample_folds = np.empty(0, dtype=np.int64)
        self._cv_norm_scores = np.empty(0, dtype=np.float64)
        self._sigma_floor = 1.0
        self._fallback_model = None
        self._fallback_radius = 0.0
        self._used_mapie = False
        self._used_heteroscedastic = False

        inner_cv = min(self.cv, n_train)
        can_run_cv_plus = n_train >= self._min_mapie_samples() and inner_cv >= 2

        if can_run_cv_plus and self.heteroscedastic and _supports_member_std(self.estimator):
            self._fit_heteroscedastic_cv_plus(x_arr, y_arr, inner_cv, groups_arr=groups_arr)
            self._is_fitted = True
            return self

        if can_run_cv_plus:
            confidence_level = 1.0 - self.alpha
            cv_obj, use_groups = _resolve_cv_splitter(
                n_train, inner_cv, groups_arr, self.random_state
            )
            mapie_reg = CrossConformalRegressor(
                estimator=clone(self.estimator),
                confidence_level=confidence_level,
                conformity_score="absolute",
                method="plus",
                cv=cv_obj if use_groups else inner_cv,
                random_state=self.random_state,
            )
            try:
                if use_groups:
                    mapie_reg.fit_conformalize(x_arr, y_arr, groups=groups_arr)
                else:
                    mapie_reg.fit_conformalize(x_arr, y_arr)
                self._mapie_model = mapie_reg
                self._used_mapie = True
                self._is_fitted = True
                return self
            except ValueError:
                # Finite-sample boundary safeguard: fall back cleanly to inner-CV quantile.
                pass

        self._fit_tiny_fold_fallback(x_arr, y_arr, groups_arr=groups_arr)
        self._is_fitted = True
        return self

    def _fit_tiny_fold_fallback(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        groups_arr: NDArray[Any] | None = None,
    ) -> None:
        """Leakage-free inner-CV conformal calibration for ultra-tiny folds (n_train < 1/alpha)."""
        n_train = int(x_train.shape[0])
        point_model = clone(self.estimator)
        _fit_estimator_with_groups(point_model, x_train, y_train, groups_arr)
        self._fallback_model = point_model

        if n_train < 4:
            preds = np.asarray(point_model.predict(x_train), dtype=np.float64).reshape(-1)
            abs_residuals = np.abs(y_train - preds)
            self._fallback_radius = max(float(np.max(abs_residuals)), self._y_train_std)
            return

        inner_splits = min(self.cv, 3, n_train)
        inner_splitter, use_groups = _resolve_cv_splitter(
            n_train, inner_splits, groups_arr, self.random_state
        )
        split_iter = (
            inner_splitter.split(x_train, y_train, groups=groups_arr)
            if use_groups
            else inner_splitter.split(x_train)
        )
        oof_preds = np.empty(n_train, dtype=np.float64)

        for inner_tr, inner_val in split_iter:
            fold_model = clone(self.estimator)
            g_tr = groups_arr[inner_tr] if groups_arr is not None else None
            _fit_estimator_with_groups(fold_model, x_train[inner_tr], y_train[inner_tr], g_tr)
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

        if self._cv_fold_models:
            n_folds = len(self._cv_fold_models)
            n_queries = int(x_arr.shape[0])
            fold_preds = np.empty((n_folds, n_queries), dtype=np.float64)
            fold_sigmas = np.empty((n_folds, n_queries), dtype=np.float64)

            for fold_idx, fold_model in enumerate(self._cv_fold_models):
                f_pred, raw_std = _predict_estimator_with_std(fold_model, x_arr)
                fold_preds[fold_idx] = f_pred
                fold_sigmas[fold_idx] = self._compute_sigma(raw_std, self._sigma_floor)

            y_hat = np.mean(fold_preds, axis=0)

            # Locally-weighted finite-sample CV+ bounds (Barber et al., 2021):
            # lower_i(x) = pred_{k(i)}(x) - s_i * sigma_{k(i)}(x)
            # upper_i(x) = pred_{k(i)}(x) + s_i * sigma_{k(i)}(x)
            n_cal = int(self._cv_norm_scores.shape[0])
            low_rank = max(0, math.floor(self.alpha * (n_cal + 1)) - 1)
            high_rank = min(n_cal - 1, math.ceil((1.0 - self.alpha) * (n_cal + 1)) - 1)

            max_matrix_elems = 2_000_000
            if n_cal * n_queries <= max_matrix_elems:
                sample_preds = fold_preds[self._cv_sample_folds]
                sample_radii = (
                    self._cv_norm_scores.reshape(-1, 1) * fold_sigmas[self._cv_sample_folds]
                )
                lower_candidates = sample_preds - sample_radii
                upper_candidates = sample_preds + sample_radii
                y_low = np.partition(lower_candidates, low_rank, axis=0)[low_rank]
                y_high = np.partition(upper_candidates, high_rank, axis=0)[high_rank]
            else:
                # Chunk query columns to keep peak RAM bounded on large N_cal (3k-5k+ rows).
                chunk_size = max(64, max_matrix_elems // max(n_cal, 1))
                y_low = np.empty(n_queries, dtype=np.float64)
                y_high = np.empty(n_queries, dtype=np.float64)
                norm_col = self._cv_norm_scores.reshape(-1, 1)
                for start in range(0, n_queries, chunk_size):
                    end = min(n_queries, start + chunk_size)
                    sample_preds_c = fold_preds[self._cv_sample_folds, start:end]
                    sample_radii_c = norm_col * fold_sigmas[self._cv_sample_folds, start:end]
                    y_low[start:end] = np.partition(
                        sample_preds_c - sample_radii_c, low_rank, axis=0
                    )[low_rank]
                    y_high[start:end] = np.partition(
                        sample_preds_c + sample_radii_c, high_rank, axis=0
                    )[high_rank]
        elif self._mapie_model is not None:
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

    def predict_point(self, X_test: ArrayLike) -> NDArray[np.float64]:
        """Fast point-only prediction matching ``predict_interval`` without std overhead."""
        if not self._is_fitted:
            raise RuntimeError("MapieConformalPredictor must be fitted before calling predict.")

        x_arr = np.asarray(X_test, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        if self._cv_fold_models:
            n_folds = len(self._cv_fold_models)
            n_queries = int(x_arr.shape[0])
            fold_preds = np.empty((n_folds, n_queries), dtype=np.float64)
            for fold_idx, fold_model in enumerate(self._cv_fold_models):
                fold_preds[fold_idx] = np.asarray(
                    fold_model.predict(x_arr), dtype=np.float64
                ).reshape(-1)
            y_hat = np.mean(fold_preds, axis=0)
        elif self._mapie_model is not None:
            y_hat = np.asarray(self._mapie_model.predict(x_arr), dtype=np.float64).reshape(-1)
        else:
            y_hat = np.asarray(self._fallback_model.predict(x_arr), dtype=np.float64).reshape(-1)

        if self.lower_bound is not None:
            y_hat = np.maximum(y_hat, float(self.lower_bound))
        return np.asarray(y_hat, dtype=np.float64).reshape(-1)
