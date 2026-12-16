"""Leakage-free adaptive detrended OOF-stacking surrogate ensemble for FormSynth Core 1.

CRITICAL INVARIANT (docs/03_domain_invariants.md Section 4.1):
This module MUST NEVER import ``torch``, ``torch.cuda``, or ``tabpfn`` at module import time.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from ml_core.contracts.errors import ComputeBackendUnavailableError

_MIN_OOF_STACK_ROWS = 10
_MIN_XGB_ROWS = 15
_MIN_TINY_ENSEMBLE_ROWS = 4
_CONSTANT_TARGET_TOL = 1e-12
_RIDGE_ALPHAS: NDArray[np.float64] = np.logspace(-2, 4, 13, dtype=np.float64)


def _has_tabpfn_package() -> bool:
    """Check whether TabPFN is installed without importing torch or tabpfn."""
    return importlib.util.find_spec("tabpfn") is not None


def _has_xgboost_package() -> bool:
    """Check whether XGBoost is available."""
    return importlib.util.find_spec("xgboost") is not None


def _build_tree_learners(
    n_samples: int,
    random_state: int,
    *,
    oof_mode: bool = False,
) -> list[tuple[str, Any]]:
    """Construct nonlinear tree learners with depth/regularization adapted to ``n_samples``."""
    if n_samples < 40:
        cb_iters = 35 if oof_mode else 65
        cb_depth = 3
        cb_l2 = 6.0
        cb_lr = 0.06
        et_trees = 25 if oof_mode else 55
        et_depth = 5
        et_min_leaf = 2
        xgb_trees = 30 if oof_mode else 60
        xgb_depth = 2
        xgb_lr = 0.06
        xgb_lambda = 5.0
        n_threads = 1
    elif n_samples < 100:
        cb_iters = 45 if oof_mode else 90
        cb_depth = 4
        cb_l2 = 4.0
        cb_lr = 0.06
        et_trees = 30 if oof_mode else 70
        et_depth = 7
        et_min_leaf = 2
        xgb_trees = 40 if oof_mode else 80
        xgb_depth = 3
        xgb_lr = 0.06
        xgb_lambda = 3.5
        n_threads = 1
    elif n_samples < 800:
        cb_iters = 60 if oof_mode else 120
        cb_depth = 5
        cb_l2 = 3.0
        cb_lr = 0.05
        et_trees = 40 if oof_mode else 85
        et_depth = 8
        et_min_leaf = 2
        xgb_trees = 50 if oof_mode else 100
        xgb_depth = 3
        xgb_lr = 0.05
        xgb_lambda = 3.0
        n_threads = 1
    else:
        # Large industrial dataset scale (n_samples >= 800): fast bounded-RAM multi-threaded fit.
        cb_iters = 45 if oof_mode else 90
        cb_depth = 5
        cb_l2 = 3.0
        cb_lr = 0.07
        et_trees = 25 if oof_mode else 50
        et_depth = 10
        et_min_leaf = 2
        xgb_trees = 40 if oof_mode else 80
        xgb_depth = 4
        xgb_lr = 0.07
        xgb_lambda = 3.0
        n_threads = min(4, os.cpu_count() or 1)

    cb_model = CatBoostRegressor(
        iterations=cb_iters,
        depth=cb_depth,
        learning_rate=cb_lr,
        l2_leaf_reg=cb_l2,
        border_count=64,
        random_seed=random_state,
        verbose=0,
        allow_writing_files=False,
        thread_count=n_threads,
    )
    et_model = ExtraTreesRegressor(
        n_estimators=et_trees,
        max_depth=et_depth,
        min_samples_leaf=et_min_leaf,
        random_state=random_state,
        n_jobs=n_threads,
    )

    third_name: str
    third_model: Any
    if n_samples >= _MIN_XGB_ROWS and _has_xgboost_package():
        from xgboost import XGBRegressor  # noqa: PLC0415

        third_name = "xgb"
        third_model = XGBRegressor(
            n_estimators=xgb_trees,
            max_depth=xgb_depth,
            learning_rate=xgb_lr,
            reg_lambda=xgb_lambda,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            max_bin=64,
            random_state=random_state,
            n_jobs=n_threads,
            verbosity=0,
        )
    else:
        third_name = "hgb"
        third_model = HistGradientBoostingRegressor(
            max_iter=45 if oof_mode else 70,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=3,
            l2_regularization=3.0,
            random_state=random_state,
        )

    return [
        ("catboost", cb_model),
        ("extra_trees", et_model),
        (third_name, third_model),
    ]


def _solve_simplex_nnls(oof_preds: NDArray[np.float64], y: NDArray[np.float64]) -> list[float]:
    """Fit non-negative convex stacking weights summing to 1 via ``scipy.optimize.nnls``."""
    n_samples, n_models = oof_preds.shape
    if n_models == 0:
        return []
    if n_models == 1:
        return [1.0]

    y_scale = max(float(np.std(y)), 1.0)
    penalty = 20.0 * y_scale * float(np.sqrt(max(n_samples, 1)))
    aug_a = np.vstack([oof_preds, np.full((1, n_models), penalty, dtype=np.float64)])
    aug_b = np.concatenate([y, np.array([penalty], dtype=np.float64)])

    raw_weights, _ = nnls(aug_a, aug_b)
    raw_weights = np.clip(np.asarray(raw_weights, dtype=np.float64), 0.0, None)
    total = float(np.sum(raw_weights))
    if not np.isfinite(total) or total <= 1e-12:
        return [1.0 / n_models for _ in range(n_models)]

    norm_weights = raw_weights / total
    return [float(w) for w in norm_weights]


def _build_ridge_cv(
    x_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    groups_arr: NDArray[Any] | None,
    random_state: int,
) -> RidgeCV:
    """Build RidgeCV using GroupKFold splits when replicate groups exist, else GCV."""
    n_samples = int(x_arr.shape[0])
    if groups_arr is not None and len(groups_arr) == n_samples:
        n_unique = int(np.unique(groups_arr).size)
        if n_unique < n_samples and n_unique >= 3:
            n_splits = min(5, n_unique)
            gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = [
                (np.asarray(tr, dtype=np.intp), np.asarray(val, dtype=np.intp))
                for tr, val in gkf.split(x_arr, y_arr, groups=groups_arr)
            ]
            return RidgeCV(alphas=_RIDGE_ALPHAS, cv=splits)
    return RidgeCV(alphas=_RIDGE_ALPHAS)


def _fit_ridge_precision_inverse(
    x_arr: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.float64]:
    """Compute regularized design inverse ``(X_aug^T X_aug + alpha * I)^-1`` for leverage."""
    n_samples, n_features = x_arr.shape
    x_aug = np.hstack([x_arr, np.ones((n_samples, 1), dtype=np.float64)])
    reg = np.eye(n_features + 1, dtype=np.float64) * max(float(alpha), 1e-3)
    reg[-1, -1] = 1e-6  # minimal penalty on intercept
    gram = x_aug.T @ x_aug + reg
    try:
        inv_gram = np.linalg.pinv(gram, rcond=1e-10)
    except np.linalg.LinAlgError:
        inv_gram = np.eye(n_features + 1, dtype=np.float64) / max(float(n_samples), 1.0)
    return np.asarray(inv_gram, dtype=np.float64)


class FormulationEnsembleRegressor(BaseEstimator, RegressorMixin):
    """Adaptive leakage-free detrended OOF-stacking surrogate ensemble (Core 1).

    In ``local_cpu`` mode (``use_tabpfn=False``), builds a 4-member adaptive pool:
    1. ``RidgeCV(alphas=np.logspace(-2, 4, 13))`` — optimal L2 linear backbone.
    2. ``CatBoostRegressor`` on ``RidgeCV`` residuals (adaptive depth/L2/iterations).
    3. ``ExtraTreesRegressor`` on ``RidgeCV`` residuals (smooth randomized forest).
    4. ``XGBRegressor`` (or ``HistGradientBoostingRegressor`` on small ``N``) on ``RidgeCV``
       residuals.

    Every residual model predicts ``RidgeCV(x) + tree_j(x)`` so linear extrapolation is
    preserved in chronological ``time_split`` while pure nonlinear targets automatically
    drive ``RidgeCV`` to strong regularization (flat mean) and shift OOF NNLS weights to
    the tree learners. Non-negative weights summing to 1 are fitted via ``scipy.optimize.nnls``
    strictly on inner out-of-fold predictions inside the training fold.

    Exposes ``predict_member_std(X)`` combining ensemble member disagreement, ``ExtraTrees``
    within-forest variance, and Bayesian Ridge leverage uncertainty so heteroscedastic
    conformal intervals widen smoothly in sparse or extrapolated regions.

    In GPU mode (``use_tabpfn=True``), lazily loads ``TabPFNRegressor`` blended with
    ``CatBoostRegressor``. Never imports ``torch`` or ``tabpfn`` at module import time.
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

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> FormulationEnsembleRegressor:
        """Fit the OOF-stacked surrogate ensemble strictly on the provided training fold.

        When ``groups`` is supplied and contains repeated formulations/entities with
        enough unique groups, inner 3-fold OOF stacking and ``RidgeCV`` alpha tuning
        automatically switch to ``GroupKFold`` to eliminate replicate leakage.
        """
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

        groups_arr: NDArray[Any] | None = None
        if groups is not None:
            g_cand = np.asarray(groups).reshape(-1)
            if g_cand.shape[0] != n_samples:
                raise ValueError(
                    f"groups length ({g_cand.shape[0]}) must match X rows ({n_samples})."
                )
            groups_arr = g_cand

        # Constant target or ultra-tiny fold (< 4 rows): regularized linear model only.
        if float(np.ptp(y_arr)) <= _CONSTANT_TARGET_TOL or n_samples < _MIN_TINY_ENSEMBLE_ROWS:
            base_ridge: Any = (
                _build_ridge_cv(x_arr, y_arr, groups_arr, self.random_state)
                if n_samples >= 3
                else Ridge(alpha=1.0)
            )
            base_ridge.fit(x_arr, y_arr)
            ridge_alpha = float(getattr(base_ridge, "alpha_", 1.0))
            self.base_linear_: Any = base_ridge
            self.estimator_names_: list[str] = ["ridge_cv"]
            self.estimators_: list[Any] = [base_ridge]
            self.residual_mode_: bool = False
            self.weights_: list[float] = [1.0]
            self.ridge_inv_gram_: NDArray[np.float64] = _fit_ridge_precision_inverse(
                x_arr, ridge_alpha
            )
            self.oof_noise_scale_: float = float(np.std(y_arr))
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
                self.estimator_names_ = ["tabpfn", "catboost"]
                self.estimators_ = [tabpfn_model, catboost_model]
                self.residual_mode_ = False
                self.weights_ = [0.55, 0.45]
                self.ridge_inv_gram_ = _fit_ridge_precision_inverse(x_arr, 1.0)
                self.oof_noise_scale_ = float(np.std(y_arr)) * 0.25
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

        # Safe regularized fallback for ultra-small folds (4 <= n_samples < 10).
        if n_samples < _MIN_OOF_STACK_ROWS:
            ridge_tiny = _build_ridge_cv(x_arr, y_arr, groups_arr, self.random_state)
            ridge_tiny.fit(x_arr, y_arr)
            lin_preds = np.asarray(ridge_tiny.predict(x_arr), dtype=np.float64).reshape(-1)
            residuals = y_arr - lin_preds
            ridge_alpha = float(getattr(ridge_tiny, "alpha_", 1.0))

            if float(np.ptp(residuals)) <= _CONSTANT_TARGET_TOL:
                self.base_linear_ = ridge_tiny
                self.estimator_names_ = ["ridge_cv"]
                self.estimators_ = [ridge_tiny]
                self.residual_mode_ = False
                self.weights_ = [1.0]
            else:
                et_tiny = ExtraTreesRegressor(
                    n_estimators=45,
                    max_depth=3,
                    min_samples_leaf=2,
                    random_state=self.random_state,
                    n_jobs=1,
                )
                et_tiny.fit(x_arr, residuals)
                self.base_linear_ = ridge_tiny
                self.estimator_names_ = ["ridge_cv", "extra_trees"]
                self.estimators_ = [ridge_tiny, et_tiny]
                self.residual_mode_ = True
                self.weights_ = [0.60, 0.40]

            self.ridge_inv_gram_ = _fit_ridge_precision_inverse(x_arr, ridge_alpha)
            self.oof_noise_scale_ = max(
                float(np.std(residuals)),
                1e-6 * max(float(np.std(y_arr)), 1.0),
            )
            self.used_tabpfn_ = False
            self.actual_engine_ = "catboost_et_hgb_cpu"
            self.is_fitted_ = True
            return self

        # Leakage-free 3-fold inner OOF stacking strictly inside the provided training fold.
        n_oof_splits = 3
        use_grouped_oof = (
            groups_arr is not None
            and int(np.unique(groups_arr).size) < n_samples
            and int(np.unique(groups_arr).size) >= n_oof_splits
        )
        oof_splitter: GroupKFold | KFold
        if use_grouped_oof:
            oof_splitter = GroupKFold(
                n_splits=n_oof_splits,
                shuffle=True,
                random_state=self.random_state,
            )
            oof_iter = oof_splitter.split(x_arr, y_arr, groups=groups_arr)
        else:
            oof_splitter = KFold(
                n_splits=n_oof_splits,
                shuffle=True,
                random_state=self.random_state,
            )
            oof_iter = oof_splitter.split(x_arr)

        template_trees = _build_tree_learners(n_samples, self.random_state, oof_mode=False)
        n_models = 1 + len(template_trees)  # [ridge_cv, ridge+cb, ridge+et, ridge+xgb/hgb]
        oof_matrix = np.zeros((n_samples, n_models), dtype=np.float64)

        for fold_idx, (tr_idx, val_idx) in enumerate(oof_iter):
            x_tr, y_tr = x_arr[tr_idx], y_arr[tr_idx]
            x_val = x_arr[val_idx]
            g_tr = groups_arr[tr_idx] if groups_arr is not None else None

            fold_ridge = _build_ridge_cv(x_tr, y_tr, g_tr, self.random_state + fold_idx)
            fold_ridge.fit(x_tr, y_tr)
            tr_lin = np.asarray(fold_ridge.predict(x_tr), dtype=np.float64).reshape(-1)
            val_lin = np.asarray(fold_ridge.predict(x_val), dtype=np.float64).reshape(-1)
            tr_res = y_tr - tr_lin
            oof_matrix[val_idx, 0] = val_lin

            if float(np.ptp(tr_res)) <= _CONSTANT_TARGET_TOL:
                for m_idx in range(1, n_models):
                    oof_matrix[val_idx, m_idx] = val_lin
                continue

            fold_trees = _build_tree_learners(
                int(len(tr_idx)),
                self.random_state + 17 * (fold_idx + 1),
                oof_mode=True,
            )
            for t_idx, (_, tree_model) in enumerate(fold_trees, start=1):
                tree_model.fit(x_tr, tr_res)
                val_res_pred = np.asarray(
                    tree_model.predict(x_val), dtype=np.float64
                ).reshape(-1)
                oof_matrix[val_idx, t_idx] = val_lin + val_res_pred

        weights = _solve_simplex_nnls(oof_matrix, y_arr)
        oof_blend = oof_matrix @ np.asarray(weights, dtype=np.float64)
        oof_noise = float(np.sqrt(np.mean((y_arr - oof_blend) ** 2)))

        # Fit final base linear model + residual tree models on 100% of the training fold.
        final_ridge = _build_ridge_cv(x_arr, y_arr, groups_arr, self.random_state)
        final_ridge.fit(x_arr, y_arr)
        final_lin = np.asarray(final_ridge.predict(x_arr), dtype=np.float64).reshape(-1)
        final_res = y_arr - final_lin
        final_alpha = float(getattr(final_ridge, "alpha_", 1.0))

        final_names: list[str] = ["ridge_cv"]
        final_estimators: list[Any] = [final_ridge]

        if float(np.ptp(final_res)) <= _CONSTANT_TARGET_TOL:
            self.base_linear_ = final_ridge
            self.estimator_names_ = final_names
            self.estimators_ = final_estimators
            self.residual_mode_ = False
            self.weights_ = [1.0]
        else:
            for name, tree_model in template_trees:
                tree_model.fit(x_arr, final_res)
                final_names.append(name)
                final_estimators.append(tree_model)
            self.base_linear_ = final_ridge
            self.estimator_names_ = final_names
            self.estimators_ = final_estimators
            self.residual_mode_ = True
            self.weights_ = weights

        self.ridge_inv_gram_ = _fit_ridge_precision_inverse(x_arr, final_alpha)
        self.oof_noise_scale_ = max(oof_noise, 1e-6 * max(float(np.std(y_arr)), 1.0))
        self.used_tabpfn_ = False
        self.actual_engine_ = "catboost_et_hgb_cpu"
        self.is_fitted_ = True
        return self

    def _predict_member_matrix_and_forest_var(
        self,
        x_arr: NDArray[np.float64],
        *,
        need_forest_var: bool,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Compute ``(n_models, n_samples)`` predictions and optional ExtraTrees variance.

        For small inference batches (``n_samples <= 256``), evaluates ``ExtraTreesRegressor``
        via direct Cython ``tree_.predict`` to bypass ``joblib`` threadpool dispatch overhead
        while producing numerically identical mean and variance in a single pass.
        """
        n_queries = int(x_arr.shape[0])
        if not self.estimators_:
            return np.zeros((1, n_queries), dtype=np.float64), None

        forest_var: NDArray[np.float64] | None = None
        use_fast_et = n_queries <= 256
        x_f32: NDArray[np.float32] | None = None

        def _eval_est(est: Any) -> NDArray[np.float64]:
            nonlocal forest_var, x_f32
            if (
                isinstance(est, ExtraTreesRegressor)
                and hasattr(est, "estimators_")
                and (use_fast_et or need_forest_var)
            ):
                if x_f32 is None:
                    x_f32 = np.ascontiguousarray(x_arr, dtype=np.float32)
                tree_preds = np.vstack(
                    [
                        np.asarray(tree.tree_.predict(x_f32), dtype=np.float64).reshape(-1)
                        for tree in est.estimators_
                    ]
                )
                if need_forest_var and forest_var is None:
                    forest_var = np.var(tree_preds, axis=0, ddof=0)
                return np.asarray(np.mean(tree_preds, axis=0), dtype=np.float64).reshape(-1)
            return np.asarray(est.predict(x_arr), dtype=np.float64).reshape(-1)

        if self.residual_mode_ and self.base_linear_ is not None:
            base_pred = np.asarray(self.base_linear_.predict(x_arr), dtype=np.float64).reshape(-1)
            rows: list[NDArray[np.float64]] = [base_pred]
            for tree_est in self.estimators_[1:]:
                rows.append(base_pred + _eval_est(tree_est))
            return np.vstack(rows), forest_var

        rows = [_eval_est(estimator) for estimator in self.estimators_]
        return np.vstack(rows), forest_var

    def _predict_member_matrix(self, x_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return matrix of shape ``(n_models, n_samples)`` with each member's full prediction."""
        mat, _ = self._predict_member_matrix_and_forest_var(x_arr, need_forest_var=False)
        return mat

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict target values for query formulations via OOF-stacked convex weights."""
        check_is_fitted(self, ["n_features_in_", "estimators_", "weights_", "is_fitted_"])
        x_arr = np.asarray(check_array(X, dtype=np.float64), dtype=np.float64)
        member_preds = self._predict_member_matrix(x_arr)
        weights_arr = np.asarray(self.weights_, dtype=np.float64)
        return np.asarray(weights_arr @ member_preds, dtype=np.float64).reshape(-1)

    def _compute_std_from_member_matrix(
        self,
        x_arr: NDArray[np.float64],
        member_preds: NDArray[np.float64] | None,
        forest_var: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        """Compute per-sample epistemic std given precomputed member predictions."""
        n_queries = int(x_arr.shape[0])
        total_var = np.zeros(n_queries, dtype=np.float64)

        if member_preds is None:
            member_preds, forest_var = self._predict_member_matrix_and_forest_var(
                x_arr, need_forest_var=True
            )

        if len(self.estimators_) > 1:
            n_models = int(member_preds.shape[0])
            w_raw = np.asarray(self.weights_, dtype=np.float64)
            w_uniform = np.full(n_models, 1.0 / float(n_models), dtype=np.float64)
            w_eff = 0.80 * w_raw + 0.20 * w_uniform
            w_eff = w_eff / float(np.sum(w_eff))

            mean_pred = (w_eff @ member_preds).reshape(1, -1)
            member_var = np.sum(w_eff.reshape(-1, 1) * ((member_preds - mean_pred) ** 2), axis=0)
            total_var = total_var + np.clip(member_var, 0.0, None)

        if forest_var is not None:
            total_var = total_var + 0.25 * np.clip(forest_var, 0.0, None)

        # Bayesian Ridge leverage variance (zero leakage: uses only train-fold Gram inverse).
        if hasattr(self, "ridge_inv_gram_") and hasattr(self, "oof_noise_scale_"):
            x_aug = np.hstack([x_arr, np.ones((n_queries, 1), dtype=np.float64)])
            leverage = np.sum((x_aug @ self.ridge_inv_gram_) * x_aug, axis=1)
            leverage = np.clip(leverage, 0.0, None)
            total_var = total_var + (self.oof_noise_scale_**2) * leverage

        return np.asarray(np.sqrt(np.clip(total_var, 0.0, None)), dtype=np.float64).reshape(-1)

    def predict_with_std(
        self,
        X: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict point estimates and epistemic std in a single pass over base learners."""
        check_is_fitted(self, ["n_features_in_", "estimators_", "weights_", "is_fitted_"])
        x_arr = np.asarray(check_array(X, dtype=np.float64), dtype=np.float64)
        member_preds, forest_var = self._predict_member_matrix_and_forest_var(
            x_arr, need_forest_var=True
        )
        weights_arr = np.asarray(self.weights_, dtype=np.float64)
        y_hat = np.asarray(weights_arr @ member_preds, dtype=np.float64).reshape(-1)
        member_std = self._compute_std_from_member_matrix(x_arr, member_preds, forest_var)
        return y_hat, member_std

    def predict_member_std(self, X: ArrayLike) -> NDArray[np.float64]:
        """Estimate local epistemic uncertainty via ensemble, forest, and leverage spread.

        Combines strictly train-fold-fitted epistemic components:
        1. Weighted disagreement across the OOF-stacked base learners (with a 20% uniform
           damping floor so single-learner dominance does not collapse spread).
        2. Individual tree dispersion from ``ExtraTreesRegressor`` (when present).
        3. Bayesian Ridge leverage variance ``sigma_oof^2 * (x_aug^T H^-1 x_aug)`` so
           extrapolated/sparse points reliably receive wider uncertainty even on near-linear
           formulation targets.
        """
        check_is_fitted(self, ["n_features_in_", "estimators_", "weights_", "is_fitted_"])
        x_arr = np.asarray(check_array(X, dtype=np.float64), dtype=np.float64)
        return self._compute_std_from_member_matrix(x_arr, None, None)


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
