"""Permanent zero-mock tests for Package A Core 1 algorithmic upgrades.

Verifies:
1. Adaptive OOF NNLS stacking in FormulationEnsembleRegressor (weights >= 0, sum=1,
   adapts to linear vs nonlinear targets, safe fallback on ultra-small folds,
   predict_member_std positive & larger in remote/extrapolated space).
2. Heteroscedastic CV+ conformal intervals in MapieConformalPredictor:
   statistically significantly wider intervals in sparse/remote regions vs dense center
   (Mann-Whitney U p < 0.01) while maintaining empirical PICP in [0.88, 0.96] for alpha=0.10.
3. Two-phase CPU Pareto optimizer & local refinement:
   max |sum(x) - 100%| <= 1e-4, 0 box/forbidden-pair/group violations,
   and model-faithful ingredient feature_contributions relative to baseline.
4. Censored measurement error & interval coverage handling in retrotest.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.constraints import (
    refine_feasible_formulations,
    validate_candidate_constraints,
)
from ml_core.formulation.ensemble import FormulationEnsembleRegressor, build_formulation_pipeline
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.formulation.retrotest import (
    compute_censored_coverage,
    compute_censored_residuals,
    run_blind_retrotest,
)
from ml_core.schemas.common import OptimizationDirection, SplitMode
from ml_core.schemas.formulation import (
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    ProcessParamBoundsSchema,
    RetrotestRequest,
    TargetSpecSchema,
    compute_cost_per_ton,
)


def test_oof_stacking_weights_adapt_and_predict_member_std() -> None:
    """OOF NNLS weights sum to 1, adapt to linear vs nonlinear regimes, and expose epistemic std."""
    rng = np.random.default_rng(202604)
    n_train = 80
    x_train = rng.normal(0.0, 1.0, size=(n_train, 5))

    # 1. Pure linear regime -> RidgeCV should receive dominant OOF stacking weight.
    y_linear = (
        4.5 * x_train[:, 0]
        - 3.0 * x_train[:, 1]
        + 1.8 * x_train[:, 2]
        + rng.normal(0.0, 0.15, size=n_train)
    )
    ens_lin = FormulationEnsembleRegressor(use_tabpfn=False, random_state=42)
    ens_lin.fit(x_train, y_linear)

    assert len(ens_lin.weights_) == len(ens_lin.estimators_) == 4
    assert all(w >= -1e-12 for w in ens_lin.weights_)
    assert sum(ens_lin.weights_) == pytest.approx(1.0, abs=1e-6)
    ridge_idx = ens_lin.estimator_names_.index("ridge_cv")
    assert ens_lin.weights_[ridge_idx] > 0.55

    # 2. Strongly nonlinear regime -> tree learners should receive dominant OOF stacking weight.
    y_nonlin = (
        4.0 * np.sin(2.0 * x_train[:, 0])
        + 2.2 * (x_train[:, 1] ** 2)
        - 1.8 * x_train[:, 0] * x_train[:, 2]
        + rng.normal(0.0, 0.20, size=n_train)
    )
    ens_nl = FormulationEnsembleRegressor(use_tabpfn=False, random_state=42)
    ens_nl.fit(x_train, y_nonlin)
    assert all(w >= -1e-12 for w in ens_nl.weights_)
    assert sum(ens_nl.weights_) == pytest.approx(1.0, abs=1e-6)
    ridge_idx_nl = ens_nl.estimator_names_.index("ridge_cv")
    tree_weight_sum = 1.0 - ens_nl.weights_[ridge_idx_nl]
    assert tree_weight_sum > 0.65

    # 3. predict_member_std grows significantly in sparse/extrapolated region vs dense center.
    x_center = rng.normal(0.0, 0.3, size=(40, 5))
    x_remote = rng.normal(0.0, 0.4, size=(40, 5)) + np.array([3.5, -3.2, 3.0, 0.0, 0.0])
    std_center = ens_nl.predict_member_std(x_center)
    std_remote = ens_nl.predict_member_std(x_remote)
    assert np.all(np.isfinite(std_center)) and np.all(std_center >= 0.0)
    assert np.all(np.isfinite(std_remote)) and np.all(std_remote >= 0.0)
    assert float(np.mean(std_remote)) > 1.35 * float(np.mean(std_center))

    # 4. Safe regularized fallback on ultra-small folds (n < 10 and n < 4).
    for n_small in (3, 6, 9):
        ens_small = FormulationEnsembleRegressor(use_tabpfn=False, random_state=42)
        ens_small.fit(x_train[:n_small], y_linear[:n_small])
        assert sum(ens_small.weights_) == pytest.approx(1.0, abs=1e-6)
        preds = ens_small.predict(x_center[:5])
        stds = ens_small.predict_member_std(x_center[:5])
        assert preds.shape == (5,) and np.all(np.isfinite(preds))
        assert stds.shape == (5,) and np.all(np.isfinite(stds)) and np.all(stds >= 0.0)

    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules
    assert "tabpfn" not in sys.modules


def test_heteroscedastic_conformal_wider_in_sparse_region_and_calibrated_picp() -> None:
    """Sparse/remote intervals are statistically wider than dense center while PICP stays 88-96%."""
    rng = np.random.default_rng(7711)
    n_train = 140
    n_test = 240

    def _sample_x(n: int, scale: float, shift: NDArrayLike | None = None) -> np.ndarray:
        pts = rng.normal(0.0, scale, size=(n, 4))
        if shift is not None:
            pts = pts + np.asarray(shift, dtype=np.float64)
        return pts

    def _true_y(x: np.ndarray) -> np.ndarray:
        vals = (
            18.0
            + 3.2 * x[:, 0]
            - 2.4 * x[:, 1]
            + 1.6 * (x[:, 0] ** 2)
            + 1.9 * np.sin(1.7 * x[:, 2])
            - 0.9 * x[:, 1] * x[:, 3]
        )
        return np.asarray(vals, dtype=np.float64)

    x_train = _sample_x(n_train, scale=0.85)
    y_train = _true_y(x_train) + rng.normal(0.0, 0.55, size=n_train)

    x_test_id = _sample_x(n_test, scale=0.85)
    y_test_id = _true_y(x_test_id) + rng.normal(0.0, 0.55, size=n_test)

    predictor = MapieConformalPredictor(
        build_formulation_pipeline(use_tabpfn=False, random_state=42),
        alpha=0.10,
        cv=5,
        random_state=42,
        lower_bound=0.0,
    )
    predictor.fit(x_train, y_train)
    assert predictor.used_mapie is True
    assert predictor.is_heteroscedastic is True

    # 1. Empirical calibration on in-distribution test set (alpha=0.10 -> target 90%, check 88-96%).
    y_hat, y_low, y_high = predictor.predict_interval(x_test_id)
    assert np.all(y_low >= 0.0)
    assert np.all(y_low <= y_hat)
    assert np.all(y_hat <= y_high)
    picp = float(np.mean((y_test_id >= y_low) & (y_test_id <= y_high)))
    assert 0.88 <= picp <= 0.96, (
        f"Expected heteroscedastic CV+ PICP in [0.88, 0.96], got {picp:.4f}"
    )

    # 2. Compare interval widths in dense center vs sparse/remote region.
    x_dense = _sample_x(60, scale=0.35)
    x_sparse = _sample_x(60, scale=0.45, shift=[2.6, -2.4, 2.2, -1.8])
    _, low_d, high_d = predictor.predict_interval(x_dense)
    _, low_s, high_s = predictor.predict_interval(x_sparse)

    widths_dense = high_d - low_d
    widths_sparse = high_s - low_s

    stat, p_val = mannwhitneyu(widths_sparse, widths_dense, alternative="greater")
    assert stat > 0.0
    assert float(p_val) < 0.01, (
        f"Expected sparse intervals statistically wider than dense center "
        f"(mean_sparse={float(np.mean(widths_sparse)):.3f}, "
        f"mean_dense={float(np.mean(widths_dense)):.3f}, p={p_val:.4g})"
    )
    assert float(np.mean(widths_sparse)) > 1.25 * float(np.mean(widths_dense))


NDArrayLike = list[float]


def test_two_phase_optimizer_strict_constraints_and_feature_contributions() -> None:
    """Two-phase optimizer enforces max|sum-100|<=1e-4, 0 violations, and accurate contributions."""
    ingredients = [
        IngredientConstraintSchema(
            canonical_code="PP_01030", price_rub_per_kg=145.0, min_pct=55.0, max_pct=85.0
        ),
        IngredientConstraintSchema(
            canonical_code="TALC_MT", price_rub_per_kg=48.0, min_pct=5.0, max_pct=30.0
        ),
        IngredientConstraintSchema(
            canonical_code="POE_8150",
            price_rub_per_kg=395.0,
            min_pct=0.0,
            max_pct=20.0,
            is_import_replaced=True,
        ),
        IngredientConstraintSchema(
            canonical_code="POE_CN_815", price_rub_per_kg=285.0, min_pct=0.0, max_pct=20.0
        ),
        IngredientConstraintSchema(
            canonical_code="AO_1010", price_rub_per_kg=680.0, min_pct=0.2, max_pct=1.0
        ),
        IngredientConstraintSchema(
            canonical_code="CA_ST", price_rub_per_kg=240.0, min_pct=0.2, max_pct=1.5
        ),
    ]
    forbidden_pairs = [
        ForbiddenPairSchema(ingredient_a_code="POE_8150", ingredient_b_code="POE_CN_815")
    ]
    group_constraints = [
        GroupConstraintSchema(
            name="additives",
            ingredient_codes=["AO_1010", "CA_ST"],
            min_sum_pct=0.4,
            max_sum_pct=2.2,
        )
    ]
    proc_bounds = [
        ProcessParamBoundsSchema(name="extrusion_temp_c", min_value=195.0, max_value=225.0),
    ]

    rng = np.random.default_rng(1337)
    samples: list[FormulationSampleSchema] = []
    start_day = date(2025, 2, 1)
    for idx in range(36):
        use_cn = idx >= 24
        talc = float(round(rng.uniform(8.0, 26.0), 2))
        poe = float(round(rng.uniform(5.0, 16.0), 2))
        ao = float(round(rng.uniform(0.3, 0.8), 2))
        cast = float(round(rng.uniform(0.3, 1.0), 2))
        pp = float(round(100.0 - talc - poe - ao - cast, 2))
        poe_imp = 0.0 if use_cn else poe
        poe_cn = poe if use_cn else 0.0
        temp = float(round(rng.uniform(200.0, 220.0), 1))

        eff_poe = poe_imp + 0.96 * poe_cn
        impact = float(7.5 + 0.65 * eff_poe - 0.14 * talc + 0.04 * pp + rng.normal(0.0, 0.2))
        modulus = float(1400.0 + 45.0 * talc - 25.0 * eff_poe + 3.5 * pp + rng.normal(0.0, 15.0))
        shares = {
            "PP_01030": pp,
            "TALC_MT": talc,
            "POE_8150": poe_imp,
            "POE_CN_815": poe_cn,
            "AO_1010": ao,
            "CA_ST": cast,
        }
        samples.append(
            FormulationSampleSchema(
                sample_index=idx,
                experiment_date=start_day + timedelta(days=idx * 3),
                ingredient_shares=shares,
                process_params={"extrusion_temp_c": temp},
                targets={"impact_kj_m2": impact, "modulus_mpa": modulus},
                mass_sum_pct=round(sum(shares.values()), 4),
            )
        )

    baseline_shares = {
        "PP_01030": 69.0,
        "TALC_MT": 18.0,
        "POE_8150": 12.0,
        "POE_CN_815": 0.0,
        "AO_1010": 0.5,
        "CA_ST": 0.5,
    }
    prices = {ing.canonical_code: ing.price_rub_per_kg for ing in ingredients}
    baseline_cost = compute_cost_per_ton(baseline_shares, prices)

    # Direct Phase 2 refiner check.
    refined = refine_feasible_formulations(
        [(baseline_shares, {"extrusion_temp_c": 210.0})],
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        group_constraints=group_constraints,
        resolved_proc_bounds={"extrusion_temp_c": (195.0, 225.0)},
        n_samples=120,
        step_radius_pct=3.0,
        proc_step_ratio=0.05,
        random_seed=7,
    )
    assert len(refined) >= 40
    for r_shares, r_proc in refined:
        assert abs(sum(r_shares.values()) - 100.0) <= 1e-4
        assert (
            validate_candidate_constraints(
                r_shares,
                ingredients=ingredients,
                forbidden_pairs=forbidden_pairs,
                group_constraints=group_constraints,
                process_params=r_proc,
                process_param_bounds=proc_bounds,
                simplex_tol=1e-4,
            )
            == []
        )

    # Full two-phase optimization + feature_contributions check.
    req = OptimizeRequest(
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        group_constraints=group_constraints,
        process_param_bounds=proc_bounds,
        targets=[
            TargetSpecSchema(
                property_name="impact_kj_m2",
                unit="kJ/m2",
                min_limit=12.0,
                direction=OptimizationDirection.MAXIMIZE,
            ),
            TargetSpecSchema(
                property_name="modulus_mpa",
                unit="MPa",
                min_limit=1850.0,
                direction=OptimizationDirection.MAXIMIZE,
            ),
            TargetSpecSchema(
                property_name="cost_per_ton_rub",
                unit="RUB/t",
                max_limit=baseline_cost,
                direction=OptimizationDirection.MINIMIZE,
                is_cost_target=True,
            ),
        ],
        historical_samples=samples,
        baseline_cost_per_ton_rub=baseline_cost,
        baseline_ingredient_shares=baseline_shares,
        baseline_process_params={"extrusion_temp_c": 210.0},
        n_candidates=8,
        alpha=0.10,
        random_seed=42,
    )
    resp = run_multi_objective_optimization(req)
    assert len(resp.candidates) == 8

    for cand in resp.candidates:
        assert abs(sum(cand.ingredient_shares.values()) - 100.0) <= 1e-4
        assert abs(cand.mass_sum_pct - 100.0) <= 1e-4
        assert (
            validate_candidate_constraints(
                cand.ingredient_shares,
                ingredients=ingredients,
                forbidden_pairs=forbidden_pairs,
                group_constraints=group_constraints,
                process_params=cand.process_params,
                process_param_bounds=proc_bounds,
                simplex_tol=1e-4,
            )
            == []
        )
        # Contributions populated for all non-cost targets & all ingredients.
        assert set(cand.feature_contributions.keys()) == {"impact_kj_m2", "modulus_mpa"}
        for prop_contribs in cand.feature_contributions.values():
            assert set(prop_contribs.keys()) == set(prices.keys())
            assert all(np.isfinite(val) for val in prop_contribs.values())

        # Directional sanity: if TALC increased substantially vs 18%, its modulus contribution > 0.
        talc_delta = cand.ingredient_shares["TALC_MT"] - baseline_shares["TALC_MT"]
        if talc_delta >= 3.0:
            assert cand.feature_contributions["modulus_mpa"]["TALC_MT"] > 0.0
        elif talc_delta <= -3.0:
            assert cand.feature_contributions["modulus_mpa"]["TALC_MT"] < 0.0

    assert "torch" not in sys.modules
    assert "botorch" not in sys.modules


def test_censored_retrotest_metrics_zero_error_when_bound_satisfied() -> None:
    """Censored predictions satisfying <= (lt) or >= (gt) bounds incur exactly 0.0 error."""
    y_true = np.array([2.0, 2.0, 10.0, 50.0, 50.0], dtype=np.float64)
    y_pred = np.array([1.2, 2.8, 10.5, 55.0, 44.0], dtype=np.float64)
    is_cens = np.array([True, True, False, True, True], dtype=np.bool_)
    dirs: list[str | None] = ["lt", "lt", None, "gt", "gt"]

    res = compute_censored_residuals(y_true, y_pred, is_cens, dirs)  # type: ignore[arg-type]
    # idx 0 (lt, 1.2 <= 2.0): 0.0; idx 1 (lt, 2.8 > 2.0): +0.8; idx 2 (uncens): +0.5
    # idx 3 (gt, 55 >= 50): 0.0; idx 4 (gt, 44 < 50): -6.0
    np.testing.assert_allclose(res, np.array([0.0, 0.8, 0.5, 0.0, -6.0]), atol=1e-12)

    y_low = np.array([1.5, 2.5, 9.5, 45.0, 40.0], dtype=np.float64)
    y_high = np.array([3.0, 3.5, 11.0, 52.0, 48.0], dtype=np.float64)
    cov = compute_censored_coverage(y_true, y_low, y_high, is_cens, dirs)  # type: ignore[arg-type]
    assert cov.tolist() == [True, False, True, True, False]

    # End-to-end retrotest: left-censored low measurements where model predicts <= limit
    # must have strictly smaller (or equal) MAE/RMSE than uncensored evaluation.
    rng = np.random.default_rng(909)
    n = 30
    x_vals = rng.uniform(0.0, 10.0, size=(n, 3))
    y_raw = 3.0 * x_vals[:, 0] - 0.5 * x_vals[:, 1] + rng.normal(0.0, 0.25, size=n)
    # Apply left censoring at threshold 6.0 (instrument reports '<6.0' -> stored as 6.0).
    censor_limit = 6.0
    cens_mask = [bool(v <= censor_limit) for v in y_raw]
    assert sum(cens_mask) >= 4
    y_obs: list[float | None] = [
        float(censor_limit if is_c else v) for v, is_c in zip(y_raw, cens_mask, strict=True)
    ]

    base_req = RetrotestRequest(
        feature_names=["A", "B", "C"],
        target_names=["filtration_ml"],
        X=[[float(v) for v in row] for row in x_vals],
        y={"filtration_ml": y_obs},
        mode=SplitMode.KFOLD,
        n_splits=5,
        alpha=0.10,
    )
    cens_req = base_req.model_copy(
        update={
            "censored_masks": {"filtration_ml": cens_mask},
            "censored_directions": {
                "filtration_ml": ["lt" if flag else None for flag in cens_mask]
            },
        }
    )

    resp_uncens = run_blind_retrotest(base_req)
    resp_cens = run_blind_retrotest(cens_req)

    m_uncens = resp_uncens.metrics[0]
    m_cens = resp_cens.metrics[0]
    assert m_cens.mae <= m_uncens.mae
    assert m_cens.rmse <= m_uncens.rmse
    assert m_cens.r2 >= m_uncens.r2
    assert sum(1 for pt in resp_cens.predictions["filtration_ml"] if pt.is_censored) == sum(
        cens_mask
    )
