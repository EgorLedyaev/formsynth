"""Comprehensive Stage 3 unit & edge-case tests for constraints and Pareto optimizer."""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from ml_core import (
    CandidatePassportPayload,
    ComputeBackendError,
    ComputeBackendUnavailableError,
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GoalComplianceStatus,
    GPUWorkerBackend,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    LocalCPUBackend,
    OODStatus,
    OptimizationDirection,
    OptimizeRequest,
    PassportHeader,
    ProcessParamBoundsSchema,
    PropertyPredictionInterval,
    RetrotestMetricRow,
    RetrotestPredictionPoint,
    RetrotestResponse,
    SplitMode,
    TargetSpecSchema,
    build_pareto_points,
    compute_cost_per_ton,
    enumerate_feasible_active_subsets,
    run_multi_objective_optimization,
    sample_feasible_formulations,
    validate_candidate_constraints,
)


def _make_raw_prices_ingredients() -> list[IngredientConstraintSchema]:
    """Six ingredients matching data/samples/raw_prices_limits.csv."""
    return [
        IngredientConstraintSchema(
            canonical_code="PP_01030",
            price_rub_per_kg=145.0,
            min_pct=55.0,
            max_pct=85.0,
            category="База",
        ),
        IngredientConstraintSchema(
            canonical_code="TALC_MT",
            price_rub_per_kg=48.0,
            min_pct=5.0,
            max_pct=30.0,
            category="Наполнитель",
        ),
        IngredientConstraintSchema(
            canonical_code="POE_8150",
            price_rub_per_kg=395.0,
            min_pct=0.0,
            max_pct=20.0,
            category="Модификатор_удара",
            is_import_replaced=True,
        ),
        IngredientConstraintSchema(
            canonical_code="POE_CN_815",
            price_rub_per_kg=285.0,
            min_pct=0.0,
            max_pct=20.0,
            category="Модификатор_удара",
            is_import_replaced=False,
        ),
        IngredientConstraintSchema(
            canonical_code="AO_1010",
            price_rub_per_kg=680.0,
            min_pct=0.2,
            max_pct=1.0,
            category="Стабилизатор",
        ),
        IngredientConstraintSchema(
            canonical_code="CA_ST",
            price_rub_per_kg=240.0,
            min_pct=0.2,
            max_pct=1.5,
            category="Процессинговая_добавка",
        ),
    ]


def _make_compound_43_request(*, n_candidates: int = 10) -> OptimizeRequest:
    """Build a realistic 43-batch polymer compound optimization request matching Stage 3."""
    ingredients = _make_raw_prices_ingredients()
    forbidden_pairs = [
        ForbiddenPairSchema(ingredient_a_code="POE_8150", ingredient_b_code="POE_CN_815")
    ]
    group_constraints = [
        GroupConstraintSchema(
            name="fillers",
            ingredient_codes=["TALC_MT"],
            min_sum_pct=5.0,
            max_sum_pct=30.0,
        ),
        GroupConstraintSchema(
            name="additives",
            ingredient_codes=["AO_1010", "CA_ST"],
            min_sum_pct=0.4,
            max_sum_pct=2.5,
        ),
    ]
    process_bounds = [
        ProcessParamBoundsSchema(
            name="extrusion_temp_c",
            min_value=195.0,
            max_value=225.0,
            unit="C",
        ),
        ProcessParamBoundsSchema(
            name="screw_rpm",
            min_value=220.0,
            max_value=340.0,
            unit="rpm",
        ),
    ]

    rng = np.random.default_rng(2026)
    samples: list[FormulationSampleSchema] = []
    start_day = date(2025, 1, 5)

    for idx in range(43):
        # 33 historical batches use expensive POE_8150, 10 pilot batches use cheaper POE_CN_815.
        use_analog = idx >= 33
        talc = float(round(rng.uniform(10.0, 26.0), 2))
        poe_total = float(round(rng.uniform(6.0, 16.0), 2))
        ao = float(round(rng.uniform(0.3, 0.8), 2))
        cast = float(round(rng.uniform(0.3, 1.0), 2))
        pp = float(round(100.0 - talc - poe_total - ao - cast, 2))
        poe_imp = 0.0 if use_analog else poe_total
        poe_cn = poe_total if use_analog else 0.0

        temp_c = float(round(rng.uniform(200.0, 220.0), 1))
        rpm = float(round(rng.uniform(240.0, 320.0), 1))

        # Smooth physics-inspired targets (POE_CN_815 has ~97% impact efficiency of POE_8150).
        eff_poe = poe_imp + 0.97 * poe_cn
        impact = float(
            7.0
            + 0.62 * eff_poe
            - 0.16 * talc
            + 0.05 * pp
            + 0.02 * (temp_c - 210.0)
            + rng.normal(0.0, 0.25)
        )
        modulus = float(
            1450.0
            + 42.0 * talc
            - 28.0 * eff_poe
            + 4.0 * pp
            + rng.normal(0.0, 20.0)
        )
        mfi = float(
            9.5
            + 0.08 * pp
            - 0.14 * talc
            - 0.18 * eff_poe
            + 0.05 * (temp_c - 210.0)
            + rng.normal(0.0, 0.20)
        )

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
                experiment_date=start_day + timedelta(days=idx * 4),
                ingredient_shares=shares,
                process_params={"extrusion_temp_c": temp_c, "screw_rpm": rpm},
                targets={
                    "impact_strength_kj_m2": impact,
                    "flexural_modulus_mpa": modulus,
                    "mfi_g_10min": mfi,
                },
                mass_sum_pct=round(sum(shares.values()), 4),
                passed_spec=impact >= 12.0 and modulus >= 1800.0 and 8.0 <= mfi <= 15.0,
            )
        )

    # Baseline recipe using expensive POE_8150:
    # 69% PP, 18% TALC, 12% POE_8150, 0.5% AO, 0.5% CA_ST -> 160,690 RUB/ton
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

    return OptimizeRequest(
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        group_constraints=group_constraints,
        process_param_bounds=process_bounds,
        targets=[
            TargetSpecSchema(
                property_name="impact_strength_kj_m2",
                unit="kJ/m2",
                min_limit=12.0,
                direction=OptimizationDirection.MAXIMIZE,
            ),
            TargetSpecSchema(
                property_name="flexural_modulus_mpa",
                unit="MPa",
                min_limit=1800.0,
                direction=OptimizationDirection.MAXIMIZE,
            ),
            TargetSpecSchema(
                property_name="mfi_g_10min",
                unit="g/10min",
                min_limit=8.0,
                max_limit=15.0,
                direction=OptimizationDirection.TARGET_RANGE,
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
        n_candidates=n_candidates,
        alpha=0.10,
        random_seed=42,
        candidate_id_prefix="FS-2026",
        primary_property_name="impact_strength_kj_m2",
    )


def test_process_param_bounds_schema_validation() -> None:
    valid = ProcessParamBoundsSchema(
        name="extrusion_temp_c",
        min_value=190.0,
        max_value=230.0,
        unit="C",
    )
    assert valid.min_value == 190.0
    assert valid.max_value == 230.0

    with pytest.raises(ValidationError):
        ProcessParamBoundsSchema(name="extrusion_temp_c", min_value=240.0, max_value=200.0)


def test_tight_simplex_edge_case_sum_min_99_pct() -> None:
    """When sum(min_pct) = 99.0%, every sampled point must satisfy simplex tol <= 1e-3 & bounds."""
    ingredients = [
        IngredientConstraintSchema(
            canonical_code="A", price_rub_per_kg=100.0, min_pct=60.0, max_pct=61.0
        ),
        IngredientConstraintSchema(
            canonical_code="B", price_rub_per_kg=120.0, min_pct=25.0, max_pct=26.0
        ),
        IngredientConstraintSchema(
            canonical_code="C", price_rub_per_kg=150.0, min_pct=14.0, max_pct=15.0
        ),
    ]
    assert sum(i.min_pct for i in ingredients) == pytest.approx(99.0)

    sampled = sample_feasible_formulations(ingredients, n_samples=200, random_seed=7)
    assert len(sampled) >= 50

    for shares in sampled:
        assert abs(sum(shares.values()) - 100.0) <= 1e-3
        violations = validate_candidate_constraints(shares, ingredients=ingredients)
        assert violations == []

    # Singleton polytope: sum(min_pct) = 100.0%
    singleton_ings = [
        IngredientConstraintSchema(
            canonical_code="X", price_rub_per_kg=100.0, min_pct=70.0, max_pct=80.0
        ),
        IngredientConstraintSchema(
            canonical_code="Y", price_rub_per_kg=50.0, min_pct=30.0, max_pct=40.0
        ),
    ]
    singleton = sample_feasible_formulations(singleton_ings, n_samples=20, random_seed=11)
    assert len(singleton) == 1
    assert singleton[0]["X"] == pytest.approx(70.0, abs=1e-4)
    assert singleton[0]["Y"] == pytest.approx(30.0, abs=1e-4)
    assert validate_candidate_constraints(singleton[0], ingredients=singleton_ings) == []


def test_forbidden_pairs_and_group_constraints_explore_both_branches() -> None:
    """Mutually exclusive POE_8150 <-> POE_CN_815 + group limits -> 0 violations, both explored."""
    ingredients = _make_raw_prices_ingredients()
    forbidden_pairs = [
        ForbiddenPairSchema(ingredient_a_code="POE_8150", ingredient_b_code="POE_CN_815")
    ]
    group_constraints = [
        GroupConstraintSchema(
            name="fillers",
            ingredient_codes=["TALC_MT"],
            min_sum_pct=5.0,
            max_sum_pct=30.0,
        ),
        GroupConstraintSchema(
            name="additives",
            ingredient_codes=["AO_1010", "CA_ST"],
            min_sum_pct=0.4,
            max_sum_pct=2.5,
        ),
    ]

    subsets = enumerate_feasible_active_subsets(ingredients, forbidden_pairs, group_constraints)
    assert len(subsets) == 2
    assert any("POE_8150" in s and "POE_CN_815" not in s for s in subsets)
    assert any("POE_CN_815" in s and "POE_8150" not in s for s in subsets)

    samples = sample_feasible_formulations(
        ingredients,
        forbidden_pairs,
        group_constraints,
        n_samples=400,
        random_seed=99,
    )
    assert len(samples) >= 200

    has_poe_imp = False
    has_poe_cn = False
    for shares in samples:
        violations = validate_candidate_constraints(
            shares,
            ingredients=ingredients,
            forbidden_pairs=forbidden_pairs,
            group_constraints=group_constraints,
            simplex_tol=1e-3,
        )
        assert violations == []
        assert not (shares["POE_8150"] > 1e-6 and shares["POE_CN_815"] > 1e-6)
        if shares["POE_8150"] > 1e-3:
            has_poe_imp = True
        if shares["POE_CN_815"] > 1e-3:
            has_poe_cn = True

    assert has_poe_imp
    assert has_poe_cn


def test_infeasible_constraints_raise_explicit_compute_backend_error() -> None:
    """Conflicting forbidden pairs (both min_pct > 0) or conflicting groups raise explicit error."""
    # Case 1: Two mandatory ingredients (min_pct > 0) in a forbidden pair.
    mandatory_conflict_ings = [
        IngredientConstraintSchema(
            canonical_code="BASE", price_rub_per_kg=100.0, min_pct=50.0, max_pct=90.0
        ),
        IngredientConstraintSchema(
            canonical_code="A", price_rub_per_kg=200.0, min_pct=5.0, max_pct=30.0
        ),
        IngredientConstraintSchema(
            canonical_code="B", price_rub_per_kg=250.0, min_pct=5.0, max_pct=30.0
        ),
    ]
    with pytest.raises(ComputeBackendError, match="forbidden pair"):
        enumerate_feasible_active_subsets(
            mandatory_conflict_ings,
            [ForbiddenPairSchema(ingredient_a_code="A", ingredient_b_code="B")],
            [],
        )

    # Case 2: Group constraint requires fillers >= 45%, but max filler share is 30%.
    group_conflict_ings = [
        IngredientConstraintSchema(
            canonical_code="PP", price_rub_per_kg=140.0, min_pct=50.0, max_pct=85.0
        ),
        IngredientConstraintSchema(
            canonical_code="TALC", price_rub_per_kg=50.0, min_pct=5.0, max_pct=30.0
        ),
        IngredientConstraintSchema(
            canonical_code="POE", price_rub_per_kg=300.0, min_pct=5.0, max_pct=20.0
        ),
    ]
    with pytest.raises(ComputeBackendError, match="Infeasible formulation constraints"):
        enumerate_feasible_active_subsets(
            group_conflict_ings,
            [],
            [
                GroupConstraintSchema(
                    name="impossible_fillers",
                    ingredient_codes=["TALC"],
                    min_sum_pct=45.0,
                    max_sum_pct=50.0,
                )
            ],
        )


def test_local_cpu_full_optimize_43_rows_and_passport_integration() -> None:
    """End-to-end Stage 3 test: 43 rows, 6 ingredients, 3 targets + cost, MAPIE, OOD, Passport."""
    req = _make_compound_43_request(n_candidates=10)
    backend = LocalCPUBackend()
    resp = backend.run_optimize(req)

    assert resp.n_training_samples == 43
    assert len(resp.candidates) == 10
    assert resp.model_version

    prices = {ing.canonical_code: ing.price_rub_per_kg for ing in req.ingredients}

    # Check every mathematical invariant across all 10 candidates.
    for expected_rank, cand in enumerate(resp.candidates, start=1):
        assert cand.rank == expected_rank
        assert cand.candidate_id == f"FS-2026-{expected_rank:03d}"
        assert abs(sum(cand.ingredient_shares.values()) - 100.0) <= 1e-3
        assert abs(cand.mass_sum_pct - 100.0) <= 1e-3

        violations = validate_candidate_constraints(
            cand.ingredient_shares,
            ingredients=req.ingredients,
            forbidden_pairs=req.forbidden_pairs,
            group_constraints=req.group_constraints,
            process_params=cand.process_params,
            process_param_bounds=req.process_param_bounds,
            simplex_tol=1e-3,
        )
        assert violations == []

        # Exact cost invariant
        expected_cost = compute_cost_per_ton(cand.ingredient_shares, prices)
        assert cand.cost_per_ton_rub == pytest.approx(expected_cost, abs=0.05)

        # Non-degenerate MAPIE v1 intervals for all non-cost targets
        assert set(cand.predictions.keys()) == {
            "impact_strength_kj_m2",
            "flexural_modulus_mpa",
            "mfi_g_10min",
        }
        for interval in cand.predictions.values():
            assert interval.y_low < interval.y_hat < interval.y_high
            assert interval.alpha == pytest.approx(0.10)

        # Compliance reported for all 4 targets (3 physical + cost)
        assert set(cand.compliance.keys()) == {
            "impact_strength_kj_m2",
            "flexural_modulus_mpa",
            "mfi_g_10min",
            "cost_per_ton_rub",
        }
        for status in cand.compliance.values():
            assert status in (GoalComplianceStatus.PASS, GoalComplianceStatus.RISK)

        # Valid OOD status and distance
        assert cand.ood_status in (
            OODStatus.IN_DOMAIN,
            OODStatus.BORDERLINE,
            OODStatus.OOD_HIGH_RISK,
        )
        assert cand.ood_distance >= 0.0

        # Savings fields populated against baseline
        assert cand.savings_rub_per_ton is not None
        assert cand.savings_pct is not None

    # Switching to cheaper POE_CN_815 must achieve positive cost savings vs POE_8150 baseline.
    cn_candidates = [c for c in resp.candidates if c.ingredient_shares["POE_CN_815"] > 1e-3]
    assert len(cn_candidates) >= 1
    assert any((c.savings_rub_per_ton or 0.0) > 1000.0 for c in cn_candidates)
    assert any((c.savings_pct or 0.0) > 1.0 for c in cn_candidates)

    # Verify build_pareto_points integrates seamlessly with CandidatePassportPayload.
    pareto_points = build_pareto_points(
        resp.candidates,
        primary_property_name="impact_strength_kj_m2",
        baseline_cost_per_ton_rub=req.baseline_cost_per_ton_rub,
        baseline_property_value=14.0,
    )
    assert len(pareto_points) == 11
    assert pareto_points[0].is_baseline is True
    assert pareto_points[0].candidate_id == "BASELINE"
    assert all(pt.is_baseline is False for pt in pareto_points[1:])

    dummy_pred = PropertyPredictionInterval(y_hat=14.0, y_low=13.0, y_high=15.0, alpha=0.10)
    retro = RetrotestResponse(
        mode=SplitMode.KFOLD,
        alpha=0.10,
        model_version=resp.model_version,
        metrics=[
            RetrotestMetricRow(
                property_name="impact_strength_kj_m2",
                r2=0.92,
                mae=0.30,
                rmse=0.40,
                picp=0.91,
                baseline_r2=0.85,
                baseline_mae=0.42,
                n_evaluated=43,
            )
        ],
        predictions={
            "impact_strength_kj_m2": [
                RetrotestPredictionPoint(row_index=0, y_true=14.1, y_pred=dummy_pred)
            ]
        },
    )
    passport = CandidatePassportPayload(
        header=PassportHeader(
            project_name="PP-Auto-Compound-Stage3",
            vertical="Полимерные компаунды",
            optimization_run_id="opt-stage3-001",
            generated_at=datetime.now(UTC),
            model_version=resp.model_version,
            n_historical_batches=43,
        ),
        retrotest=retro,
        candidates=resp.candidates,
        pareto_points=pareto_points,
        warnings=resp.warnings,
    )
    assert len(passport.candidates) == 10
    assert len(passport.pareto_points) == 11


def test_botorch_lazy_hook_and_gpu_worker_never_import_torch() -> None:
    """BoTorch hook falls back on CPU, raises when disabled, and never imports torch."""
    req = _make_compound_43_request(n_candidates=6)

    # Without torch/botorch installed, strict mode raises ComputeBackendUnavailableError.
    with pytest.raises(ComputeBackendUnavailableError):
        run_multi_objective_optimization(
            req,
            use_botorch=True,
            use_tabpfn=False,
            device="cpu",
            allow_cpu_fallback=False,
        )

    # With allow_cpu_fallback=True, seamlessly produces valid Pareto batch.
    fallback_resp = run_multi_objective_optimization(
        req,
        use_botorch=True,
        use_tabpfn=False,
        device="cpu",
        allow_cpu_fallback=True,
    )
    assert len(fallback_resp.candidates) == 6

    # GPUWorkerBackend.run_optimize enforces CUDA runtime lazily without importing torch.
    gpu_backend = GPUWorkerBackend()
    with pytest.raises(ComputeBackendUnavailableError):
        gpu_backend.run_optimize(req)

    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules
    assert "botorch" not in sys.modules
