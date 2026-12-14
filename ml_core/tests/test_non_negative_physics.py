"""Unit and integration tests for non-negative physical property clipping (zero mocks)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.formulation.physics import (
    clip_non_negative_predictions,
    is_non_negative_physical_property,
)
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.schemas.common import OptimizationDirection, SplitMode
from ml_core.schemas.formulation import (
    FormulationSampleSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    RetrotestRequest,
    TargetSpecSchema,
)


def test_is_non_negative_physical_property_classification() -> None:
    """Strictly non-negative physical quantities are detected; signed quantities are preserved."""
    non_negative_names = [
        "Фильтрация API, мл/30мин",
        "Пластическая вязкость (PV, сП)",
        "Прочность при сжатии (МПа)",
        "Плотность (г/см3)",
        "Модуль при изгибе (МПа)",
        "Себестоимость (₽/т)",
        "API Fluid Loss (mL)",
        "PV",
        "YP",
    ]
    for name in non_negative_names:
        assert is_non_negative_physical_property(name) is True, name

    signed_names = [
        "LogS (ESOL)",
        "LogP",
        "Температура застывания (°C)",
        "Tg (°C)",
        "Zeta potential (mV)",
    ]
    for name in signed_names:
        assert is_non_negative_physical_property(name) is False, name

    # Empirical negative training values always override name heuristics.
    assert (
        is_non_negative_physical_property(
            "Прочность при сжатии (МПа)",
            y_train=np.array([-1.0, 2.0, 5.0]),
        )
        is False
    )


def test_clip_non_negative_predictions_preserves_ordering() -> None:
    """Clipping bounds predictions at 0.0 while keeping 0 <= y_low <= y_hat <= y_high."""
    y_hat, y_low, y_high = clip_non_negative_predictions(
        np.array([-0.4, 1.5, 4.0]),
        np.array([-2.1, -0.8, 2.5]),
        np.array([1.2, 3.8, 5.5]),
        lower_bound=0.0,
    )
    assert np.all(y_hat >= 0.0)
    assert np.all(y_low >= 0.0)
    assert np.all(y_low <= y_hat)
    assert np.all(y_hat <= y_high)
    assert float(y_hat[0]) == 0.0
    assert float(y_low[0]) == 0.0
    assert float(y_low[1]) == 0.0


def test_mapie_conformal_predictor_clips_near_zero_filtration() -> None:
    """MAPIE conformal intervals on noisy near-zero filtration never drop below 0.0."""
    rng = np.random.default_rng(7)
    x_train = rng.uniform(0.0, 1.0, size=(36, 3))
    # Near-zero filtration values (0.5..6.0 mL) with realistic lab noise that would
    # otherwise push raw symmetric conformal lower bounds negative.
    y_train = np.clip(0.8 + 4.0 * x_train[:, 0] + rng.normal(0.0, 1.2, size=36), 0.2, None)

    unclipped = MapieConformalPredictor(Ridge(alpha=1.0), alpha=0.10, cv=5, random_state=42)
    unclipped.fit(x_train, y_train)
    _, raw_low, _ = unclipped.predict_interval(np.array([[0.0, 0.5, 0.5]]))
    assert float(raw_low[0]) < 0.0

    clipped = MapieConformalPredictor(
        Ridge(alpha=1.0),
        alpha=0.10,
        cv=5,
        random_state=42,
        lower_bound=0.0,
    )
    clipped.fit(x_train, y_train)
    y_hat, y_low, y_high = clipped.predict_interval(np.array([[0.0, 0.5, 0.5], [0.1, 0.2, 0.8]]))

    assert np.all(y_hat >= 0.0)
    assert np.all(y_low >= 0.0)
    assert np.all(y_low <= y_hat)
    assert np.all(y_hat <= y_high)


def test_retrotest_and_optimizer_enforce_non_negative_physical_bounds() -> None:
    """End-to-end retrotest and Pareto optimizer clip filtration/viscosity intervals at >= 0."""
    rng = np.random.default_rng(19)
    n = 28
    x_rows: list[list[float | None]] = []
    filtration_vals: list[float | None] = []
    temp_vals: list[float | None] = []
    samples: list[FormulationSampleSchema] = []

    for i in range(n):
        w = float(rng.uniform(75.0, 92.0))
        poly = float(rng.uniform(1.0, 6.0))
        barite = round(100.0 - w - poly, 6)
        fl = float(max(0.2, 6.0 - 0.85 * poly + rng.normal(0.0, 1.4)))
        pour_temp = float(-18.0 + 1.5 * poly + rng.normal(0.0, 2.0))
        x_rows.append([w, poly, barite])
        filtration_vals.append(fl)
        temp_vals.append(pour_temp)
        samples.append(
            FormulationSampleSchema(
                sample_index=i,
                ingredient_shares={"WATER": w, "PAC_LV": poly, "BARITE": barite},
                targets={"Фильтрация API, мл/30мин": fl},
                mass_sum_pct=100.0,
            )
        )

    retro = run_blind_retrotest(
        RetrotestRequest(
            feature_names=["WATER", "PAC_LV", "BARITE"],
            target_names=["Фильтрация API, мл/30мин", "Температура застывания (°C)"],
            X=x_rows,
            y={
                "Фильтрация API, мл/30мин": filtration_vals,
                "Температура застывания (°C)": temp_vals,
            },
            mode=SplitMode.KFOLD,
            n_splits=4,
            alpha=0.10,
        )
    )
    for pt in retro.predictions["Фильтрация API, мл/30мин"]:
        assert pt.y_pred.y_low >= 0.0
        assert pt.y_pred.y_hat >= 0.0
        assert pt.y_pred.y_low <= pt.y_pred.y_hat <= pt.y_pred.y_high

    # Signed temperature property must still allow negative values.
    assert any(pt.y_pred.y_hat < 0.0 for pt in retro.predictions["Температура застывания (°C)"])

    opt = run_multi_objective_optimization(
        OptimizeRequest(
            ingredients=[
                IngredientConstraintSchema(
                    canonical_code="WATER",
                    price_rub_per_kg=1.0,
                    min_pct=70.0,
                    max_pct=94.0,
                ),
                IngredientConstraintSchema(
                    canonical_code="PAC_LV",
                    price_rub_per_kg=420.0,
                    min_pct=0.5,
                    max_pct=8.0,
                ),
                IngredientConstraintSchema(
                    canonical_code="BARITE",
                    price_rub_per_kg=25.0,
                    min_pct=2.0,
                    max_pct=25.0,
                ),
            ],
            targets=[
                TargetSpecSchema(
                    property_name="Фильтрация API, мл/30мин",
                    unit="мл/30мин",
                    direction=OptimizationDirection.MINIMIZE,
                    max_limit=5.0,
                )
            ],
            historical_samples=samples,
            n_candidates=5,
            alpha=0.10,
            random_seed=42,
        )
    )
    assert len(opt.candidates) == 5
    for cand in opt.candidates:
        pred = cand.predictions["Фильтрация API, мл/30мин"]
        assert pred.y_low >= 0.0
        assert pred.y_hat >= 0.0
        assert pred.y_low <= pred.y_hat <= pred.y_high
