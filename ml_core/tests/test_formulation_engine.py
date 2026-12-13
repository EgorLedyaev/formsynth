"""Comprehensive Stage 2 Formulation Engine tests: ensemble, MAPIE v1, OOD, zero-leakage."""

from __future__ import annotations

import os
import pathlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from colab.colab_gpu_worker import app as colab_worker_app
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.base import clone

from ml_core import (
    ColabRemoteBackend,
    ComputeBackendUnavailableError,
    FormulationEnsembleRegressor,
    GPUWorkerBackend,
    LedoitWolfKnnOODDetector,
    LocalCPUBackend,
    MapieConformalPredictor,
    OODStatus,
    OODSummarySchema,
    PropertyPredictionInterval,
    RetrotestPredictionPoint,
    RetrotestRequest,
    SplitMode,
    build_formulation_pipeline,
)
from ml_core.compute.colab_remote import FORBIDDEN_PII_KEYS
from ml_core.compute.local_cpu import LOCAL_CPU_MODEL_VERSION


def _make_nonlinear_simplex_dataset(
    *,
    n_rows: int = 60,
    seed: int = 77,
    include_missing_x: bool = True,
) -> tuple[list[list[float | None]], dict[str, list[float | None]], list[date | None]]:
    """Build a synthetic nonlinear polymer compound dataset on the 100% simplex."""
    rng = np.random.default_rng(seed)
    pp = rng.uniform(50.0, 75.0, size=n_rows)
    talc = rng.uniform(10.0, 30.0, size=n_rows)
    poe = rng.uniform(4.0, 18.0, size=n_rows)
    additive = np.clip(100.0 - (pp + talc + poe), 1.0, 10.0)
    raw = np.column_stack([pp, talc, poe, additive])
    shares = 100.0 * raw / np.sum(raw, axis=1, keepdims=True)
    temp_c = rng.uniform(200.0, 230.0, size=n_rows)

    # Strongly nonlinear impact strength (quadratic saturation + talc*POE interaction + sinusoidal)
    impact = (
        10.0
        + 0.95 * shares[:, 2]
        - 0.048 * (shares[:, 2] ** 2)
        + 0.025 * shares[:, 1] * shares[:, 2]
        - 0.16 * shares[:, 1]
        + 2.4 * np.sin((shares[:, 0] - 55.0) / 4.0)
        + rng.normal(0.0, 0.28, size=n_rows)
    )
    # Smooth modulus
    modulus = (
        1600.0
        + 68.0 * shares[:, 1]
        - 42.0 * shares[:, 2]
        + 1.2 * (temp_c - 215.0)
        + rng.normal(0.0, 25.0, size=n_rows)
    )

    x_rows: list[list[float | None]] = []
    for idx in range(n_rows):
        t_val: float | None = float(temp_c[idx])
        if include_missing_x and idx % 9 == 0:
            t_val = None
        x_rows.append(
            [
                float(shares[idx, 0]),
                float(shares[idx, 1]),
                float(shares[idx, 2]),
                float(shares[idx, 3]),
                t_val,
            ]
        )

    start_day = date(2025, 1, 5)
    dates: list[date | None] = [start_day + timedelta(days=idx * 4) for idx in range(n_rows)]

    y_map: dict[str, list[float | None]] = {
        "impact_kj_m2": [float(v) for v in impact],
        "modulus_mpa": [float(v) for v in modulus],
    }
    return x_rows, y_map, dates


def test_schema_extensions_missing_x_censored_masks_and_ood_summary() -> None:
    x_rows, y_map, dates = _make_nonlinear_simplex_dataset(n_rows=15, include_missing_x=True)
    censored = {"impact_kj_m2": [i == 3 for i in range(15)]}

    req = RetrotestRequest(
        feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
        target_names=["impact_kj_m2", "modulus_mpa"],
        X=x_rows,
        y=y_map,
        censored_masks=censored,
        dates=dates,
        mode=SplitMode.KFOLD,
    )
    assert req.X[0][4] is None
    assert req.censored_masks is not None and req.censored_masks["impact_kj_m2"][3] is True

    # Reject NaN / Inf in X
    bad_x_nan = [list(r) for r in x_rows]
    bad_x_nan[1][0] = float("nan")
    with pytest.raises(ValidationError):
        RetrotestRequest(
            feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
            target_names=["impact_kj_m2"],
            X=bad_x_nan,
            y={"impact_kj_m2": y_map["impact_kj_m2"]},
        )

    bad_x_inf = [list(r) for r in x_rows]
    bad_x_inf[2][1] = float("inf")
    with pytest.raises(ValidationError):
        RetrotestRequest(
            feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
            target_names=["impact_kj_m2"],
            X=bad_x_inf,
            y={"impact_kj_m2": y_map["impact_kj_m2"]},
        )

    # Reject unknown target or mismatched length in censored_masks
    with pytest.raises(ValidationError):
        RetrotestRequest(
            feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
            target_names=["impact_kj_m2"],
            X=x_rows,
            y={"impact_kj_m2": y_map["impact_kj_m2"]},
            censored_masks={"nonexistent_target": [False] * 15},
        )
    with pytest.raises(ValidationError):
        RetrotestRequest(
            feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
            target_names=["impact_kj_m2"],
            X=x_rows,
            y={"impact_kj_m2": y_map["impact_kj_m2"]},
            censored_masks={"impact_kj_m2": [False] * 10},
        )

    # OODSummarySchema invariants
    valid_summary = OODSummarySchema(
        p90_threshold=1.25,
        p97_threshold=1.60,
        in_domain_count=34,
        borderline_count=4,
        ood_high_risk_count=2,
    )
    assert valid_summary.p97_threshold >= valid_summary.p90_threshold

    with pytest.raises(ValidationError):
        OODSummarySchema(
            p90_threshold=2.0,
            p97_threshold=1.5,
            in_domain_count=10,
            borderline_count=0,
            ood_high_risk_count=0,
        )

    # Backwards-compatible RetrotestPredictionPoint defaults
    pt = RetrotestPredictionPoint(
        row_index=0,
        y_true=12.0,
        y_pred=PropertyPredictionInterval(y_hat=12.1, y_low=11.0, y_high=13.2),
    )
    assert pt.ood_status is None
    assert pt.ood_distance is None
    assert pt.is_censored is False


def test_ensemble_sklearn_clone_tiny_folds_and_tabpfn_guard() -> None:
    est = FormulationEnsembleRegressor(use_tabpfn=False, device="cpu", random_state=17)
    cloned = clone(est)
    assert isinstance(cloned, FormulationEnsembleRegressor)
    assert cloned.use_tabpfn is False
    assert cloned.device == "cpu"
    assert cloned.random_state == 17

    rng = np.random.default_rng(11)
    for n_rows in (6, 12, 24):
        x_mat = rng.normal(size=(n_rows, 4))
        x_mat[0, 2] = np.nan
        y_vec = 3.0 * x_mat[:, 0] - 1.5 * x_mat[:, 1] + rng.normal(0.0, 0.1, size=n_rows)
        pipe = build_formulation_pipeline(use_tabpfn=False, random_state=17)
        pipe.fit(x_mat, y_vec)
        preds = pipe.predict(x_mat)
        assert preds.shape == (n_rows,)
        assert np.all(np.isfinite(preds))

    # TabPFN unavailable guard (no torch import!)
    x_small = rng.normal(size=(15, 3))
    y_small = rng.normal(size=15)
    tabpfn_strict = FormulationEnsembleRegressor(use_tabpfn=True, allow_cpu_fallback=False)
    with pytest.raises(ComputeBackendUnavailableError):
        tabpfn_strict.fit(x_small, y_small)

    # CPU fallback works cleanly when explicitly enabled
    tabpfn_fallback = FormulationEnsembleRegressor(use_tabpfn=True, allow_cpu_fallback=True)
    tabpfn_fallback.fit(x_small, y_small)
    assert tabpfn_fallback.predict(x_small[:3]).shape == (3,)

    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules


def test_ood_detector_singular_simplex_and_extreme_point() -> None:
    rng = np.random.default_rng(99)
    n_train = 80
    pp = rng.uniform(60.0, 75.0, size=n_train)
    talc = rng.uniform(12.0, 22.0, size=n_train)
    poe = rng.uniform(6.0, 14.0, size=n_train)
    add = np.clip(100.0 - (pp + talc + poe), 0.5, 8.0)
    raw = np.column_stack([pp, talc, poe, add])
    # Exact rank-deficient 100% simplex matrix (sum(x_i) == 100.0 for every row)
    x_simplex = 100.0 * raw / np.sum(raw, axis=1, keepdims=True)
    assert np.allclose(np.sum(x_simplex, axis=1), 100.0)

    detector = LedoitWolfKnnOODDetector()
    detector.fit(x_simplex)
    assert detector.p90_threshold > 0.0
    assert detector.p97_threshold >= detector.p90_threshold

    center_point = np.median(x_simplex, axis=0, keepdims=True)
    # Impossible extreme formulation far outside training domain
    extreme_point = np.array([[10.0, 75.0, 14.0, 1.0]], dtype=np.float64)

    scored = detector.score_points(np.vstack([center_point, extreme_point]))
    center_status, center_dist = scored[0]
    extreme_status, extreme_dist = scored[1]

    assert center_status == OODStatus.IN_DOMAIN
    assert center_dist <= detector.p90_threshold
    assert extreme_status == OODStatus.OOD_HIGH_RISK
    assert extreme_dist > detector.p97_threshold


def test_mapie_conformal_predictor_intervals_and_empirical_picp() -> None:
    x_rows, y_map, _ = _make_nonlinear_simplex_dataset(
        n_rows=120,
        seed=2026,
        include_missing_x=True,
    )
    x_all = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in x_rows],
        dtype=np.float64,
    )
    y_all = np.asarray(y_map["impact_kj_m2"], dtype=np.float64)

    x_tr, y_tr = x_all[:80], y_all[:80]
    x_te, y_te = x_all[80:], y_all[80:]

    conformal = MapieConformalPredictor(
        build_formulation_pipeline(use_tabpfn=False, random_state=42),
        alpha=0.10,
        cv=5,
        random_state=42,
    )
    conformal.fit(x_tr, y_tr)
    assert conformal.used_mapie is True

    y_hat, y_low, y_high = conformal.predict_interval(x_te)
    assert np.all(np.isfinite(y_hat))
    assert np.all(np.isfinite(y_low))
    assert np.all(np.isfinite(y_high))
    assert np.all(y_low < y_hat)
    assert np.all(y_hat < y_high)

    picp = float(np.mean((y_te >= y_low) & (y_te <= y_high)))
    assert 0.75 <= picp <= 1.0

    # Verify tiny-fold fallback works cleanly without touching test rows
    tiny_conformal = MapieConformalPredictor(
        build_formulation_pipeline(use_tabpfn=False, random_state=42),
        alpha=0.10,
        cv=5,
        random_state=42,
    )
    tiny_conformal.fit(x_tr[:7], y_tr[:7])
    assert tiny_conformal.used_mapie is False
    t_hat, t_low, t_high = tiny_conformal.predict_interval(x_te[:5])
    assert np.all(t_low < t_hat)
    assert np.all(t_hat < t_high)


def test_zero_data_leakage_mutating_test_row_and_imputing_none() -> None:
    x_rows, y_map, dates = _make_nonlinear_simplex_dataset(
        n_rows=45,
        seed=55,
        include_missing_x=True,
    )
    req_base = RetrotestRequest(
        feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
        target_names=["impact_kj_m2"],
        X=x_rows,
        y={"impact_kj_m2": y_map["impact_kj_m2"]},
        dates=dates,
        mode=SplitMode.TIME_SPLIT,
        alpha=0.10,
    )

    backend = LocalCPUBackend()
    resp_base = backend.run_retrotest(req_base)
    assert resp_base.ood_summary is not None

    # Mutate ONLY the last held-out test row (index 44) with extreme feature & target values
    mutated_x = [list(row) for row in x_rows]
    mutated_x[44] = [5.0, 90.0, 4.0, 1.0, 950.0]
    mutated_y = {"impact_kj_m2": list(y_map["impact_kj_m2"])}
    mutated_y["impact_kj_m2"][44] = 9999.0

    req_mut = req_base.model_copy(update={"X": mutated_x, "y": mutated_y})
    resp_mut = backend.run_retrotest(req_mut)
    assert resp_mut.ood_summary is not None

    # 1. OOD thresholds MUST be bit-for-bit identical (fitted strictly on train fold)
    assert resp_base.ood_summary.p90_threshold == pytest.approx(
        resp_mut.ood_summary.p90_threshold,
        rel=0.0,
        abs=1e-12,
    )
    assert resp_base.ood_summary.p97_threshold == pytest.approx(
        resp_mut.ood_summary.p97_threshold,
        rel=0.0,
        abs=1e-12,
    )

    # 2. All OTHER held-out test rows must have IDENTICAL predictions, intervals, and OOD scores
    base_pts = {pt.row_index: pt for pt in resp_base.predictions["impact_kj_m2"]}
    mut_pts = {pt.row_index: pt for pt in resp_mut.predictions["impact_kj_m2"]}
    assert set(base_pts.keys()) == set(mut_pts.keys())
    assert 44 in mut_pts

    for idx in base_pts:
        if idx == 44:
            continue
        assert base_pts[idx].y_pred.y_hat == pytest.approx(mut_pts[idx].y_pred.y_hat)
        assert base_pts[idx].y_pred.y_low == pytest.approx(mut_pts[idx].y_pred.y_low)
        assert base_pts[idx].y_pred.y_high == pytest.approx(mut_pts[idx].y_pred.y_high)
        assert base_pts[idx].ood_status == mut_pts[idx].ood_status
        assert base_pts[idx].ood_distance == pytest.approx(mut_pts[idx].ood_distance)

    # 3. The extreme mutated test row itself is flagged OOD_HIGH_RISK
    assert mut_pts[44].ood_status == OODStatus.OOD_HIGH_RISK
    assert mut_pts[44].ood_distance is not None
    assert mut_pts[44].ood_distance > resp_mut.ood_summary.p97_threshold


def test_local_cpu_retrotest_kfold_and_time_split_stage2_metrics() -> None:
    x_rows, y_map, dates = _make_nonlinear_simplex_dataset(
        n_rows=55,
        seed=303,
        include_missing_x=True,
    )
    censored_masks = {
        "impact_kj_m2": [idx in (4, 17, 50) for idx in range(55)],
        "modulus_mpa": [False] * 55,
    }
    backend = LocalCPUBackend()

    # 1. K-Fold retrotest
    req_kf = RetrotestRequest(
        feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
        target_names=["impact_kj_m2", "modulus_mpa"],
        X=x_rows,
        y=y_map,
        censored_masks=censored_masks,
        dates=dates,
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )
    resp_kf = backend.run_retrotest(req_kf)
    assert resp_kf.model_version == LOCAL_CPU_MODEL_VERSION
    assert resp_kf.ood_summary is not None
    assert (
        resp_kf.ood_summary.in_domain_count
        + resp_kf.ood_summary.borderline_count
        + resp_kf.ood_summary.ood_high_risk_count
        == 55
    )

    metrics_by_name = {m.property_name: m for m in resp_kf.metrics}
    # Nonlinear ensemble must dramatically outperform linear Ridge baseline on nonlinear impact
    impact_m = metrics_by_name["impact_kj_m2"]
    assert impact_m.r2 > 0.70
    assert impact_m.r2 > impact_m.baseline_r2 + 0.30
    assert impact_m.mae < impact_m.baseline_mae
    assert impact_m.rmse >= impact_m.mae
    assert 0.70 <= impact_m.picp <= 1.0
    assert impact_m.n_evaluated == 55

    # Verify censored flags and per-point OOD annotations
    impact_pts = {pt.row_index: pt for pt in resp_kf.predictions["impact_kj_m2"]}
    for idx in (4, 17, 50):
        assert impact_pts[idx].is_censored is True
    assert impact_pts[0].is_censored is False
    for pt in impact_pts.values():
        assert pt.ood_status is not None
        assert pt.ood_distance is not None and pt.ood_distance >= 0.0
        assert pt.y_pred.y_low < pt.y_pred.y_hat < pt.y_pred.y_high

    # 2. Time-split retrotest
    req_ts = req_kf.model_copy(update={"mode": SplitMode.TIME_SPLIT})
    resp_ts = backend.run_retrotest(req_ts)
    assert resp_ts.mode == SplitMode.TIME_SPLIT
    assert resp_ts.ood_summary is not None
    expected_n_test = int(round(0.20 * 55))
    assert (
        resp_ts.ood_summary.in_domain_count
        + resp_ts.ood_summary.borderline_count
        + resp_ts.ood_summary.ood_high_risk_count
        == expected_n_test
    )
    for m in resp_ts.metrics:
        assert m.n_evaluated == expected_n_test
        assert m.r2 > 0.55
        assert 0.0 <= m.picp <= 1.0
    ts_impact = {m.property_name: m for m in resp_ts.metrics}["impact_kj_m2"]
    assert ts_impact.r2 > ts_impact.baseline_r2 + 0.40


def test_real_dirty_compound_log_excel_retrotest() -> None:
    excel_path = pathlib.Path("data/samples/dirty_compound_log.xlsx")
    if not excel_path.exists():
        pytest.skip("Sample Excel dataset data/samples/dirty_compound_log.xlsx not present.")
    openpyxl = pytest.importorskip("openpyxl")

    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb["Журнал_2025_2026"]
    raw_rows = list(ws.iter_rows(values_only=True))[3:]

    def _parse_cell(val: Any) -> tuple[float | None, bool]:
        if val is None:
            return None, False
        if isinstance(val, (int, float)):
            return float(val), False
        text = str(val).strip().replace(",", ".")
        if text in ("", "н/д", "N/A", "-"):
            return None, False
        if text.startswith("<"):
            return 0.5 * float(text[1:].strip()), True
        if text.startswith(">"):
            return float(text[1:].strip()), True
        return float(text), False

    x_rows: list[list[float | None]] = []
    dates: list[date | None] = []
    y_charpy: list[float | None] = []
    y_mfi: list[float | None] = []
    y_mod: list[float | None] = []
    cens_charpy: list[bool] = []
    cens_mfi: list[bool] = []
    cens_mod: list[bool] = []

    for row in raw_rows:
        if row[0] is None:
            continue
        charpy_v, charpy_c = _parse_cell(row[10])
        mfi_v, mfi_c = _parse_cell(row[11])
        mod_v, mod_c = _parse_cell(row[12])
        # Exclude the 2 protocol-flagged gross typos (PP-T-031 Charpy=72, PP-T-040 MFI=57)
        if (charpy_v is not None and charpy_v > 50.0) or (mfi_v is not None and mfi_v > 30.0):
            continue
        feats = [_parse_cell(cell)[0] for cell in row[2:10]]
        x_rows.append(feats)
        dates.append(datetime.strptime(str(row[1]), "%d.%m.%Y").date())
        y_charpy.append(charpy_v)
        y_mfi.append(mfi_v)
        y_mod.append(mod_v)
        cens_charpy.append(charpy_c)
        cens_mfi.append(mfi_c)
        cens_mod.append(mod_c)

    assert len(x_rows) == 43
    assert any(cens_charpy)

    req_kf = RetrotestRequest(
        feature_names=[
            "PP_01030",
            "TALC_M15",
            "POE_8150",
            "CN815",
            "IRGANOX_1010",
            "CAST",
            "TEMP_C",
            "RPM",
        ],
        target_names=["charpy_kj_m2", "mfi_g_10min", "flex_modulus_mpa"],
        X=x_rows,
        y={
            "charpy_kj_m2": y_charpy,
            "mfi_g_10min": y_mfi,
            "flex_modulus_mpa": y_mod,
        },
        censored_masks={
            "charpy_kj_m2": cens_charpy,
            "mfi_g_10min": cens_mfi,
            "flex_modulus_mpa": cens_mod,
        },
        dates=dates,
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )

    backend = LocalCPUBackend()
    resp_kf = backend.run_retrotest(req_kf)
    kf_map = {m.property_name: m for m in resp_kf.metrics}
    assert kf_map["charpy_kj_m2"].r2 > 0.72
    assert kf_map["mfi_g_10min"].r2 > 0.85
    assert kf_map["flex_modulus_mpa"].r2 > 0.95
    assert all(m.picp >= 0.75 for m in resp_kf.metrics)
    assert sum(1 for pt in resp_kf.predictions["charpy_kj_m2"] if pt.is_censored) == 1
    assert resp_kf.ood_summary is not None

    req_ts = req_kf.model_copy(update={"mode": SplitMode.TIME_SPLIT})
    resp_ts = backend.run_retrotest(req_ts)
    ts_map = {m.property_name: m for m in resp_ts.metrics}
    assert ts_map["charpy_kj_m2"].r2 > 0.75
    assert ts_map["mfi_g_10min"].r2 > 0.65
    assert ts_map["flex_modulus_mpa"].r2 > 0.92


@contextmanager
def _temp_env(updates: dict[str, str | None]) -> Iterator[None]:
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def test_colab_remote_stage2_serialization_and_gpu_worker_guard() -> None:
    x_rows, y_map, dates = _make_nonlinear_simplex_dataset(
        n_rows=20,
        seed=88,
        include_missing_x=True,
    )
    req = RetrotestRequest(
        feature_names=["PP", "TALC", "POE", "ADD", "TEMP_C"],
        target_names=["impact_kj_m2"],
        X=x_rows,
        y={"impact_kj_m2": y_map["impact_kj_m2"]},
        censored_masks={"impact_kj_m2": [idx == 2 for idx in range(20)]},
        dates=dates,
        mode=SplitMode.TIME_SPLIT,
    )

    serialized_payload = req.model_dump(mode="json")
    assert serialized_payload["X"][0][4] is None
    assert serialized_payload["censored_masks"]["impact_kj_m2"][2] is True

    with (
        _temp_env({"COLAB_WORKER_TOKEN": "stage2-token"}),
        TestClient(colab_worker_app) as test_client,
    ):
        remote = ColabRemoteBackend(
            base_url=str(test_client.base_url),
            token="stage2-token",
            client=test_client,
        )
        resp = remote.run_retrotest(req)
        assert resp.ood_summary is not None

    # Ensure zero PII keys exist in outbound Stage 2 payload
    def _all_keys(obj: Any) -> set[str]:
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k).lower())
                keys.update(_all_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                keys.update(_all_keys(item))
        return keys

    assert _all_keys(serialized_payload).isdisjoint(FORBIDDEN_PII_KEYS)

    # GPUWorkerBackend.run_retrotest raises ComputeBackendUnavailableError without importing torch
    gpu_backend = GPUWorkerBackend()
    with pytest.raises(ComputeBackendUnavailableError):
        gpu_backend.run_retrotest(req)
    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules
