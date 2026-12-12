"""Comprehensive contract, invariant, and backend tests for FormSynth ml_core."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pytest
from colab.colab_gpu_worker import app as colab_worker_app
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ml_core import (
    PASSPORT_XLSX_SHEETS,
    CandidateFormulation,
    CandidatePassportPayload,
    ColabRemoteBackend,
    ColabWorkerError,
    ComputeBackendError,
    ComputeBackendType,
    ComputeBackendUnavailableError,
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GoalComplianceStatus,
    GPUWorkerBackend,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    LocalCPUBackend,
    MoleculeGenerateRequest,
    OODStatus,
    OptimizationDirection,
    OptimizeRequest,
    OptimizeResponse,
    ParetoPoint,
    PassportHeader,
    PropertyPredictionInterval,
    RetrotestMetricRow,
    RetrotestPredictionPoint,
    RetrotestRequest,
    RetrotestResponse,
    SplitMode,
    TargetSpecSchema,
    UnsupportedBackendOperationError,
    WorkerHealthResponse,
    compute_cost_per_ton,
    get_compute_backend,
)
from ml_core.compute.colab_remote import FORBIDDEN_PII_KEYS, assert_payload_has_no_pii


def _make_synthetic_compound_request(
    *,
    n_rows: int = 40,
    mode: SplitMode = SplitMode.KFOLD,
    include_dates: bool = True,
    seed: int = 123,
) -> RetrotestRequest:
    """Generate a realistic synthetic polymer compound dataset on the 100% simplex."""
    rng = np.random.default_rng(seed)
    pp = rng.uniform(55.0, 75.0, size=n_rows)
    talc = rng.uniform(10.0, 25.0, size=n_rows)
    elastomer = rng.uniform(5.0, 15.0, size=n_rows)
    additive = 100.0 - (pp + talc + elastomer)
    # Clamp additive and renormalize to exact 100%
    additive = np.clip(additive, 1.0, 10.0)
    raw_matrix = np.column_stack([pp, talc, elastomer, additive])
    shares = 100.0 * raw_matrix / np.sum(raw_matrix, axis=1, keepdims=True)

    noise_impact = rng.normal(0.0, 0.35, size=n_rows)
    noise_mfi = rng.normal(0.0, 0.25, size=n_rows)

    # Smooth physics-inspired response functions
    impact_strength = (
        8.0
        + 0.45 * shares[:, 2]
        - 0.18 * shares[:, 1]
        + 0.05 * shares[:, 0]
        + noise_impact
    )
    melt_flow_index = (
        12.0
        + 0.12 * shares[:, 0]
        - 0.22 * shares[:, 1]
        - 0.15 * shares[:, 2]
        + noise_mfi
    )

    start_day = date(2025, 1, 10)
    dates: list[date | None] | None = (
        [start_day + timedelta(days=idx * 3) for idx in range(n_rows)]
        if include_dates
        else None
    )

    return RetrotestRequest(
        feature_names=["PP_01030", "TALC_M15", "POE_8150", "AO_1010"],
        target_names=["impact_strength_kj_m2", "mfi_g_10min"],
        X=shares.tolist(),
        y={
            "impact_strength_kj_m2": [float(v) for v in impact_strength],
            "mfi_g_10min": [float(v) for v in melt_flow_index],
        },
        dates=dates,
        mode=mode,
        alpha=0.10,
        n_splits=5,
    )


def _make_sample_optimize_request() -> OptimizeRequest:
    rng = np.random.default_rng(77)
    samples: list[FormulationSampleSchema] = []
    for idx in range(15):
        talc = float(round(rng.uniform(12.0, 28.0), 2))
        poe = float(round(rng.uniform(4.0, 16.0), 2))
        pp = float(round(100.0 - talc - poe, 2))
        impact = float(8.5 + 0.45 * poe - 0.14 * talc + 0.04 * pp + rng.normal(0.0, 0.25))
        samples.append(
            FormulationSampleSchema(
                sample_index=idx,
                experiment_date=date(2025, 3, 1) + timedelta(days=idx * 2),
                ingredient_shares={"PP_01030": pp, "TALC_M15": talc, "POE_8150": poe},
                targets={"impact_strength_kj_m2": impact},
                mass_sum_pct=round(pp + talc + poe, 4),
                passed_spec=impact >= 12.0,
            )
        )

    return OptimizeRequest(
        ingredients=[
            IngredientConstraintSchema(
                canonical_code="PP_01030",
                price_rub_per_kg=145.0,
                min_pct=50.0,
                max_pct=85.0,
                category="matrix",
            ),
            IngredientConstraintSchema(
                canonical_code="TALC_M15",
                price_rub_per_kg=62.0,
                min_pct=10.0,
                max_pct=35.0,
                category="filler",
            ),
            IngredientConstraintSchema(
                canonical_code="POE_8150",
                price_rub_per_kg=310.0,
                min_pct=0.0,
                max_pct=20.0,
                category="elastomer",
            ),
        ],
        targets=[
            TargetSpecSchema(
                property_name="impact_strength_kj_m2",
                unit="kJ/m2",
                min_limit=12.0,
                direction=OptimizationDirection.MAXIMIZE,
            )
        ],
        historical_samples=samples,
        baseline_cost_per_ton_rub=144_900.0,
        n_candidates=8,
    )


def test_torch_cuda_never_imported() -> None:
    """Invariant 4.1: ml_core and API-imported modules must never import torch.cuda."""
    assert "torch.cuda" not in sys.modules
    assert "torch" not in sys.modules


def test_ingredient_and_group_bounds_validation() -> None:
    valid = IngredientConstraintSchema(
        canonical_code="PP_01030",
        price_rub_per_kg=150.0,
        min_pct=20.0,
        max_pct=80.0,
    )
    assert valid.min_pct == 20.0
    assert valid.max_pct == 80.0

    with pytest.raises(ValidationError):
        IngredientConstraintSchema(
            canonical_code="PP_01030",
            price_rub_per_kg=150.0,
            min_pct=60.0,
            max_pct=40.0,
        )

    with pytest.raises(ValidationError):
        IngredientConstraintSchema(
            canonical_code="PP_01030",
            price_rub_per_kg=-1.0,
            min_pct=0.0,
            max_pct=50.0,
        )

    with pytest.raises(ValidationError):
        GroupConstraintSchema(
            name="fillers",
            ingredient_codes=["TALC_M15", "CHALK_2"],
            min_sum_pct=45.0,
            max_sum_pct=30.0,
        )

    with pytest.raises(ValidationError):
        ForbiddenPairSchema(ingredient_a_code="ADD_A", ingredient_b_code="ADD_A")


def test_simplex_validation_on_candidate_and_optimize_request() -> None:
    pred = PropertyPredictionInterval(y_hat=14.0, y_low=12.5, y_high=15.5, alpha=0.10)

    valid_candidate = CandidateFormulation(
        rank=1,
        candidate_id="FS-2026-001",
        ingredient_shares={"PP_01030": 69.8, "TALC_M15": 20.0, "POE_8150": 10.0},
        mass_sum_pct=99.8,
        predictions={"impact_strength_kj_m2": pred},
        compliance={"impact_strength_kj_m2": GoalComplianceStatus.PASS},
        cost_per_ton_rub=144_610.0,
        ood_status=OODStatus.IN_DOMAIN,
        ood_distance=0.42,
    )
    assert valid_candidate.mass_sum_pct == pytest.approx(99.8)

    # Sum outside 100 +/- 0.5% must fail
    with pytest.raises(ValidationError):
        CandidateFormulation(
            rank=1,
            candidate_id="FS-2026-002",
            ingredient_shares={"PP_01030": 60.0, "TALC_M15": 20.0, "POE_8150": 10.0},
            mass_sum_pct=90.0,
            predictions={"impact_strength_kj_m2": pred},
            compliance={"impact_strength_kj_m2": GoalComplianceStatus.PASS},
            cost_per_ton_rub=120_000.0,
            ood_status=OODStatus.IN_DOMAIN,
            ood_distance=0.30,
        )

    # Mismatched mass_sum_pct vs sum(ingredient_shares) must fail
    with pytest.raises(ValidationError):
        CandidateFormulation(
            rank=1,
            candidate_id="FS-2026-003",
            ingredient_shares={"PP_01030": 60.0, "TALC_M15": 20.0, "POE_8150": 10.0},
            mass_sum_pct=100.0,
            predictions={"impact_strength_kj_m2": pred},
            compliance={"impact_strength_kj_m2": GoalComplianceStatus.PASS},
            cost_per_ton_rub=120_000.0,
            ood_status=OODStatus.BORDERLINE,
            ood_distance=1.2,
        )

    # Infeasible OptimizeRequest bounds (sum of max_pct < 100 - epsilon) must fail
    with pytest.raises(ValidationError):
        OptimizeRequest(
            ingredients=[
                IngredientConstraintSchema(
                    canonical_code="A", price_rub_per_kg=100.0, min_pct=0.0, max_pct=40.0
                ),
                IngredientConstraintSchema(
                    canonical_code="B", price_rub_per_kg=200.0, min_pct=0.0, max_pct=40.0
                ),
            ],
            targets=[
                TargetSpecSchema(
                    property_name="p1",
                    direction=OptimizationDirection.MAXIMIZE,
                )
            ],
            historical_samples=[
                FormulationSampleSchema(
                    sample_index=0,
                    ingredient_shares={"A": 50.0, "B": 50.0},
                    mass_sum_pct=100.0,
                )
            ],
        )


def test_compute_cost_per_ton_exact_invariant() -> None:
    shares = {"PP_01030": 70.0, "TALC_M15": 20.0, "POE_8150": 10.0}
    prices = {"PP_01030": 145.0, "TALC_M15": 62.0, "POE_8150": 310.0}
    expected = (0.70 * 145.0 + 0.20 * 62.0 + 0.10 * 310.0) * 1000.0
    assert compute_cost_per_ton(shares, prices) == pytest.approx(expected)

    with pytest.raises(KeyError):
        compute_cost_per_ton({"UNKNOWN": 100.0}, prices)

    with pytest.raises(ValueError):
        compute_cost_per_ton({"PP_01030": -5.0}, prices)


def test_mapie_interval_and_ood_enum() -> None:
    interval = PropertyPredictionInterval(y_hat=15.0, y_low=13.2, y_high=16.8, alpha=0.10)
    assert interval.y_low <= interval.y_hat <= interval.y_high

    with pytest.raises(ValidationError):
        PropertyPredictionInterval(y_hat=15.0, y_low=16.0, y_high=17.0, alpha=0.10)

    with pytest.raises(ValidationError):
        PropertyPredictionInterval(y_hat=15.0, y_low=12.0, y_high=17.0, alpha=1.0)

    assert [status.value for status in OODStatus] == [
        "IN_DOMAIN",
        "BORDERLINE",
        "OOD_HIGH_RISK",
    ]


def test_candidate_passport_payload_three_xlsx_sheets() -> None:
    pred = PropertyPredictionInterval(y_hat=14.2, y_low=13.0, y_high=15.4, alpha=0.10)
    candidate = CandidateFormulation(
        rank=1,
        candidate_id="FS-2026-001",
        ingredient_shares={"PP_01030": 70.0, "TALC_M15": 20.0, "POE_8150": 10.0},
        mass_sum_pct=100.0,
        process_params={"extrusion_temp_c": 210.0},
        predictions={"impact_strength_kj_m2": pred},
        compliance={"impact_strength_kj_m2": GoalComplianceStatus.PASS},
        cost_per_ton_rub=144_900.0,
        savings_rub_per_ton=5_100.0,
        savings_pct=3.4,
        ood_status=OODStatus.IN_DOMAIN,
        ood_distance=0.35,
    )
    retro = RetrotestResponse(
        mode=SplitMode.KFOLD,
        alpha=0.10,
        model_version="local-cpu-sklearn-gbr-v0.1",
        metrics=[
            RetrotestMetricRow(
                property_name="impact_strength_kj_m2",
                r2=0.88,
                mae=0.45,
                rmse=0.58,
                picp=0.90,
                baseline_r2=0.82,
                baseline_mae=0.55,
                n_evaluated=40,
            )
        ],
        predictions={
            "impact_strength_kj_m2": [
                RetrotestPredictionPoint(row_index=0, y_true=14.0, y_pred=pred)
            ]
        },
    )

    passport = CandidatePassportPayload(
        header=PassportHeader(
            project_name="PP-Compound-Auto-2026",
            vertical="Полимерные компаунды",
            optimization_run_id="run-001",
            generated_at=datetime.now(UTC),
            model_version="local-cpu-sklearn-gbr-v0.1",
            n_historical_batches=40,
        ),
        retrotest=retro,
        candidates=[candidate],
        pareto_points=[
            ParetoPoint(
                candidate_id="FS-2026-001",
                is_baseline=False,
                cost_per_ton_rub=144_900.0,
                primary_property_name="impact_strength_kj_m2",
                primary_property_value=14.2,
                ood_status=OODStatus.IN_DOMAIN,
            )
        ],
        warnings=["Контролировать влажность талька перед дозированием."],
    )
    assert passport.xlsx_sheets == PASSPORT_XLSX_SHEETS
    assert passport.xlsx_sheets == (
        "1_Паспорт_кандидатов",
        "2_Бланк_лаборатории",
        "3_Метрики_модели",
    )

    with pytest.raises(ValidationError):
        CandidatePassportPayload(
            header=passport.header,
            retrotest=retro,
            candidates=[candidate],
            pareto_points=passport.pareto_points,
            xlsx_sheets=("Sheet1", "Sheet2", "Sheet3"),
        )


def test_local_cpu_retrotest_kfold_and_time_split_no_leakage() -> None:
    backend = LocalCPUBackend()
    health = backend.health()
    assert health.status == "ok"
    assert health.backend == ComputeBackendType.LOCAL_CPU
    assert health.device == "cpu"

    # 1. K-Fold retrotest
    req_kf = _make_synthetic_compound_request(n_rows=40, mode=SplitMode.KFOLD)
    resp_kf = backend.run_retrotest(req_kf)
    assert resp_kf.mode == SplitMode.KFOLD
    assert len(resp_kf.metrics) == 2
    for metric in resp_kf.metrics:
        assert metric.n_evaluated == 40
        assert metric.r2 > 0.65
        assert metric.mae >= 0.0
        assert metric.rmse >= metric.mae
        assert 0.0 <= metric.picp <= 1.0
        assert metric.picp >= 0.70

    # 2. Time-split retrotest (last 20% chronologically held out)
    req_ts = _make_synthetic_compound_request(n_rows=40, mode=SplitMode.TIME_SPLIT)
    resp_ts = backend.run_retrotest(req_ts)
    assert resp_ts.mode == SplitMode.TIME_SPLIT
    for metric in resp_ts.metrics:
        assert metric.n_evaluated == 8
        assert metric.r2 > 0.50
        assert 0.0 <= metric.picp <= 1.0

    ts_points = resp_ts.predictions["impact_strength_kj_m2"]
    assert [pt.row_index for pt in ts_points] == list(range(32, 40))

    # 3. Leakage check: corrupting held-out test targets MUST NOT alter y_hat or conformal bounds
    mutated_y = {
        k: list(v) for k, v in req_ts.y.items()
    }
    for idx in range(32, 40):
        mutated_y["impact_strength_kj_m2"][idx] = 9999.0
    req_ts_mutated = req_ts.model_copy(update={"y": mutated_y})
    resp_ts_mutated = backend.run_retrotest(req_ts_mutated)

    for orig_pt, mut_pt in zip(
        resp_ts.predictions["impact_strength_kj_m2"],
        resp_ts_mutated.predictions["impact_strength_kj_m2"],
        strict=True,
    ):
        assert orig_pt.y_pred.y_hat == pytest.approx(mut_pt.y_pred.y_hat)
        assert orig_pt.y_pred.y_low == pytest.approx(mut_pt.y_pred.y_low)
        assert orig_pt.y_pred.y_high == pytest.approx(mut_pt.y_pred.y_high)


def test_local_cpu_future_stage_operations_raise_explicit_error() -> None:
    backend = LocalCPUBackend()
    opt_resp = backend.run_optimize(_make_sample_optimize_request())
    assert len(opt_resp.candidates) == 8
    assert opt_resp.n_training_samples == 15

    with pytest.raises(UnsupportedBackendOperationError) as mol_exc:
        backend.run_molecules_generate(MoleculeGenerateRequest(seed_smiles=["CCO"]))
    assert mol_exc.value.planned_stage == "Stage 4"


def test_colab_remote_bearer_header_zero_pii_and_retry() -> None:
    captured_headers: list[dict[str, str]] = []
    captured_bodies: list[dict[str, Any]] = []
    retro_attempts = 0
    local_cpu = LocalCPUBackend()

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal retro_attempts
        captured_headers.append(dict(request.headers))
        if request.url.path == "/health":
            payload = WorkerHealthResponse(
                status="ok",
                backend=ComputeBackendType.COLAB_REMOTE,
                device="cuda",
                gpu_name="Tesla T4",
                vram_gb=15.0,
            ).model_dump(mode="json")
            return httpx.Response(200, json=payload)

        if request.url.path == "/v1/formulation/retrotest":
            retro_attempts += 1
            body = json.loads(request.content.decode("utf-8"))
            captured_bodies.append(body)
            if retro_attempts == 1:
                return httpx.Response(503, text="Temporary tunnel hiccup")
            parsed_req = RetrotestRequest.model_validate(body)
            resp = local_cpu.run_retrotest(parsed_req)
            return httpx.Response(200, json=resp.model_dump(mode="json"))

        return httpx.Response(404, text="Not found")

    transport = httpx.MockTransport(_mock_handler)
    client = httpx.Client(transport=transport)
    remote = ColabRemoteBackend(
        base_url="https://mock-colab.trycloudflare.com",
        token="test-ephemeral-token",
        timeout_seconds=10.0,
        max_attempts=3,
        retry_wait_seconds=0.01,
        client=client,
    )

    health = remote.health()
    assert health.device == "cuda"
    assert health.gpu_name == "Tesla T4"
    assert captured_headers[0]["authorization"] == "Bearer test-ephemeral-token"

    retro_req = _make_synthetic_compound_request(n_rows=20, mode=SplitMode.KFOLD)
    retro_resp = remote.run_retrotest(retro_req)
    assert retro_attempts == 2
    assert len(retro_resp.metrics) == 2

    # Verify zero PII keys exist anywhere in serialized outbound payload
    def _collect_keys(obj: Any) -> set[str]:
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k).lower())
                keys.update(_collect_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                keys.update(_collect_keys(item))
        return keys

    outbound_keys = _collect_keys(captured_bodies[-1])
    assert outbound_keys.isdisjoint(FORBIDDEN_PII_KEYS)

    # Verify PII guard blocks any forbidden key
    with pytest.raises(ColabWorkerError):
        assert_payload_has_no_pii({"nested": {"tenant_name": "Acme Chem"}})

    # Verify strict schema forbids raw PII fields at construction time
    with pytest.raises(ValidationError):
        FormulationSampleSchema.model_validate(
            {
                "sample_index": 0,
                "ingredient_shares": {"PP_01030": 100.0},
                "mass_sum_pct": 100.0,
                "tenant_name": "Forbidden Raw Tenant",
            }
        )

    # Verify 401 is not retried and raises ColabWorkerError with status_code
    unauth_client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(401, text="Unauthorized"))
    )
    unauth_remote = ColabRemoteBackend(
        base_url="https://mock-colab.trycloudflare.com",
        token="wrong-token",
        max_attempts=3,
        retry_wait_seconds=0.01,
        client=unauth_client,
    )
    with pytest.raises(ColabWorkerError) as exc_info:
        unauth_remote.health()
    assert exc_info.value.status_code == 401


def test_colab_fastapi_worker_endpoints_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(colab_worker_app)

    # Unconfigured token -> 503
    monkeypatch.delenv("COLAB_WORKER_TOKEN", raising=False)
    res_unconfigured = client.get("/health")
    assert res_unconfigured.status_code == 503

    # Configured token -> reject missing / bad Bearer
    monkeypatch.setenv("COLAB_WORKER_TOKEN", "unit-test-secret-token")
    assert client.get("/health").status_code == 401
    assert (
        client.get("/health", headers={"Authorization": "Bearer bad-token"}).status_code == 401
    )

    auth_headers = {"Authorization": "Bearer unit-test-secret-token"}
    res_health = client.get("/health", headers=auth_headers)
    assert res_health.status_code == 200
    parsed_health = WorkerHealthResponse.model_validate(res_health.json())
    assert parsed_health.status == "ok"
    assert parsed_health.backend == ComputeBackendType.COLAB_REMOTE

    retro_req = _make_synthetic_compound_request(n_rows=20, mode=SplitMode.KFOLD)
    res_retro = client.post(
        "/v1/formulation/retrotest",
        headers=auth_headers,
        json=retro_req.model_dump(mode="json"),
    )
    assert res_retro.status_code == 200
    parsed_retro = RetrotestResponse.model_validate(res_retro.json())
    assert len(parsed_retro.metrics) == 2

    res_opt = client.post(
        "/v1/formulation/optimize",
        headers=auth_headers,
        json=_make_sample_optimize_request().model_dump(mode="json"),
    )
    assert res_opt.status_code == 200
    parsed_opt = OptimizeResponse.model_validate(res_opt.json())
    assert len(parsed_opt.candidates) == 8

    res_mol = client.post(
        "/v1/molecules/generate",
        headers=auth_headers,
        json=MoleculeGenerateRequest(seed_smiles=["CCO"]).model_dump(mode="json"),
    )
    assert res_mol.status_code == 501


def test_compute_backend_factory_and_gpu_worker_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COMPUTE_BACKEND", raising=False)
    default_backend = get_compute_backend()
    assert isinstance(default_backend, LocalCPUBackend)

    monkeypatch.setenv("COMPUTE_BACKEND", "colab_remote")
    monkeypatch.setenv("COLAB_WORKER_URL", "https://example.trycloudflare.com")
    monkeypatch.setenv("COLAB_WORKER_TOKEN", "factory-test-token")
    monkeypatch.setenv("COLAB_TIMEOUT_SECONDS", "45")
    colab_backend = get_compute_backend()
    assert isinstance(colab_backend, ColabRemoteBackend)
    colab_backend.close()

    gpu_backend = get_compute_backend("gpu_worker")
    assert isinstance(gpu_backend, GPUWorkerBackend)
    with pytest.raises(ComputeBackendUnavailableError):
        gpu_backend.health()

    with pytest.raises(ComputeBackendError):
        get_compute_backend("invalid_backend_name")
