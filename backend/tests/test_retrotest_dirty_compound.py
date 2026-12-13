"""Stage 2 E2E blind retrotest integration suite on dirty_compound_log.xlsx."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pytest
from alembic.config import Config
from httpx import AsyncClient
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.schemas.common import OODStatus, SplitMode
from ml_core.schemas.formulation import RetrotestRequest

from alembic import command
from tests.conftest import SeededTestEnv, login_headers, temporary_env

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_PRICES_CSV = REPO_ROOT / "data" / "samples" / "raw_prices_limits.csv"
DIRTY_COMPOUND_XLSX = REPO_ROOT / "data" / "samples" / "dirty_compound_log.xlsx"


async def _ingest_dirty_compound_project(
    client: AsyncClient,
    headers: dict[str, str],
) -> tuple[str, list[dict[str, Any]]]:
    """Run full Stage 1 flow (project -> CSV catalog -> Excel preview/commit) and return batches."""
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Компаунды ПП-Т Ретро-тест",
            "vertical": "petrochem_specialties",
            "description": "Слепой ретро-тест импортозамещения POE-8150",
            "mass_balance_epsilon": 0.5,
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id: str = proj_resp.json()["id"]

    csv_resp = await client.post(
        f"/api/v1/projects/{project_id}/ingredients/import-csv",
        headers=headers,
        files={"file": ("raw_prices_limits.csv", RAW_PRICES_CSV.read_bytes(), "text/csv")},
    )
    assert csv_resp.status_code == 200, csv_resp.text

    preview_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads",
        headers=headers,
        files={
            "file": (
                "dirty_compound_log.xlsx",
                DIRTY_COMPOUND_XLSX.read_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert preview_resp.status_code == 201, preview_resp.text
    preview = preview_resp.json()

    commit_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads/{preview['upload_id']}/commit",
        headers=headers,
        json={
            "sheet_name": preview["selected_sheet"],
            "header_row_index": preview["detected_header_row"],
            "column_mapping": preview["suggested_mapping"],
            "import_detected_targets": True,
            "mass_balance_epsilon": 0.5,
            "gt_multiplier": 1.0,
        },
    )
    assert commit_resp.status_code == 202, commit_resp.text

    batches_resp = await client.get(f"/api/v1/projects/{project_id}/batches", headers=headers)
    assert batches_resp.status_code == 200, batches_resp.text
    batches: list[dict[str, Any]] = batches_resp.json()["items"]
    assert len(batches) == 45
    return project_id, batches


@pytest.mark.asyncio
async def test_e2e_retrotest_dirty_compound_kfold_timesplit_and_exports(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Stage 1 + 2 pipeline: ETL -> exclude 2 outliers -> K-Fold & Time-Split -> Export."""
    client, env = test_env
    headers_tech = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    headers_viewer = await login_headers(
        client,
        email=env.viewer_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    headers_tenant_b = await login_headers(
        client,
        email=env.tech_b_email,
        password=env.password,
        tenant_slug=env.tenant_b_slug,
    )

    project_id, batches = await _ingest_dirty_compound_project(client, headers_tech)
    by_code = {b["batch_code"]: b for b in batches}

    # Exclude exact 2 ETL-flagged outliers (PP-T-031 and PP-T-040); keep all 43 others!
    for code in ("PP-T-031", "PP-T-040"):
        patch_resp = await client.patch(
            f"/api/v1/projects/{project_id}/batches/{by_code[code]['id']}",
            headers=headers_tech,
            json={"excluded_from_training": True},
        )
        assert patch_resp.status_code == 200, patch_resp.text
        assert patch_resp.json()["excluded_from_training"] is True

    # Viewer role must be forbidden from launching retrotest (WriteUserDep)
    viewer_resp = await client.post(
        f"/api/v1/projects/{project_id}/retrotest",
        headers=headers_viewer,
        json={"mode": "kfold", "alpha": 0.10, "n_splits": 5},
    )
    assert viewer_resp.status_code == 403

    # Run BOTH kfold and time_split via Celery eager mode on gpu_compute (COMPUTE_BACKEND=local_cpu)
    run_details: dict[str, dict[str, Any]] = {}
    for mode in ("kfold", "time_split"):
        launch_resp = await client.post(
            f"/api/v1/projects/{project_id}/retrotest",
            headers=headers_tech,
            json={
                "mode": mode,
                "alpha": 0.10,
                "n_splits": 5,
                "exclude_mass_balance_errors": False,
            },
        )
        assert launch_resp.status_code == 202, launch_resp.text
        accepted = launch_resp.json()
        assert accepted["queue"] == "gpu_compute"
        assert accepted["status"] == "SUCCEEDED"

        job_resp = await client.get(f"/api/v1/jobs/{accepted['job_id']}", headers=headers_tech)
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["status"] == "SUCCEEDED"
        assert job_data["queue_name"] == "gpu_compute"
        assert job_data["progress_pct"] == 100

        detail_resp = await client.get(
            f"/api/v1/projects/{project_id}/retrotest/{accepted['run_id']}",
            headers=headers_tech,
        )
        assert detail_resp.status_code == 200, detail_resp.text
        detail = detail_resp.json()
        run_details[mode] = detail

        assert detail["status"] == "SUCCEEDED"
        assert detail["mode"] == mode
        assert detail["compute_backend"] == "local_cpu"
        assert detail["model_version"]
        assert detail["n_batches_used"] == 43
        assert detail["n_excluded_batches"] == 2
        assert len(detail["target_names"]) == 3
        assert len(detail["metrics"]) == 3
        assert detail["ood_summary"] is not None

        # Verify R2 > 0.70 on at least 2 of 3 targets and valid PICP
        high_r2_targets = [m["property_name"] for m in detail["metrics"] if m["r2"] > 0.70]
        assert len(high_r2_targets) >= 2, (
            f"Expected R2 > 0.70 on >= 2 targets in {mode}, got: {detail['metrics']}"
        )
        for m in detail["metrics"]:
            assert 0.0 <= m["picp"] <= 1.0
            assert m["picp"] >= 0.50, f"PICP unexpectedly low for {mode}/{m['property_name']}: {m}"
            assert m["mae"] >= 0.0
            assert m["rmse"] >= m["mae"] - 1e-9

        # Verify non-degenerate MAPIE conformal intervals y_low < y_hat < y_high
        for prop_name, points in detail["predictions"].items():
            assert len(points) >= 5
            non_degenerate = [
                pt for pt in points if pt["y_low"] < pt["y_hat"] < pt["y_high"]
            ]
            assert len(non_degenerate) >= int(0.8 * len(points)), (
                f"Degenerate intervals in {mode}/{prop_name}: {points[:3]}"
            )
            for pt in points:
                assert pt["y_low"] <= pt["y_hat"] <= pt["y_high"]
                assert pt["batch_id"] is not None
                assert pt["batch_code"].startswith("PP-T-")
                assert pt["abs_error"] == pytest.approx(abs(pt["y_true"] - pt["y_hat"]), abs=1e-9)
                assert pt["inside_interval"] is (pt["y_low"] <= pt["y_true"] <= pt["y_high"])
                assert pt["ood_status"] in {"IN_DOMAIN", "BORDERLINE", "OOD_HIGH_RISK"}
                assert pt["ood_distance"] is not None and pt["ood_distance"] >= 0.0

            # Top errors must be sorted descending by abs_error and capped at 15
            top_errs = detail["top_errors"][prop_name]
            assert 1 <= len(top_errs) <= 15
            abs_errs = [pt["abs_error"] for pt in top_errs]
            assert abs_errs == sorted(abs_errs, reverse=True)

    # Censored batch PP-T-027 (<4.0) MUST be preserved with is_censored == True in Charpy kfold
    charpy_points = run_details["kfold"]["predictions"]["Удар Шарпи, кДж/м2"]
    pt_027_list = [pt for pt in charpy_points if pt["batch_code"] == "PP-T-027"]
    assert len(pt_027_list) == 1
    assert pt_027_list[0]["is_censored"] is True
    assert pt_027_list[0]["y_true"] == pytest.approx(2.0)

    # GET /retrotest returns both runs ordered newest-first
    list_resp = await client.get(f"/api/v1/projects/{project_id}/retrotest", headers=headers_tech)
    assert list_resp.status_code == 200
    runs_list = list_resp.json()
    assert len(runs_list) == 2
    assert {r["mode"] for r in runs_list} == {"kfold", "time_split"}

    # Tenant B cannot access Tenant A's retrotest runs
    cross_resp = await client.get(
        f"/api/v1/projects/{project_id}/retrotest/{run_details['kfold']['id']}",
        headers=headers_tenant_b,
    )
    assert cross_resp.status_code == 404

    # Export XLSX & PDF on completed kfold run (100% air-gapped!)
    kfold_run_id = run_details["kfold"]["id"]

    xlsx_resp = await client.get(
        f"/api/v1/projects/{project_id}/retrotest/{kfold_run_id}/export?format=xlsx",
        headers=headers_viewer,
    )
    assert xlsx_resp.status_code == 200, xlsx_resp.text
    assert (
        xlsx_resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    wb = openpyxl.load_workbook(BytesIO(xlsx_resp.content))
    assert wb.sheetnames == [
        "Метрики_ретротеста",
        "Факт_против_Прогноза",
        "Топ_ошибок_и_OOD",
    ]
    assert wb["Факт_против_Прогноза"].max_row > 100
    assert wb["Топ_ошибок_и_OOD"].max_row > 10

    pdf_resp = await client.get(
        f"/api/v1/projects/{project_id}/retrotest/{kfold_run_id}/export?format=pdf",
        headers=headers_viewer,
    )
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
    assert len(pdf_resp.content) > 1000

    # --- Zero Data Leakage & Ledoit-Wolf + kNN OOD Extreme Formulation Check ---
    usable_batches = [b for b in batches if b["batch_code"] not in {"PP-T-031", "PP-T-040"}]
    assert len(usable_batches) == 43

    ing_codes = sorted({i["canonical_code"] for b in usable_batches for i in b["ingredients"]})
    proc_names = sorted({p["name"] for b in usable_batches for p in b["process_params"]})
    feature_names = [f"ing:{c}" for c in ing_codes] + [f"proc:{p}" for p in proc_names]
    target_name = "Модуль изгиба, МПа"

    x_rows: list[list[float | None]] = []
    y_vals: list[float | None] = []
    dates_list: list[date | None] = []
    for b in usable_batches:
        imap = {i["canonical_code"]: float(i["effective_share_pct"]) for i in b["ingredients"]}
        pmap = {p["name"]: p["value"] for p in b["process_params"]}
        x_rows.append(
            [imap.get(c, 0.0) for c in ing_codes] + [pmap.get(p) for p in proc_names]
        )
        prop_map = {pr["property_name"]: pr["value"] for pr in b["properties"]}
        y_vals.append(prop_map.get(target_name))
        dates_list.append(
            date.fromisoformat(b["experiment_date"]) if b["experiment_date"] else None
        )

    # Zero leakage: mutating the last (future test) row's target MUST NOT change test predictions!
    req_orig = RetrotestRequest(
        feature_names=feature_names,
        target_names=[target_name],
        X=x_rows,
        y={target_name: list(y_vals)},
        dates=dates_list,
        mode=SplitMode.TIME_SPLIT,
        alpha=0.10,
        n_splits=5,
    )
    resp_orig = run_blind_retrotest(req_orig, use_tabpfn=False, device="cpu")
    future_row_idx = resp_orig.predictions[target_name][-1].row_index

    y_perturbed = list(y_vals)
    assert y_perturbed[future_row_idx] is not None
    y_perturbed[future_row_idx] = float(y_perturbed[future_row_idx]) + 99999.0

    req_perturbed = RetrotestRequest(
        feature_names=feature_names,
        target_names=[target_name],
        X=x_rows,
        y={target_name: y_perturbed},
        dates=dates_list,
        mode=SplitMode.TIME_SPLIT,
        alpha=0.10,
        n_splits=5,
    )
    resp_perturbed = run_blind_retrotest(req_perturbed, use_tabpfn=False, device="cpu")

    orig_preds = resp_orig.predictions[target_name]
    pert_preds = resp_perturbed.predictions[target_name]
    assert len(orig_preds) == len(pert_preds)
    for p1, p2 in zip(orig_preds, pert_preds, strict=True):
        assert p1.row_index == p2.row_index
        assert p1.y_pred.y_hat == pytest.approx(p2.y_pred.y_hat, abs=1e-12)
        assert p1.y_pred.y_low == pytest.approx(p2.y_pred.y_low, abs=1e-12)
        assert p1.y_pred.y_high == pytest.approx(p2.y_pred.y_high, abs=1e-12)

    # OOD detector fitted on the 43 real batches flags an extreme synthetic formulation
    x_np = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in x_rows],
        dtype=np.float64,
    )
    detector = LedoitWolfKnnOODDetector().fit(x_np)
    extreme_ing = {
        "PP_01030": 10.0,
        "TALC_MT": 85.0,
        "POE_8150": 4.0,
        "POE_CN_815": 0.0,
        "AO_1010": 0.5,
        "CA_ST": 0.5,
    }
    extreme_row = [extreme_ing.get(c, 0.0) for c in ing_codes] + [
        350.0 if "экструз" in p.lower() or "т " in p.lower() else 600.0 for p in proc_names
    ]
    ood_status, ood_dist = detector.score_points(np.array([extreme_row], dtype=np.float64))[0]
    assert ood_status == OODStatus.OOD_HIGH_RISK
    assert ood_dist > detector.p97_threshold


def test_alembic_0002_retrotest_runs_offline_rls_sql(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Alembic offline SQL for 0002_retrotest_runs enforces PG16 RLS & formsynth_app."""
    with temporary_env(
        {
            "MIGRATION_DATABASE_URL": (
                "postgresql+asyncpg://formsynth_migrator:pass@localhost:5432/formsynth"
            )
        }
    ):
        cfg = Config(str(BACKEND_DIR / "alembic.ini"))
        cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
        command.upgrade(cfg, "0001_initial_schema_and_rls:0002_retrotest_runs", sql=True)
    emitted_sql = capsys.readouterr().out

    assert "CREATE TABLE retrotest_runs" in emitted_sql
    assert "CONSTRAINT ck_retrotest_runs_mode_valid" in emitted_sql
    assert "ALTER TABLE retrotest_runs ENABLE ROW LEVEL SECURITY;" in emitted_sql
    assert "ALTER TABLE retrotest_runs FORCE ROW LEVEL SECURITY;" in emitted_sql
    assert "CREATE POLICY retrotest_runs_tenant_isolation ON retrotest_runs" in emitted_sql
    assert "formsynth_app" in emitted_sql
    assert "trg_retrotest_runs_set_updated_at" in emitted_sql
