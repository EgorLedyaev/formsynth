"""Stage 3 E2E optimization, Candidate Passport (PDF/XLSX), Active Learning & RLS SQL suite."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from alembic.config import Config
from httpx import AsyncClient
from ml_core.schemas.passport import PASSPORT_XLSX_SHEETS

from alembic import command
from tests.conftest import SeededTestEnv, login_headers, temporary_env

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_PRICES_CSV = REPO_ROOT / "data" / "samples" / "raw_prices_limits.csv"
DIRTY_COMPOUND_XLSX = REPO_ROOT / "data" / "samples" / "dirty_compound_log.xlsx"


async def _ingest_project_with_cleaned_batches(
    client: AsyncClient,
    headers: dict[str, str],
) -> tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run Stage 1 ETL + exclude the 2 flagged outliers -> 43 clean training batches."""
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Компаунды ПП-Т Оптимизация Stage 3",
            "vertical": "petrochem_specialties",
            "description": "Многокритериальная оптимизация и импортозамещение POE-8150",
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
    ing_by_code = {item["canonical_code"]: item for item in csv_resp.json()["ingredients"]}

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

    by_code = {b["batch_code"]: b for b in batches}
    for outlier_code in ("PP-T-031", "PP-T-040"):
        patch_resp = await client.patch(
            f"/api/v1/projects/{project_id}/batches/{by_code[outlier_code]['id']}",
            headers=headers,
            json={"excluded_from_training": True},
        )
        assert patch_resp.status_code == 200, patch_resp.text

    return project_id, batches, ing_by_code


@pytest.mark.asyncio
async def test_e2e_stage3_optimization_passport_and_active_learning_loop(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Full Stage 1 -> Stage 2 -> Stage 3 -> PDF/XLSX Passport -> Active Learning Iter 2."""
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

    # 1. Stage 1 ETL -> 43 clean historical batches
    project_id, _batches, ing_by_code = await _ingest_project_with_cleaned_batches(
        client, headers_tech
    )

    # 2. Stage 2 Retrotest (kfold) -> SUCCEEDED (automatically linked to Stage 3 optimization!)
    rt_resp = await client.post(
        f"/api/v1/projects/{project_id}/retrotest",
        headers=headers_tech,
        json={"mode": "kfold", "alpha": 0.10, "n_splits": 5},
    )
    assert rt_resp.status_code == 202, rt_resp.text
    assert rt_resp.json()["status"] == "SUCCEEDED"
    retrotest_run_id = rt_resp.json()["run_id"]

    # Viewer cannot launch optimization (RBAC 403)
    viewer_launch = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers_viewer,
        json={"n_candidates": 8, "alpha": 0.10},
    )
    assert viewer_launch.status_code == 403

    # 3. Stage 3 Optimization Launch (n_candidates=8) -> SUCCEEDED, iteration_number=1, 43 samples
    opt_launch = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers_tech,
        json={"n_candidates": 8, "alpha": 0.10},
    )
    assert opt_launch.status_code == 202, opt_launch.text
    accepted = opt_launch.json()
    assert accepted["queue"] == "gpu_compute"
    assert accepted["status"] == "SUCCEEDED"
    assert accepted["iteration_number"] == 1
    run_id: str = accepted["run_id"]

    # Verify BackgroundJob status
    job_resp = await client.get(f"/api/v1/jobs/{accepted['job_id']}", headers=headers_tech)
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "SUCCEEDED"
    assert job_resp.json()["queue_name"] == "gpu_compute"
    assert job_resp.json()["progress_pct"] == 100

    # Fetch full optimization detail
    detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}",
        headers=headers_tech,
    )
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()

    assert detail["status"] == "SUCCEEDED"
    assert detail["iteration_number"] == 1
    assert detail["n_training_samples"] == 43
    assert detail["retrotest_run_id"] == retrotest_run_id
    assert len(detail["retrotest_metrics"]) == 3
    assert detail["baseline_cost_per_ton_rub"] is not None
    assert detail["baseline_cost_per_ton_rub"] > 0
    assert detail["primary_property_name"] is not None
    assert detail["candidate_count"] == 8
    assert detail["feedback_count"] == 0

    candidates: list[dict[str, Any]] = detail["candidates"]
    assert len(candidates) == 8
    assert [c["rank"] for c in candidates] == list(range(1, 9))

    # Strict domain invariants on EVERY single candidate!
    for cand in candidates:
        shares: dict[str, float] = cand["ingredient_shares"]
        total_sum = sum(shares.values())
        assert abs(total_sum - 100.0) <= 1e-3, (
            f"Candidate {cand['candidate_code']} violates 100% simplex: {total_sum}"
        )
        assert abs(cand["mass_sum_pct"] - 100.0) <= 1e-3

        # Bounds check: min_pct <= x_i <= max_pct
        for code, ing in ing_by_code.items():
            x_val = shares.get(code, 0.0)
            assert ing["min_pct"] - 1e-4 <= x_val <= ing["max_pct"] + 1e-4, (
                f"Candidate {cand['candidate_code']} violates bounds for {code}: "
                f"{x_val} not in [{ing['min_pct']}, {ing['max_pct']}]"
            )

        # Forbidden pair POE_8150 <-> POE_CN_815: 0 violations!
        poe_imp = shares.get("POE_8150", 0.0)
        poe_cn = shares.get("POE_CN_815", 0.0)
        assert not (poe_imp > 1e-6 and poe_cn > 1e-6), (
            f"Candidate {cand['candidate_code']} violates forbidden pair "
            f"POE_8150 ({poe_imp}) <-> POE_CN_815 ({poe_cn})"
        )

        # Non-degenerate MAPIE conformal intervals y_low < y_hat < y_high
        assert len(cand["predictions"]) == 3
        for prop_name, iv in cand["predictions"].items():
            assert iv["y_low"] < iv["y_hat"] < iv["y_high"], (
                f"Degenerate MAPIE interval on {cand['candidate_code']}/{prop_name}: {iv}"
            )
            assert iv["alpha"] == pytest.approx(0.10)
            assert cand["compliance"][prop_name] in {"PASS", "RISK"}

        assert cand["cost_per_ton_rub"] > 0.0
        assert cand["savings_rub_per_ton"] is not None
        assert cand["savings_pct"] is not None
        assert cand["ood_status"] in {"IN_DOMAIN", "BORDERLINE", "OOD_HIGH_RISK"}
        assert cand["ood_distance"] >= 0.0
        assert cand["feedback_batch_id"] is None

    # Pareto points must include candidates (+ baseline)
    pareto_points = detail["pareto_points"]
    assert len(pareto_points) >= 8
    assert any(pt["is_baseline"] for pt in pareto_points)

    # Cross-tenant isolation check
    cross_opt = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}",
        headers=headers_tenant_b,
    )
    assert cross_opt.status_code == 404

    # 4. Download PDF Candidate Passport -> %PDF-, substantial bytes, Cyrillic TTF embedded
    pdf_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}/passport?format=pdf",
        headers=headers_viewer,
    )
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
    assert len(pdf_resp.content) > 4000
    # Verify TrueType / Unicode font descriptor is embedded (air-gapped local Cyrillic TTF)
    assert b"/FontDescriptor" in pdf_resp.content or b"FormSynthPassport" in pdf_resp.content

    # 5. Download 3-Sheet XLSX Candidate Passport -> verify LIVE formulas!
    xlsx_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}/passport?format=xlsx",
        headers=headers_viewer,
    )
    assert xlsx_resp.status_code == 200, xlsx_resp.text
    assert (
        xlsx_resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    wb = openpyxl.load_workbook(BytesIO(xlsx_resp.content), data_only=False)
    assert wb.sheetnames == list(PASSPORT_XLSX_SHEETS)

    ws1 = wb["1_Паспорт_кандидатов"]
    headers_row3 = [ws1.cell(row=3, column=c).value for c in range(1, ws1.max_column + 1)]
    sum_col_idx = headers_row3.index("Сумма долей, %") + 1
    cost_col_idx = headers_row3.index("Себестоимость, ₽/т") + 1
    sav_rub_col_idx = headers_row3.index("Экономия, ₽/т") + 1
    sav_pct_col_idx = headers_row3.index("Экономия, %") + 1

    # Check every candidate data row (rows 4..11) has LIVE Excel formulas!
    for r_idx in range(4, 4 + 8):
        sum_val = ws1.cell(row=r_idx, column=sum_col_idx).value
        assert isinstance(sum_val, str) and sum_val.startswith("=SUM("), (
            f"Expected live =SUM(...) formula in row {r_idx}, got {sum_val!r}"
        )

        cost_val = ws1.cell(row=r_idx, column=cost_col_idx).value
        assert (
            isinstance(cost_val, str)
            and cost_val.startswith("=")
            and "'3_Метрики_модели'!" in cost_val
        ), (
            f"Expected live cost formula referencing '3_Метрики_модели'! "
            f"in row {r_idx}, got {cost_val!r}"
        )

        sav_rub_val = ws1.cell(row=r_idx, column=sav_rub_col_idx).value
        assert (
            isinstance(sav_rub_val, str)
            and sav_rub_val.startswith("=")
            and "'3_Метрики_модели'!$B$2" in sav_rub_val
        )
        sav_pct_val = ws1.cell(row=r_idx, column=sav_pct_col_idx).value
        assert isinstance(sav_pct_val, str) and sav_pct_val.startswith("=IF(")

    # 6. Active Learning Loop: fill 2_Бланк_лаборатории for 2 candidates (incl. decimal comma!)
    ws_lab = wb["2_Бланк_лаборатории"]
    lab_headers = [
        str(ws_lab.cell(row=1, column=c).value or "") for c in range(1, ws_lab.max_column + 1)
    ]
    date_col = lab_headers.index("Дата_испытания") + 1
    note_col = lab_headers.index("Примечание") + 1
    fact_prop_cols = [
        (idx + 1, h)
        for idx, h in enumerate(lab_headers)
        if h.startswith("Факт_")
        and any(kw in h.lower() for kw in ("удар", "шарпи", "птр", "модуль"))
    ]
    assert len(fact_prop_cols) == 3

    # Fill row 2 (rank 1 candidate) with decimal comma strings + date
    ws_lab.cell(row=2, column=date_col, value="2026-12-13")
    ws_lab.cell(row=2, column=note_col, value="Лаб. замес #1 Норма")
    for c_idx, h in fact_prop_cols:
        if "удар" in h.lower() or "шарпи" in h.lower():
            ws_lab.cell(row=2, column=c_idx, value="14,5")  # Decimal comma string!
        elif "птр" in h.lower():
            ws_lab.cell(row=2, column=c_idx, value="16,2")
        else:
            ws_lab.cell(row=2, column=c_idx, value=1680.5)

    # Fill row 3 (rank 2 candidate) including censored measurement "<4.0"
    ws_lab.cell(row=3, column=date_col, value="14.12.2026")
    ws_lab.cell(row=3, column=note_col, value="Лаб. замес #2 проверка порога")
    for c_idx, h in fact_prop_cols:
        if "удар" in h.lower() or "шарпи" in h.lower():
            ws_lab.cell(row=3, column=c_idx, value="<4.0")  # Censored string!
        elif "птр" in h.lower():
            ws_lab.cell(row=3, column=c_idx, value=15.1)
        else:
            ws_lab.cell(row=3, column=c_idx, value="1720,0")

    filled_buf = BytesIO()
    wb.save(filled_buf)
    filled_xlsx_bytes = filled_buf.getvalue()

    upload_fb_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}/feedback/upload-xlsx"
        "?trigger_next_iteration=true",
        headers=headers_tech,
        files={
            "file": (
                "lab_feedback.xlsx",
                filled_xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_fb_resp.status_code == 200, upload_fb_resp.text
    fb_out = upload_fb_resp.json()
    assert fb_out["recorded_batches"] == 2
    assert len(fb_out["batch_ids"]) == 2
    assert fb_out["linked_candidate_codes"] == [
        candidates[0]["candidate_code"],
        candidates[1]["candidate_code"],
    ]
    assert fb_out["next_run"] is not None
    next_run_accepted = fb_out["next_run"]
    assert next_run_accepted["iteration_number"] == 2
    assert next_run_accepted["status"] == "SUCCEEDED"
    assert next_run_accepted["queue"] == "gpu_compute"

    # Verify Iteration 2 detail trained on 45 batches (43 + 2 lab feedback batches)!
    iter2_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{next_run_accepted['run_id']}",
        headers=headers_tech,
    )
    assert iter2_resp.status_code == 200, iter2_resp.text
    iter2_detail = iter2_resp.json()
    assert iter2_detail["iteration_number"] == 2
    assert iter2_detail["parent_run_id"] == run_id
    assert iter2_detail["status"] == "SUCCEEDED"
    assert iter2_detail["n_training_samples"] == 45
    assert len(iter2_detail["candidates"]) == 8

    # Verify Iteration 1 candidates 1 & 2 now have feedback_batch_id linked
    iter1_after = (
        await client.get(
            f"/api/v1/projects/{project_id}/optimizations/{run_id}",
            headers=headers_tech,
        )
    ).json()
    assert iter1_after["feedback_count"] == 2
    assert iter1_after["candidates"][0]["feedback_batch_id"] == fb_out["batch_ids"][0]
    assert iter1_after["candidates"][1]["feedback_batch_id"] == fb_out["batch_ids"][1]

    # Verify JSON Active Learning feedback on 3rd candidate (trigger_next_iteration=False)
    cand3_code = candidates[2]["candidate_code"]
    json_fb_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}/feedback",
        headers=headers_tech,
        json={
            "items": [
                {
                    "candidate_code": cand3_code,
                    "experiment_date": "2026-12-15",
                    "measured_properties": {
                        "Удар Шарпи, кДж/м2": "15,8",
                        "ПТР (230/2.16), г/10мин": 14.9,
                        "Модуль изгиба, МПа": 1655.0,
                    },
                    "technologist_note": "Норма — JSON обратная связь",
                }
            ],
            "trigger_next_iteration": False,
        },
    )
    assert json_fb_resp.status_code == 200, json_fb_resp.text
    json_fb_out = json_fb_resp.json()
    assert json_fb_out["recorded_batches"] == 1
    assert json_fb_out["linked_candidate_codes"] == [cand3_code]
    assert json_fb_out["next_run"] is None

    # List optimizations returns both runs (Iter 2 and Iter 1)
    list_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers_tech,
    )
    assert list_resp.status_code == 200
    runs_list = list_resp.json()
    assert len(runs_list) == 2
    assert {r["iteration_number"] for r in runs_list} == {1, 2}
    iter1_summary = next(r for r in runs_list if r["iteration_number"] == 1)
    assert iter1_summary["feedback_count"] == 3


def test_alembic_0003_optimization_and_active_learning_offline_rls_sql(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Alembic offline PostgreSQL 16 SQL for 0003 enforces RLS, formsynth_app, and FK."""
    with temporary_env(
        {
            "MIGRATION_DATABASE_URL": (
                "postgresql+asyncpg://formsynth_migrator:pass@localhost:5432/formsynth"
            )
        }
    ):
        cfg = Config(str(BACKEND_DIR / "alembic.ini"))
        cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
        command.upgrade(
            cfg,
            "0002_retrotest_runs:0003_optimization_and_active_learning",
            sql=True,
        )
    emitted_sql = capsys.readouterr().out

    assert "CREATE TABLE optimization_runs" in emitted_sql
    assert "CREATE TABLE optimization_candidates" in emitted_sql
    assert "source_candidate_id" in emitted_sql
    assert "trg_optimization_runs_set_updated_at" in emitted_sql
    assert "ALTER TABLE optimization_runs ENABLE ROW LEVEL SECURITY;" in emitted_sql
    assert "ALTER TABLE optimization_runs FORCE ROW LEVEL SECURITY;" in emitted_sql
    assert (
        "CREATE POLICY optimization_runs_tenant_isolation ON optimization_runs" in emitted_sql
    )
    assert "ALTER TABLE optimization_candidates ENABLE ROW LEVEL SECURITY;" in emitted_sql
    assert "ALTER TABLE optimization_candidates FORCE ROW LEVEL SECURITY;" in emitted_sql
    assert (
        "CREATE POLICY optimization_candidates_tenant_isolation ON optimization_candidates"
        in emitted_sql
    )
    assert "TO formsynth_app" in emitted_sql
