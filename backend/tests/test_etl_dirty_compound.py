"""End-to-end ETL integration test on raw_prices_limits.csv and dirty_compound_log.xlsx."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PRICES_CSV = REPO_ROOT / "data" / "samples" / "raw_prices_limits.csv"
DIRTY_COMPOUND_XLSX = REPO_ROOT / "data" / "samples" / "dirty_compound_log.xlsx"


@pytest.mark.asyncio
async def test_e2e_etl_dirty_compound_log(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Full pipeline: CSV catalog import -> Excel preview -> Celery cpu_etl commit -> invariants."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    # 1. Create project
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Компаунды ПП-Т Цех №3",
            "vertical": "petrochem_specialties",
            "description": "Импортозамещение эластомера POE-8150",
            "mass_balance_epsilon": 0.5,
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id: str = proj_resp.json()["id"]

    # 2. Import raw_prices_limits.csv
    csv_bytes = RAW_PRICES_CSV.read_bytes()
    csv_resp = await client.post(
        f"/api/v1/projects/{project_id}/ingredients/import-csv",
        headers=headers,
        files={"file": ("raw_prices_limits.csv", csv_bytes, "text/csv")},
    )
    assert csv_resp.status_code == 200, csv_resp.text
    csv_data = csv_resp.json()

    assert csv_data["imported_ingredients"] == 6
    assert csv_data["imported_forbidden_pairs"] == 1
    codes = {ing["canonical_code"] for ing in csv_data["ingredients"]}
    assert codes == {"PP_01030", "TALC_MT", "POE_8150", "POE_CN_815", "AO_1010", "CA_ST"}

    pairs_resp = await client.get(
        f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
        headers=headers,
    )
    assert pairs_resp.status_code == 200
    pairs = pairs_resp.json()
    assert len(pairs) == 1
    assert {pairs[0]["ingredient_a_code"], pairs[0]["ingredient_b_code"]} == {
        "POE_8150",
        "POE_CN_815",
    }

    # 3. Upload dirty_compound_log.xlsx for preview + auto-mapping + target detection
    xlsx_bytes = DIRTY_COMPOUND_XLSX.read_bytes()
    preview_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads",
        headers=headers,
        files={
            "file": (
                "dirty_compound_log.xlsx",
                xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert preview_resp.status_code == 201, preview_resp.text
    preview = preview_resp.json()

    assert preview["sheets"] == ["Журнал_2025_2026", "Цели_ГОСТ_и_синонимы"]
    assert preview["selected_sheet"] == "Журнал_2025_2026"
    assert preview["detected_header_row"] == 2
    assert len(preview["columns"]) == 14
    assert len(preview["detected_targets"]) == 4

    mapping_by_col = {item["column_name"]: item for item in preview["suggested_mapping"]}
    assert mapping_by_col["Код замеса"]["role"] == "batch_code"
    assert mapping_by_col["Дата"]["role"] == "experiment_date"
    assert mapping_by_col["ПП 01030"]["canonical_code"] == "PP_01030"
    assert mapping_by_col["Тальк микронизированный"]["canonical_code"] == "TALC_MT"
    assert mapping_by_col["Эластомер POE-8150"]["canonical_code"] == "POE_8150"
    assert mapping_by_col["Аналог POE (CN815)"]["canonical_code"] == "POE_CN_815"
    assert mapping_by_col["Аналог POE (CN815)"]["match_method"] == "token_fuzzy"
    assert mapping_by_col["Ирганокс 1010"]["canonical_code"] == "AO_1010"
    assert mapping_by_col["Стеарат кальция"]["canonical_code"] == "CA_ST"
    assert mapping_by_col["Т экструзии, °С"]["role"] == "process_param"
    assert mapping_by_col["Шнек, об/мин"]["role"] == "process_param"
    assert mapping_by_col["Удар Шарпи, кДж/м2"]["role"] == "target_property"
    assert mapping_by_col["ПТР, г/10мин"]["role"] == "target_property"
    assert mapping_by_col["Модуль изгиба, МПа"]["role"] == "target_property"
    assert mapping_by_col["Примечание технолога"]["role"] == "note"

    # 4. Commit upload via Celery cpu_etl (eager mode)
    upload_id = preview["upload_id"]
    commit_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads/{upload_id}/commit",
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
    commit_data = commit_resp.json()
    assert commit_data["queue"] == "cpu_etl"
    job_id = commit_data["job_id"]

    job_resp = await client.get(f"/api/v1/jobs/{job_id}", headers=headers)
    assert job_resp.status_code == 200
    job_data = job_resp.json()
    assert job_data["status"] == "SUCCEEDED"
    assert job_data["queue_name"] == "cpu_etl"
    assert job_data["progress_pct"] == 100

    # Verify 4 ГОСТ targets were imported
    targets_resp = await client.get(f"/api/v1/projects/{project_id}/targets", headers=headers)
    assert targets_resp.status_code == 200
    assert len(targets_resp.json()) == 4

    # 5. Fetch all persisted batches and verify every domain invariant
    batches_resp = await client.get(f"/api/v1/projects/{project_id}/batches", headers=headers)
    assert batches_resp.status_code == 200
    batches_payload = batches_resp.json()
    assert batches_payload["total"] == 45
    batches = batches_payload["items"]
    assert len(batches) == 45

    by_code = {b["batch_code"]: b for b in batches}

    # All 41 failed experiments preserved with passed_spec=False and excluded_from_training=False
    failed_batches = [b for b in batches if b["passed_spec"] is False]
    passed_batches = [b for b in batches if b["passed_spec"] is True]
    assert len(failed_batches) == 41
    assert len(passed_batches) == 4
    assert all(b["excluded_from_training"] is False for b in batches)

    # Exact 3 mass_balance_error batches
    mass_err_batches = {
        b["batch_code"]: round(b["mass_sum_pct"], 2)
        for b in batches
        if b["mass_balance_error"]
    }
    assert mass_err_batches == {
        "PP-T-007": 97.80,
        "PP-T-019": 102.50,
        "PP-T-033": 94.00,
    }

    # Decimal comma parsed: PP-T-012 Удар Шарпи == 12.2
    props_012 = {p["property_name"]: p for p in by_code["PP-T-012"]["properties"]}
    assert props_012["Удар Шарпи, кДж/м2"]["value"] == pytest.approx(12.2)
    assert props_012["Удар Шарпи, кДж/м2"]["is_missing"] is False

    # Missing values: PP-T-015 ПТР and PP-T-043 Модуль изгиба
    props_015 = {p["property_name"]: p for p in by_code["PP-T-015"]["properties"]}
    assert props_015["ПТР, г/10мин"]["is_missing"] is True
    assert props_015["ПТР, г/10мин"]["value"] is None

    props_043 = {p["property_name"]: p for p in by_code["PP-T-043"]["properties"]}
    assert props_043["Модуль изгиба, МПа"]["is_missing"] is True
    assert props_043["Модуль изгиба, МПа"]["value"] is None

    # Censored value: PP-T-027 Удар Шарпи <4.0 -> lt, limit=4.0, imputed=2.0
    props_027 = {p["property_name"]: p for p in by_code["PP-T-027"]["properties"]}
    charpy_027 = props_027["Удар Шарпи, кДж/м2"]
    assert charpy_027["censored_flag"] == "lt"
    assert charpy_027["censored_limit"] == pytest.approx(4.0)
    assert charpy_027["value"] == pytest.approx(2.0)
    assert charpy_027["raw_value"] == "<4.0"

    # Exact 2 outliers flagged: PP-T-031 (Charpy=72) and PP-T-040 (MFI=57)
    outlier_codes = {b["batch_code"] for b in batches if b["outlier_suspect"]}
    assert outlier_codes == {"PP-T-031", "PP-T-040"}

    # Verify ETL summary & SynonymAuditLog records all 6 raw column names
    summary_resp = await client.get(f"/api/v1/projects/{project_id}/etl-summary", headers=headers)
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_batches"] == 45
    assert summary["failed_spec_batches"] == 41
    assert summary["mass_balance_error_count"] == 3
    assert summary["outlier_suspect_count"] == 2
    assert summary["censored_value_count"] == 1
    assert summary["excluded_from_training_count"] == 0
    assert len(summary["synonym_audit"]) == 6
    audit_raw_names = {a["raw_name"] for a in summary["synonym_audit"]}
    assert "Аналог POE (CN815)" in audit_raw_names

    # 6. Opt-in mass balance normalization on PP-T-007 preserves raw_share_pct
    batch_007 = by_code["PP-T-007"]
    raw_before = {i["canonical_code"]: i["raw_share_pct"] for i in batch_007["ingredients"]}
    norm_resp = await client.patch(
        f"/api/v1/projects/{project_id}/batches/{batch_007['id']}",
        headers=headers,
        json={"normalize_mass_balance": True},
    )
    assert norm_resp.status_code == 200, norm_resp.text
    norm_batch = norm_resp.json()
    assert norm_batch["mass_normalized"] is True
    assert norm_batch["mass_balance_error"] is False
    assert norm_batch["mass_sum_pct"] == pytest.approx(100.0, abs=1e-4)
    eff_sum = sum(i["effective_share_pct"] for i in norm_batch["ingredients"])
    assert eff_sum == pytest.approx(100.0, abs=1e-4)
    raw_after = {i["canonical_code"]: i["raw_share_pct"] for i in norm_batch["ingredients"]}
    assert raw_after == raw_before

    # 7. Technologist checkbox excludes outlier PP-T-031 from training
    batch_031 = by_code["PP-T-031"]
    excl_resp = await client.patch(
        f"/api/v1/projects/{project_id}/batches/{batch_031['id']}",
        headers=headers,
        json={"excluded_from_training": True},
    )
    assert excl_resp.status_code == 200
    assert excl_resp.json()["excluded_from_training"] is True

    # Verify filter include_excluded=false hides PP-T-031
    filtered_resp = await client.get(
        f"/api/v1/projects/{project_id}/batches?include_excluded=false",
        headers=headers,
    )
    assert filtered_resp.status_code == 200
    assert filtered_resp.json()["total"] == 44
