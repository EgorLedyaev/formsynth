"""Comprehensive zero-mock E2E tests for Backend Package G deliverables.

Covers:
1. Cold-Start DoE JSON + XLSX Lab Logbook generation and reverse ETL upload/commit roundtrip.
2. Ingredient Passport Properties CRUD (`properties_json`) + offline Alembic 0006 SQL check.
3. Hardened ETL parsers on dirty CSV, multi-sheet XLSX, summary-header XLSX, and multi-page PDF.
4. Custom CSV QSAR training, listing, single-molecule validation with OOD, and Molecular Design E2E.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from alembic.config import Config
from httpx import AsyncClient

from alembic import command
from app.etl.cleaner import parse_numeric_value
from app.etl.parsers import parse_csv, parse_excel, parse_pdf
from tests.conftest import SeededTestEnv, login_headers

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_cold_start_doe_generate_xlsx_and_reverse_etl_import(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Generate Cold-Start DoE JSON & XLSX under constraints, fill lab data, import via ETL."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    # 1. Create a fresh empty project (no historical batches — true Cold-Start!)
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Cold-Start DoE Polymer Project",
            "vertical": "petrochem_specialties",
            "mass_balance_epsilon": 0.5,
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id: str = proj_resp.json()["id"]

    # 2. Configure 4 ingredients with dosage bounds and passport properties
    ingredients_spec = [
        {
            "canonical_code": "POLY_BASE",
            "canonical_name": "Полимерная основа",
            "category": "polymer",
            "price_rub_per_kg": 180.0,
            "min_pct": 45.0,
            "max_pct": 75.0,
            "properties": {"Плотность": 0.91},
        },
        {
            "canonical_code": "FILLER_TALC",
            "canonical_name": "Тальк микронизированный",
            "category": "filler",
            "price_rub_per_kg": 65.0,
            "min_pct": 10.0,
            "max_pct": 35.0,
            "properties": {"Плотность": 2.75},
        },
        {
            "canonical_code": "MOD_A",
            "canonical_name": "Модификатор A",
            "category": "modifier",
            "price_rub_per_kg": 420.0,
            "min_pct": 0.0,
            "max_pct": 20.0,
            "properties": {"Плотность": 0.87},
        },
        {
            "canonical_code": "MOD_B",
            "canonical_name": "Модификатор B (аналог)",
            "category": "modifier",
            "price_rub_per_kg": 310.0,
            "min_pct": 0.0,
            "max_pct": 20.0,
            "is_import_replaced": True,
            "properties": {"Плотность": 0.88},
        },
    ]
    ing_by_code: dict[str, dict[str, Any]] = {}
    for spec in ingredients_spec:
        r = await client.post(
            f"/api/v1/projects/{project_id}/ingredients",
            headers=headers,
            json=spec,
        )
        assert r.status_code == 201, r.text
        created = r.json()
        ing_by_code[created["canonical_code"]] = created

    # 3. Add a forbidden pair (MOD_A <-> MOD_B) and a ratio constraint (FILLER_TALC / POLY_BASE)
    pair_resp = await client.post(
        f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
        headers=headers,
        json={
            "ingredient_a_id": ing_by_code["MOD_A"]["id"],
            "ingredient_b_id": ing_by_code["MOD_B"]["id"],
            "reason": "Mutually exclusive impact modifiers",
        },
    )
    assert pair_resp.status_code == 201, pair_resp.text

    ratio_resp = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "Filler / Polymer ratio",
            "numerator_ingredient_id": ing_by_code["FILLER_TALC"]["id"],
            "denominator_ingredient_id": ing_by_code["POLY_BASE"]["id"],
            "min_ratio": 0.15,
            "max_ratio": 0.60,
        },
    )
    assert ratio_resp.status_code == 201, ratio_resp.text

    # 4. Add a target spec (non-cost) and a cost target
    tgt_resp = await client.post(
        f"/api/v1/projects/{project_id}/targets",
        headers=headers,
        json={
            "property_name": "Удар Шарпи, кДж/м2",
            "unit": "кДж/м2",
            "min_limit": 12.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
    )
    assert tgt_resp.status_code == 201, tgt_resp.text

    cost_tgt_resp = await client.post(
        f"/api/v1/projects/{project_id}/targets",
        headers=headers,
        json={
            "property_name": "Себестоимость, ₽/т",
            "unit": "₽/т",
            "min_limit": None,
            "max_limit": 200000.0,
            "direction": "minimize",
            "is_cost_target": True,
        },
    )
    assert cost_tgt_resp.status_code == 201, cost_tgt_resp.text

    # 5. POST .../doe/generate (JSON): verify 0 violations, sum == 100%, space_filling_score
    doe_json_resp = await client.post(
        f"/api/v1/projects/{project_id}/doe/generate",
        headers=headers,
        json={"n_experiments": 10, "random_seed": 42},
    )
    assert doe_json_resp.status_code == 200, doe_json_resp.text
    doe_data = doe_json_resp.json()
    assert doe_data["n_experiments"] == 10
    assert len(doe_data["experiments"]) == 10
    assert 0.0 < doe_data["space_filling_score"] <= 1.0
    assert doe_data["min_pairwise_distance"] > 0.0

    for exp in doe_data["experiments"]:
        shares = exp["ingredient_shares"]
        total_pct = sum(float(v) for v in shares.values())
        assert abs(total_pct - 100.0) <= 1e-3, f"{exp['experiment_code']} sum={total_pct}"
        assert abs(float(exp["mass_sum_pct"]) - 100.0) <= 1e-3
        # Forbidden pair check
        assert not (shares["MOD_A"] > 1e-6 and shares["MOD_B"] > 1e-6), (
            f"Forbidden pair violation in {exp['experiment_code']}"
        )
        # Ratio constraint check
        ratio_val = shares["FILLER_TALC"] / shares["POLY_BASE"]
        assert 0.15 - 1e-4 <= ratio_val <= 0.60 + 1e-4, (
            f"Ratio violation in {exp['experiment_code']}: {ratio_val:.4f}"
        )

    # 6. POST .../doe/generate?format=xlsx: download lab logbook
    doe_xlsx_resp = await client.post(
        f"/api/v1/projects/{project_id}/doe/generate",
        params={"format": "xlsx"},
        headers=headers,
        json={"n_experiments": 10, "random_seed": 42},
    )
    assert doe_xlsx_resp.status_code == 200, doe_xlsx_resp.text
    assert "spreadsheetml" in doe_xlsx_resp.headers["content-type"]
    assert "doe_plan_10exp.xlsx" in doe_xlsx_resp.headers["content-disposition"]

    # Inspect workbook structure & fill lab measurements into empty target column
    wb = openpyxl.load_workbook(BytesIO(doe_xlsx_resp.content))
    assert wb.sheetnames == ["Журнал_варок", "Допуски_ГОСТ_ТУ"]
    ws = wb["Журнал_варок"]
    headers_row = [str(ws.cell(row=1, column=c).value or "") for c in range(1, ws.max_column + 1)]
    assert headers_row[0] == "Код замеса"
    assert headers_row[1] == "Дата"
    assert "Удар Шарпи, кДж/м2" in headers_row
    assert "Себестоимость, ₽/т" not in headers_row
    assert headers_row[-1] == "Примечание"

    target_col_idx = headers_row.index("Удар Шарпи, кДж/м2") + 1
    date_col_idx = headers_row.index("Дата") + 1
    assert ws.max_row == 11  # header + 10 DoE experiments
    for row_idx in range(2, ws.max_row + 1):
        assert ws.cell(row=row_idx, column=target_col_idx).value is None
        ws.cell(row=row_idx, column=date_col_idx, value=f"2026-12-{row_idx:02d}")
        ws.cell(row=row_idx, column=target_col_idx, value=round(11.5 + row_idx * 0.8, 2))

    filled_buf = BytesIO()
    wb.save(filled_buf)
    filled_xlsx_bytes = filled_buf.getvalue()

    # 7. Reverse ETL roundtrip: upload filled DoE XLSX -> commit -> verify all 10 batches clean!
    upload_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads",
        headers=headers,
        files={
            "file": (
                "doe_plan_10exp_filled.xlsx",
                filled_xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_resp.status_code == 201, upload_resp.text
    preview = upload_resp.json()
    assert preview["selected_sheet"] == "Журнал_варок"
    assert preview["detected_header_row"] == 0
    assert len(preview["detected_targets"]) == 2

    suggested_by_col = {item["column_name"]: item for item in preview["suggested_mapping"]}
    assert suggested_by_col["Код замеса"]["role"] == "batch_code"
    assert suggested_by_col["Дата"]["role"] == "experiment_date"
    assert suggested_by_col["Удар Шарпи, кДж/м2"]["role"] == "target_property"
    for code in ing_by_code:
        assert suggested_by_col[code]["role"] == "ingredient"
        assert suggested_by_col[code]["canonical_code"] == code

    commit_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads/{preview['upload_id']}/commit",
        headers=headers,
        json={
            "sheet_name": preview["selected_sheet"],
            "header_row_index": preview["detected_header_row"],
            "column_mapping": preview["suggested_mapping"],
            "import_detected_targets": False,
        },
    )
    assert commit_resp.status_code == 202, commit_resp.text
    assert commit_resp.json()["status"] == "SUCCEEDED"

    batches_resp = await client.get(
        f"/api/v1/projects/{project_id}/batches?limit=100",
        headers=headers,
    )
    assert batches_resp.status_code == 200
    batches_data = batches_resp.json()
    assert batches_data["total"] == 10
    for batch in batches_data["items"]:
        assert batch["mass_balance_error"] is False
        assert batch["mass_sum_pct"] is not None
        assert abs(float(batch["mass_sum_pct"]) - 100.0) <= 1e-3
        props = {p["property_name"]: p["value"] for p in batch["properties"]}
        assert "Удар Шарпи, кДж/м2" in props and props["Удар Шарпи, кДж/м2"] is not None


@pytest.mark.asyncio
async def test_ingredient_passport_properties_crud_and_alembic_0006_sql(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify Ingredient passport properties CRUD persistence and Alembic 0006 offline SQL."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={"name": "Passport Properties Test", "vertical": "coatings_construction"},
    )
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["id"]

    # Create ingredient with passport properties
    create_resp = await client.post(
        f"/api/v1/projects/{project_id}/ingredients",
        headers=headers,
        json={
            "canonical_code": "RESIN_EP20",
            "canonical_name": "Эпоксидная смола ЭД-20",
            "price_rub_per_kg": 480.0,
            "min_pct": 20.0,
            "max_pct": 80.0,
            "properties": {" Плотность ": 1.08, "Вязкость": 450.0},
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    assert created["properties"] == {"Плотность": 1.08, "Вязкость": 450.0}
    ing_id = created["id"]

    # Confirm persisted on GET
    list_resp = await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=headers)
    assert list_resp.status_code == 200
    assert list_resp.json()[0]["properties"] == {"Плотность": 1.08, "Вязкость": 450.0}

    # PATCH properties to update/add keys
    patch_resp = await client.patch(
        f"/api/v1/projects/{project_id}/ingredients/{ing_id}",
        headers=headers,
        json={"properties": {"Плотность": 1.16, "Вязкость": 520.0, "Эпоксидное_число": 21.5}},
    )
    assert patch_resp.status_code == 200, patch_resp.text
    assert patch_resp.json()["properties"] == {
        "Плотность": 1.16,
        "Вязкость": 520.0,
        "Эпоксидное_число": 21.5,
    }

    # Invalid blank property key rejected with 422
    bad_resp = await client.patch(
        f"/api/v1/projects/{project_id}/ingredients/{ing_id}",
        headers=headers,
        json={"properties": {"   ": 1.0}},
    )
    assert bad_resp.status_code == 422

    # Verify offline Alembic SQL for 0005_ratio_constraints:0006_ingredient_properties
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option(
        "sqlalchemy.url",
        "postgresql+psycopg://formsynth_owner@localhost/formsynth",
    )

    sql_chunks: list[str] = []

    class _Collector:
        def write(self, data: str) -> int:
            sql_chunks.append(data)
            return len(data)

        def flush(self) -> None:
            return None

    cfg.output_buffer = _Collector()  # type: ignore[assignment]
    command.upgrade(cfg, "0005_ratio_constraints:0006_ingredient_properties", sql=True)
    rendered_sql = "".join(sql_chunks)
    assert "ALTER TABLE ingredients ADD COLUMN properties_json JSONB" in rendered_sql


def test_hardened_etl_dirty_csv_multisheet_xlsx_and_multipage_pdf() -> None:
    """Verify hardened ETL parsers directly on real dirty CSV, multi-sheet XLSX, and PDF assets."""
    # 1. Dirty CSV: 3-row header (name/symbol/unit), semicolon delimiter, lists & tuples in cells
    liion_csv = (
        _REPO_ROOT
        / "data"
        / "benchmarks"
        / "liion_electrolytes_zenodo"
        / "raw_liion_dirty_excerpt.csv"
    )
    assert liion_csv.is_file()
    parsed_csv = parse_csv(liion_csv.read_bytes())
    assert parsed_csv.header_row_index == 0
    assert len(parsed_csv.columns) == 29
    assert len(parsed_csv.rows) == 60
    assert "temperature (°C)" in parsed_csv.columns
    assert "PC (g)" in parsed_csv.columns
    assert "cell_constant,_standard_deviation" in parsed_csv.columns

    # Tuple "(4.72026, 0.00258)" extracts primary scalar 4.72026; list "[20000.0, ...]" is missing
    first_row = parsed_csv.rows[0]
    tuple_parsed = parse_numeric_value(first_row["cell_constant,_standard_deviation"])
    assert not tuple_parsed.is_missing
    assert tuple_parsed.value == pytest.approx(4.72026, rel=1e-5)

    list_parsed = parse_numeric_value(first_row["frequency (Hz)"])
    assert list_parsed.is_missing is True
    assert list_parsed.value is None

    # 2. 7-sheet WBM V2 XLSX: skips Cover_Page, Data_Dictionary, Statistical_Summary, etc.
    wbm_xlsx = (
        _REPO_ROOT / "data" / "benchmarks" / "wbm_drilling_fluids_v2_zenodo" / "raw_WBM_V2.xlsx"
    )
    assert wbm_xlsx.is_file()
    parsed_wbm = parse_excel(wbm_xlsx.read_bytes())
    assert len(parsed_wbm.sheets) == 7
    assert parsed_wbm.selected_sheet == "Full_Dataset"
    assert parsed_wbm.header_row_index == 0
    assert len(parsed_wbm.columns) == 33
    assert len(parsed_wbm.rows) == 620

    # 3. Geopolymer FA-ACC XLSX: skips Bibliography sheet and 11-row statistical summary banner
    geo_xlsx = (
        _REPO_ROOT
        / "data"
        / "benchmarks"
        / "geopolymer_concrete_zenodo"
        / "raw_FA-ACC_dataset.xlsx"
    )
    assert geo_xlsx.is_file()
    parsed_geo = parse_excel(geo_xlsx.read_bytes())
    assert parsed_geo.selected_sheet == "FA-ACC dataset"
    assert "Bibliography" in parsed_geo.sheets
    assert parsed_geo.header_row_index == 11
    assert len(parsed_geo.columns) >= 90
    assert len(parsed_geo.rows) >= 640

    # 4. Multi-page PDF lab protocol: extracts tabular rows cleanly across pages
    rebar_pdf = (
        _REPO_ROOT / "data" / "benchmarks" / "steel_rebar_pdf_zenodo" / "raw_GJETA-2025-0150.pdf"
    )
    assert rebar_pdf.is_file()
    parsed_pdf = parse_pdf(rebar_pdf.read_bytes())
    assert parsed_pdf.file_format == "pdf"
    assert len(parsed_pdf.columns) >= 6
    assert len(parsed_pdf.rows) >= 15
    assert any("Yield Stress" in col for col in parsed_pdf.columns)


@pytest.mark.asyncio
async def test_custom_qsar_train_list_validate_and_molecular_design_e2e(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Train project custom CSV QSAR, list metrics, validate with OOD, and run Molecular Design."""
    client, env = test_env
    headers_a = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    headers_b = await login_headers(
        client,
        email=env.tech_b_email,
        password=env.password,
        tenant_slug=env.tenant_b_slug,
    )

    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers_a,
        json={"name": "Custom QSAR Solubility Project", "vertical": "pharma_biotech"},
    )
    assert proj_resp.status_code == 201
    project_id: str = proj_resp.json()["id"]

    # Slice real 80-row sample from local air-gapped ESOL CSV
    esol_csv_path = _REPO_ROOT / "data" / "benchmarks" / "esol_solubility" / "delaney-processed.csv"
    assert esol_csv_path.is_file()
    lines = esol_csv_path.read_text(encoding="utf-8").splitlines()
    slice_csv_bytes = ("\n".join(lines[:81]) + "\n").encode("utf-8")

    # 1. Train custom QSAR model via POST .../molecules/qsar/train
    train_resp = await client.post(
        f"/api/v1/projects/{project_id}/molecules/qsar/train",
        headers=headers_a,
        files={"file": ("esol_80.csv", slice_csv_bytes, "text/csv")},
        data={
            "target_column": "measured log solubility in mols per litre",
            "property_name": "Custom_LogS_Lab",
            "unit": "log(mol/L)",
            "smiles_column": "smiles",
            "alpha": "0.10",
        },
    )
    assert train_resp.status_code == 201, train_resp.text
    trained = train_resp.json()
    assert trained["property_name"] == "Custom_LogS_Lab"
    assert trained["unit"] == "log(mol/L)"
    assert trained["n_samples"] == 80
    assert trained["cv_r2"] > 0.4, f"Expected cv_r2 > 0.4, got {trained['cv_r2']}"
    assert 0.5 <= trained["cv_picp"] <= 1.0, f"Unexpected cv_picp={trained['cv_picp']}"

    # 2. List persisted custom QSAR models via GET .../molecules/qsar
    list_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/qsar",
        headers=headers_a,
    )
    assert list_resp.status_code == 200, list_resp.text
    listed = list_resp.json()
    assert len(listed) == 1
    assert listed[0]["model_id"] == trained["model_id"]
    assert listed[0]["cv_r2"] == pytest.approx(trained["cv_r2"])

    # Tenant B must receive 404 when listing or validating with Tenant A's project_id
    b_list = await client.get(f"/api/v1/projects/{project_id}/molecules/qsar", headers=headers_b)
    assert b_list.status_code == 404
    b_val = await client.post(
        "/api/v1/molecules/validate",
        headers=headers_b,
        json={"smiles": "CCO", "project_id": project_id, "predict_properties": True},
    )
    assert b_val.status_code == 404

    # 3. Validate molecule WITH project_id -> includes custom_qsar_predictions & predicted_props
    val_resp = await client.post(
        "/api/v1/molecules/validate",
        headers=headers_a,
        json={
            "smiles": "Cc1occc1C(=O)Nc2ccccc2",
            "project_id": project_id,
            "predict_properties": True,
            "alpha": 0.10,
        },
    )
    assert val_resp.status_code == 200, val_resp.text
    val_data = val_resp.json()
    assert val_data["valid"] is True
    assert "Custom_LogS_Lab" in val_data["custom_qsar_predictions"]
    assert "Custom_LogS_Lab" in val_data["predicted_properties"]
    custom_pred = val_data["custom_qsar_predictions"]["Custom_LogS_Lab"]
    assert custom_pred["ood_status"] in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN")
    assert 0.0 <= custom_pred["max_tanimoto"] <= 1.0
    iv = custom_pred["interval"]
    assert iv["y_low"] <= iv["y_hat"] <= iv["y_high"]

    # 4. Run Molecular Design and verify generated candidates include custom_qsar_predictions
    design_resp = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_a,
        json={
            "seed_smiles": ["Cc1occc1C(=O)Nc2ccccc2"],
            "n_candidates": 4,
            "min_tanimoto": 0.15,
            "max_tanimoto": 0.95,
            "alpha": 0.10,
        },
    )
    assert design_resp.status_code == 202, design_resp.text
    run_id = design_resp.json()["run"]["id"]

    detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}",
        headers=headers_a,
    )
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()
    assert detail["status"] == "SUCCEEDED"
    assert len(detail["candidates"]) >= 1
    for cand in detail["candidates"]:
        assert "Custom_LogS_Lab" in cand["custom_qsar_predictions"]
        assert "Custom_LogS_Lab" in cand["predicted_properties"]
        c_pred = cand["custom_qsar_predictions"]["Custom_LogS_Lab"]
        assert c_pred["ood_status"] in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN")
        c_iv = c_pred["interval"]
        assert c_iv["y_low"] <= c_iv["y_hat"] <= c_iv["y_high"]
