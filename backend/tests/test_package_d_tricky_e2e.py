"""Package D: Tricky end-to-end & multi-tenant adversarial backend tests (zero mocks)."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_WBM_V2_XLSX = (
    REPO_ROOT / "data" / "benchmarks" / "wbm_drilling_fluids_v2_zenodo" / "raw_WBM_V2.xlsx"
)


@pytest.mark.asyncio
async def test_e2e_customer_from_scratch_raw_wbm_v2(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Empty project -> raw WBM_V2.xlsx -> auto-create/norm -> retro -> opt -> What-If -> XLSX."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    # 1. Create completely empty project (0 ingredients, 0 targets)
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers,
        json={
            "name": "Буровые растворы с нуля (WBM V2)",
            "vertical": "petrochem_specialties",
            "mass_balance_epsilon": 0.5,
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id: str = proj_resp.json()["id"]

    # 2. Upload raw 7-sheet raw_WBM_V2.xlsx directly into empty project
    raw_bytes = RAW_WBM_V2_XLSX.read_bytes()
    prev_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads",
        headers=headers,
        files={
            "file": (
                "raw_WBM_V2.xlsx",
                raw_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert prev_resp.status_code == 201, prev_resp.text
    preview = prev_resp.json()
    assert preview["selected_sheet"] == "Full_Dataset"
    assert preview["detected_header_row"] == 0

    mapping_by_col = {m["column_name"]: m for m in preview["suggested_mapping"]}
    # Utility text columns auto-ignored without manual clicking
    for text_col in ("Operator", "Shift", "Viscometer_Model", "Formulation_Family"):
        assert mapping_by_col[text_col]["role"] == "ignore", (
            f"Expected {text_col} to auto-ignore, got {mapping_by_col[text_col]['role']}"
        )
    assert mapping_by_col["Sample_ID"]["role"] == "batch_code"
    assert mapping_by_col["Test_Date"]["role"] == "experiment_date"
    assert mapping_by_col["Bentonite_ppb"]["role"] == "ingredient"
    assert mapping_by_col["Water_Volume_mL"]["role"] == "ingredient"
    assert mapping_by_col["PV_cP"]["role"] == "target_property"
    assert mapping_by_col["FL_API_mL"]["role"] == "target_property"

    # Keep a focused 2-target mapping (PV_cP & FL_API_mL) so E2E retrotest+optimization stay fast
    trimmed_mapping = []
    for item in preview["suggested_mapping"]:
        if item["role"] == "target_property" and item["column_name"] not in {"PV_cP", "FL_API_mL"}:
            trimmed_mapping.append({**item, "role": "ignore"})
        else:
            trimmed_mapping.append(item)

    # 3. Commit with auto_create_missing_entities=True & auto_normalize_shares_to_100=True
    commit_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads/{preview['upload_id']}/commit",
        headers=headers,
        json={
            "sheet_name": preview["selected_sheet"],
            "header_row_index": preview["detected_header_row"],
            "column_mapping": trimmed_mapping,
            "import_detected_targets": True,
            "auto_create_missing_entities": True,
            "auto_normalize_shares_to_100": True,
        },
    )
    assert commit_resp.status_code == 202, commit_resp.text
    job_id = commit_resp.json()["job_id"]
    job_data = (await client.get(f"/api/v1/jobs/{job_id}", headers=headers)).json()
    assert job_data["status"] == "SUCCEEDED", job_data
    summary = job_data["result_json"]
    assert summary["total_batches"] == 620
    assert summary["mass_balance_error_count"] == 0
    assert summary["normalized_batch_count"] == 620
    assert summary["normalization_scale_factor_median"] is not None
    assert len(summary["auto_created_ingredients"]) == 12
    assert set(summary["auto_created_targets"]) == {"PV_cP", "FL_API_mL"}

    # Verify ingredients & targets auto-created in catalog
    ings = (await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=headers)).json()
    targets = (await client.get(f"/api/v1/projects/{project_id}/targets", headers=headers)).json()
    assert len(ings) == 12
    assert all(ing["price_rub_per_kg"] == pytest.approx(100.0) for ing in ings)
    assert {t["property_name"] for t in targets} == {"PV_cP", "FL_API_mL"}
    fl_spec = next(t for t in targets if t["property_name"] == "FL_API_mL")
    assert fl_spec["direction"] == "minimize"

    # 4. Run blind retrotest immediately without touching catalog
    retro_resp = await client.post(
        f"/api/v1/projects/{project_id}/retrotest",
        headers=headers,
        json={
            "mode": "time_split",
            "alpha": 0.10,
            "n_splits": 5,
            "target_names": ["PV_cP"],
            "exclude_mass_balance_errors": True,
        },
    )
    assert retro_resp.status_code == 202, retro_resp.text
    retro_id = retro_resp.json()["run_id"]
    retro_detail = (
        await client.get(f"/api/v1/projects/{project_id}/retrotest/{retro_id}", headers=headers)
    ).json()
    assert retro_detail["status"] == "SUCCEEDED"
    assert retro_detail["split_strategy_applied"] == "time_split"
    assert retro_detail["n_unique_formulations"] == 620
    assert retro_detail["metrics"][0]["r2"] > 0.70

    # 5. Run multi-objective optimization
    opt_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers,
        json={
            "n_candidates": 5,
            "alpha": 0.10,
            "retrotest_run_id": retro_id,
            "primary_property_name": "PV_cP",
            "exclude_mass_balance_errors": True,
        },
    )
    assert opt_resp.status_code == 202, opt_resp.text
    opt_id = opt_resp.json()["run_id"]
    opt_detail = (
        await client.get(f"/api/v1/projects/{project_id}/optimizations/{opt_id}", headers=headers)
    ).json()
    assert opt_detail["status"] == "SUCCEEDED"
    assert len(opt_detail["candidates"]) == 5
    cand0 = opt_detail["candidates"][0]
    assert abs(sum(cand0["ingredient_shares"].values()) - 100.0) <= 1e-3

    # 6. Call What-If /predict-single on candidate 0
    wif_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/predict-single",
        headers=headers,
        json={
            "ingredient_shares": cand0["ingredient_shares"],
            "process_params": cand0["process_params"],
            "alpha": 0.10,
        },
    )
    assert wif_resp.status_code == 200, wif_resp.text
    wif_data = wif_resp.json()
    assert "PV_cP" in wif_data["predictions"]
    assert wif_data["constraint_violations"] == []

    # 7. Download Lab Batch Sheet XLSX and verify live Excel formulas & sums
    sheet_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{opt_id}/candidates/{cand0['id']}/batch-sheet?batch_mass_g=500",
        headers=headers,
    )
    assert sheet_resp.status_code == 200, sheet_resp.text
    wb = openpyxl.load_workbook(io.BytesIO(sheet_resp.content), data_only=False)
    ws = wb.active
    assert ws is not None
    all_formulas = [
        str(cell.value)
        for row in ws.iter_rows(values_only=False)
        for cell in row
        if isinstance(cell.value, str) and cell.value.startswith("=")
    ]
    assert any("SUM(" in f.upper() for f in all_formulas), f"Missing SUM formula: {all_formulas}"
    wb.close()


@pytest.mark.asyncio
async def test_multi_constrained_conflict_and_contradictory_ratio_diagnostic(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """All 4 constraint families active -> 0 violations; contradictory ratio -> clean 422."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    # Create project from synthetic PP compound demo (6 ingredients + 1 forbidden pair)
    demo_resp = await client.post(
        "/api/v1/projects/from-demo/pp_compound_synthetic",
        headers=headers,
        json={
            "project_name": "Конфликтные ограничения E2E",
            "run_retrotest": False,
            "run_optimization": False,
        },
    )
    assert demo_resp.status_code == 201, demo_resp.text
    project_id: str = demo_resp.json()["project"]["id"]

    ings = (await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=headers)).json()
    by_code = {i["canonical_code"]: i for i in ings}

    # Add 2 group constraints
    gc1 = await client.post(
        f"/api/v1/projects/{project_id}/constraints/groups",
        headers=headers,
        json={
            "name": "Наполнители и эластомеры",
            "ingredient_ids": [
                by_code["TALC_MT"]["id"],
                by_code["POE_8150"]["id"],
                by_code["POE_CN_815"]["id"],
            ],
            "min_sum_pct": 15.0,
            "max_sum_pct": 45.0,
        },
    )
    assert gc1.status_code == 201, gc1.text

    gc2 = await client.post(
        f"/api/v1/projects/{project_id}/constraints/groups",
        headers=headers,
        json={
            "name": "Пакет стабилизации",
            "ingredient_ids": [by_code["AO_1010"]["id"], by_code["CA_ST"]["id"]],
            "min_sum_pct": 0.2,
            "max_sum_pct": 2.0,
        },
    )
    assert gc2.status_code == 201, gc2.text

    # Add 2 feasible ratio constraints
    rc1 = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "База к тальку",
            "numerator_ingredient_id": by_code["PP_01030"]["id"],
            "denominator_ingredient_id": by_code["TALC_MT"]["id"],
            "min_ratio": 2.0,
            "max_ratio": 10.0,
        },
    )
    assert rc1.status_code == 201, rc1.text

    rc2 = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "Антиоксидант к стеарату",
            "numerator_ingredient_id": by_code["AO_1010"]["id"],
            "denominator_ingredient_id": by_code["CA_ST"]["id"],
            "min_ratio": 0.3,
            "max_ratio": 4.0,
        },
    )
    assert rc2.status_code == 201, rc2.text

    # 1. Run optimization with all 4 constraint families active simultaneously
    opt_ok = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers,
        json={"n_candidates": 5, "alpha": 0.10, "exclude_mass_balance_errors": True},
    )
    assert opt_ok.status_code == 202, opt_ok.text
    opt_detail = (
        await client.get(
            f"/api/v1/projects/{project_id}/optimizations/{opt_ok.json()['run_id']}",
            headers=headers,
        )
    ).json()
    assert opt_detail["status"] == "SUCCEEDED"
    assert len(opt_detail["candidates"]) == 5

    for cand in opt_detail["candidates"]:
        sh = cand["ingredient_shares"]
        assert abs(sum(sh.values()) - 100.0) <= 1e-3
        # Forbidden pair POE_8150 <-> POE_CN_815
        assert not (sh["POE_8150"] > 1e-6 and sh["POE_CN_815"] > 1e-6)
        # Group constraints
        g1_sum = sh["TALC_MT"] + sh["POE_8150"] + sh["POE_CN_815"]
        g2_sum = sh["AO_1010"] + sh["CA_ST"]
        assert 15.0 - 1e-3 <= g1_sum <= 45.0 + 1e-3
        assert 0.2 - 1e-3 <= g2_sum <= 2.0 + 1e-3
        # Ratio constraints
        r1 = sh["PP_01030"] / sh["TALC_MT"]
        r2 = sh["AO_1010"] / sh["CA_ST"]
        assert 2.0 - 1e-3 <= r1 <= 10.0 + 1e-3
        assert 0.3 - 1e-3 <= r2 <= 4.0 + 1e-3

    # 2. Add a directly contradictory ratio constraint (PP / TALC >= 50, impossible when TALC >= 5%)
    rc_bad = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "Противоречивое соотношение",
            "numerator_ingredient_id": by_code["PP_01030"]["id"],
            "denominator_ingredient_id": by_code["TALC_MT"]["id"],
            "min_ratio": 50.0,
            "max_ratio": 100.0,
        },
    )
    assert rc_bad.status_code == 201, rc_bad.text

    opt_conflict = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers,
        json={"n_candidates": 5, "alpha": 0.10, "exclude_mass_balance_errors": True},
    )
    # Must NOT crash with HTTP 500; must return clean 422 diagnostic failure
    assert opt_conflict.status_code == 422, (
        f"Expected 422, got {opt_conflict.status_code}: {opt_conflict.text}"
    )
    assert len(opt_conflict.json()["detail"]) > 10


@pytest.mark.asyncio
async def test_active_learning_invalidates_what_if_cache_deterministically(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Active Learning feedback must invalidate What-If LRU cache and shift prediction."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    demo_resp = await client.post(
        "/api/v1/projects/from-demo/pp_compound_synthetic",
        headers=headers,
        json={
            "project_name": "AL + What-If Cache Invalidation",
            "run_retrotest": False,
            "run_optimization": True,
            "n_candidates": 5,
        },
    )
    assert demo_resp.status_code == 201, demo_resp.text
    project_id: str = demo_resp.json()["project"]["id"]
    opt_run_id: str = demo_resp.json()["optimization_run"]["run_id"]
    opt_detail = (
        await client.get(
            f"/api/v1/projects/{project_id}/optimizations/{opt_run_id}",
            headers=headers,
        )
    ).json()
    cand = opt_detail["candidates"][0]

    # 1. Cold What-If call (cache_hit=False), then warm repeat (cache_hit=True)
    wif_payload = {
        "ingredient_shares": cand["ingredient_shares"],
        "process_params": cand["process_params"],
        "alpha": 0.10,
    }
    w1 = (
        await client.post(
            f"/api/v1/projects/{project_id}/optimizations/predict-single",
            headers=headers,
            json=wif_payload,
        )
    ).json()
    assert w1["cache_hit"] is False

    w2 = (
        await client.post(
            f"/api/v1/projects/{project_id}/optimizations/predict-single",
            headers=headers,
            json=wif_payload,
        )
    ).json()
    assert w2["cache_hit"] is True
    assert w2["predictions"] == w1["predictions"]

    # 2. Submit new lab measurement via Active Learning (markedly shifted Charpy & MFI)
    al_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/{opt_run_id}/feedback",
        headers=headers,
        json={
            "items": [
                {
                    "candidate_code": cand["candidate_code"],
                    "measured_properties": {
                        "Удар Шарпи, кДж/м2": 32.5,
                        "ПТР, г/10мин": 14.5,
                        "Модуль изгиба, МПа": 2150.0,
                    },
                    "technologist_note": "Фактический замер для проверки инвалидации кэша",
                }
            ],
            "trigger_next_iteration": False,
        },
    )
    assert al_resp.status_code == 200, al_resp.text
    assert al_resp.json()["recorded_batches"] == 1

    # 3. What-If cache MUST be invalidated (cache_hit=False) and predictions shifted
    w3 = (
        await client.post(
            f"/api/v1/projects/{project_id}/optimizations/predict-single",
            headers=headers,
            json=wif_payload,
        )
    ).json()
    assert w3["cache_hit"] is False
    charpy_before = w1["predictions"]["Удар Шарпи, кДж/м2"]["y_hat"]
    charpy_after = w3["predictions"]["Удар Шарпи, кДж/м2"]["y_hat"]
    assert charpy_after != pytest.approx(charpy_before, abs=1e-4)

    # 4. Subsequent call with same payload hits the freshly updated cache deterministically
    w4 = (
        await client.post(
            f"/api/v1/projects/{project_id}/optimizations/predict-single",
            headers=headers,
            json=wif_payload,
        )
    ).json()
    assert w4["cache_hit"] is True
    assert w4["predictions"] == w3["predictions"]


@pytest.mark.asyncio
async def test_cross_tenant_isolation_packages_v_and_g(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Tenant B must get 404/403 on Package V & G endpoints for Tenant A's project."""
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

    # Tenant A creates demo project, sets ingredient properties_json, ratio constraint, and QSAR
    demo_resp = await client.post(
        "/api/v1/projects/from-demo/pp_compound_synthetic",
        headers=headers_a,
        json={
            "project_name": "Секретный проект Тенанта A",
            "run_retrotest": False,
            "run_optimization": False,
        },
    )
    assert demo_resp.status_code == 201, demo_resp.text
    proj_a_id: str = demo_resp.json()["project"]["id"]

    ings_a = (
        await client.get(f"/api/v1/projects/{proj_a_id}/ingredients", headers=headers_a)
    ).json()
    ing0 = ings_a[0]
    ing1 = ings_a[1]

    patch_prop = await client.patch(
        f"/api/v1/projects/{proj_a_id}/ingredients/{ing0['id']}",
        headers=headers_a,
        json={"properties": {"mfi_230c": 12.5, "density_g_cm3": 0.905}},
    )
    assert patch_prop.status_code == 200

    rc_a = await client.post(
        f"/api/v1/projects/{proj_a_id}/ratio-constraints",
        headers=headers_a,
        json={
            "name": "Секретное соотношение A",
            "numerator_ingredient_id": ing0["id"],
            "denominator_ingredient_id": ing1["id"],
            "min_ratio": 0.5,
            "max_ratio": 5.0,
        },
    )
    assert rc_a.status_code == 201
    rc_a_id = rc_a.json()["id"]

    # Tenant B attempts to access every Package V & G endpoint on Tenant A's project
    forbidden_or_missing = {403, 404}

    r_list_rc = await client.get(
        f"/api/v1/projects/{proj_a_id}/ratio-constraints", headers=headers_b
    )
    assert r_list_rc.status_code in forbidden_or_missing

    r_del_rc = await client.delete(
        f"/api/v1/projects/{proj_a_id}/ratio-constraints/{rc_a_id}", headers=headers_b
    )
    assert r_del_rc.status_code in forbidden_or_missing

    r_doe = await client.post(
        f"/api/v1/projects/{proj_a_id}/doe/generate",
        headers=headers_b,
        json={"n_experiments": 10},
    )
    assert r_doe.status_code in forbidden_or_missing

    r_wif = await client.post(
        f"/api/v1/projects/{proj_a_id}/optimizations/predict-single",
        headers=headers_b,
        json={"ingredient_shares": {ing0["canonical_code"]: 100.0}, "alpha": 0.10},
    )
    assert r_wif.status_code in forbidden_or_missing

    r_qsar_list = await client.get(
        f"/api/v1/projects/{proj_a_id}/molecules/qsar", headers=headers_b
    )
    assert r_qsar_list.status_code in forbidden_or_missing

    r_qsar_train = await client.post(
        f"/api/v1/projects/{proj_a_id}/molecules/qsar/train",
        headers=headers_b,
        data={"target_column": "y", "property_name": "Hack"},
        files={"file": ("hack.csv", b"smiles,y\nCCO,1.0\n", "text/csv")},
    )
    assert r_qsar_train.status_code in forbidden_or_missing

    r_ing_patch = await client.patch(
        f"/api/v1/projects/{proj_a_id}/ingredients/{ing0['id']}",
        headers=headers_b,
        json={"properties": {"mfi_230c": 999.0}},
    )
    assert r_ing_patch.status_code in forbidden_or_missing

    r_ing_list = await client.get(
        f"/api/v1/projects/{proj_a_id}/ingredients", headers=headers_b
    )
    assert r_ing_list.status_code in forbidden_or_missing
