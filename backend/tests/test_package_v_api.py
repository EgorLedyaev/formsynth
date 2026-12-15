"""Integration tests for Package V backend APIs (zero mocks, real SQLite + ML Core).

Verifies:
1. CRUD ``GET/POST/DELETE /api/v1/projects/{project_id}/ratio-constraints`` and end-to-end
   propagation into Pareto optimization (0 ratio violations on all generated candidates).
2. Offline Alembic SQL check for migration ``0005_ratio_constraints`` (PG16 RLS policies).
3. Interactive What-If endpoint ``POST /api/v1/projects/{project_id}/optimizations/predict-single``
   with LRU model caching (2nd call hits cache and responds in < 200 ms, returns
   ``feature_contributions``, ``ood_status``, and detects ratio constraint violations).
4. Printable Lab Batch Sheet XLSX export with custom ``batch_mass_g`` and live Excel formulas.
"""

from __future__ import annotations

import time
from io import BytesIO
from pathlib import Path

import openpyxl
import pytest
from alembic.config import Config
from httpx import AsyncClient

from alembic import command
from app.db.rls import RLS_TABLES
from tests.conftest import SeededTestEnv, login_headers


@pytest.mark.asyncio
async def test_package_v_ratio_constraints_what_if_and_batch_sheet_e2e(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Full E2E test: ratio constraints CRUD + optimization + What-If (<200ms hit) + batch sheet."""
    client, env = test_env
    headers = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    # 1. Deploy the real synthetic PP-compound demo project (without auto-running yet)
    demo_resp = await client.post(
        "/api/v1/projects/from-demo/pp_compound_synthetic",
        headers=headers,
        json={
            "project_name": "Package V E2E Compound",
            "run_retrotest": False,
            "run_optimization": False,
        },
    )
    assert demo_resp.status_code == 201, demo_resp.text
    project_id = demo_resp.json()["project"]["id"]

    ings_resp = await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=headers)
    assert ing_resp_ok(ings_resp.status_code)
    ingredients = ing_resp_items = ings_resp.json()
    assert len(ingredients) >= 3
    by_code = {item["canonical_code"]: item for item in ing_resp_items}

    # Pick two active ingredients with broad bounds (PP_01030 and TALC_MT)
    num_ing = by_code["TALC_MT"]
    den_ing = by_code["PP_01030"]

    # 2. Ratio Constraints CRUD (GET empty -> POST -> GET -> DELETE -> re-POST for optimization)
    empty_rc = await client.get(
        f"/api/v1/projects/{project_id}/ratio-constraints", headers=headers
    )
    assert empty_rc.status_code == 200
    assert empty_rc.json() == []

    create_rc = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "Talc / PP ratio",
            "numerator_ingredient_id": num_ing["id"],
            "denominator_ingredient_id": den_ing["id"],
            "min_ratio": 0.15,
            "max_ratio": 0.45,
        },
    )
    assert create_rc.status_code == 201, create_rc.text
    rc_data = create_rc.json()
    assert rc_data["numerator_code"] == "TALC_MT"
    assert rc_data["denominator_code"] == "PP_01030"
    assert rc_data["min_ratio"] == pytest.approx(0.15)
    assert rc_data["max_ratio"] == pytest.approx(0.45)

    list_rc = await client.get(
        f"/api/v1/projects/{project_id}/ratio-constraints", headers=headers
    )
    assert list_rc.status_code == 200
    assert len(list_rc.json()) == 1

    # Delete and recreate to exercise DELETE 204
    del_rc = await client.delete(
        f"/api/v1/projects/{project_id}/ratio-constraints/{rc_data['id']}",
        headers=headers,
    )
    assert del_rc.status_code == 204

    recreate_rc = await client.post(
        f"/api/v1/projects/{project_id}/ratio-constraints",
        headers=headers,
        json={
            "name": "Talc / PP ratio",
            "numerator_ingredient_id": num_ing["id"],
            "denominator_ingredient_id": den_ing["id"],
            "min_ratio": 0.15,
            "max_ratio": 0.45,
        },
    )
    assert recreate_rc.status_code == 201

    # 3. Run optimization and confirm ALL candidates obey TALC_MT / PP_01030 in [0.15, 0.45]
    opt_start = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers,
        json={"n_candidates": 5, "alpha": 0.10, "exclude_mass_balance_errors": True},
    )
    assert opt_start.status_code == 202, opt_start.text
    run_id = opt_start.json()["run_id"]

    opt_detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}",
        headers=headers,
    )
    assert opt_detail_resp.status_code == 200
    opt_detail = opt_detail_resp.json()
    assert opt_detail["status"] == "SUCCEEDED"
    assert len(opt_detail["candidates"]) == 5
    assert "best_savings_rub_per_ton" in opt_detail

    for cand in opt_detail["candidates"]:
        shares = cand["ingredient_shares"]
        ratio = shares["TALC_MT"] / shares["PP_01030"]
        assert 0.15 - 1e-4 <= ratio <= 0.45 + 1e-4, (
            f"Candidate {cand['candidate_code']} violated ratio [0.15, 0.45]: {ratio:.4f}"
        )

    # 4. Interactive What-If /predict-single: 1st call fits & caches, 2nd call hits cache (< 200ms)
    first_cand = opt_detail["candidates"][0]
    what_if_payload = {
        "ingredient_shares": first_cand["ingredient_shares"],
        "process_params": first_cand["process_params"],
        "baseline_batch_id": opt_detail["baseline_batch_id"],
        "alpha": 0.10,
    }
    wi_cold = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/predict-single",
        headers=headers,
        json=what_if_payload,
    )
    assert wi_cold.status_code == 200, wi_cold.text
    cold_body = wi_cold.json()
    assert cold_body["cache_hit"] is False
    assert cold_body["ood_status"] in ("IN_DOMAIN", "BORDERLINE", "OOD_HIGH_RISK")
    assert cold_body["cost_per_ton_rub"] > 0.0
    assert cold_body["constraint_violations"] == []
    assert len(cold_body["predictions"]) >= 1
    assert len(cold_body["feature_contributions"]) >= 1
    for prop_pred in cold_body["predictions"].values():
        assert prop_pred["status"] in ("PASS", "RISK", "FAIL")
        assert prop_pred["y_low"] <= prop_pred["y_hat"] <= prop_pred["y_high"]

    # Second call with tweaked shares hits LRU cache and responds in < 200 ms
    tweaked_shares = dict(first_cand["ingredient_shares"])
    tweaked_shares["PP_01030"] = max(10.0, tweaked_shares["PP_01030"] - 1.0)
    tweaked_shares["TALC_MT"] = tweaked_shares["TALC_MT"] + 1.0

    t0 = time.perf_counter()
    wi_warm = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/predict-single",
        headers=headers,
        json={
            "ingredient_shares": tweaked_shares,
            "process_params": first_cand["process_params"],
            "baseline_batch_id": opt_detail["baseline_batch_id"],
            "alpha": 0.10,
        },
    )
    warm_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert wi_warm.status_code == 200, wi_warm.text
    warm_body = wi_warm.json()
    assert warm_body["cache_hit"] is True
    assert warm_elapsed_ms < 200.0, (
        f"Expected cached /predict-single < 200ms, got {warm_elapsed_ms:.1f}ms"
    )

    # Violating ratio constraint must surface in constraint_violations
    viol_shares = dict(first_cand["ingredient_shares"])
    viol_shares["TALC_MT"] = 45.0
    viol_shares["PP_01030"] = 45.0
    wi_viol = await client.post(
        f"/api/v1/projects/{project_id}/optimizations/predict-single",
        headers=headers,
        json={"ingredient_shares": viol_shares, "alpha": 0.10},
    )
    assert wi_viol.status_code == 200
    assert any("Ratio constraint" in v for v in wi_viol.json()["constraint_violations"])

    # 5. Printable Lab Batch Sheet XLSX with custom batch_mass_g=2500
    sheet_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}/candidates/{first_cand['id']}/batch-sheet",
        params={"batch_mass_g": 2500},
        headers=headers,
    )
    assert sheet_resp.status_code == 200, sheet_resp.text
    assert "spreadsheetml" in sheet_resp.headers["content-type"]

    wb = openpyxl.load_workbook(BytesIO(sheet_resp.content), data_only=False)
    assert "Карта_варки" in wb.sheetnames
    ws = wb["Карта_варки"]
    assert float(ws["B5"].value) == pytest.approx(2500.0)
    formulas = [
        str(cell.value)
        for row in ws.iter_rows()
        for cell in row
        if isinstance(cell.value, str) and cell.value.startswith("=")
    ]
    assert any("*$B$5" in f for f in formulas)
    assert any("/1000" in f for f in formulas)
    assert any(f.startswith("=SUM(") for f in formulas)


def ing_resp_ok(code: int) -> bool:
    return code == 200


def test_alembic_0005_ratio_constraints_offline_rls_sql() -> None:
    """Verify migration 0005 creates ingredient_ratio_constraints with PG16 RLS policies."""
    assert "ingredient_ratio_constraints" in RLS_TABLES
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_ini = backend_dir / "alembic.ini"
    cfg = Config(str(alembic_ini))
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
    command.upgrade(cfg, "0004_molecular_design:0005_ratio_constraints", sql=True)
    rendered_sql = "".join(sql_chunks)

    assert "CREATE TABLE ingredient_ratio_constraints" in rendered_sql
    assert "ALTER TABLE ingredient_ratio_constraints ENABLE ROW LEVEL SECURITY" in rendered_sql
    assert "ALTER TABLE ingredient_ratio_constraints FORCE ROW LEVEL SECURITY" in rendered_sql
    assert "CREATE POLICY tenant_isolation_ingredient_ratio_constraints" in rendered_sql
    assert (
        "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE ingredient_ratio_constraints"
        in rendered_sql
    )
