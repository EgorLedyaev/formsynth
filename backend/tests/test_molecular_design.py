"""Stage 4 E2E Molecular Design Engine (Core 2) API, Celery, Export & PG16 RLS SQL suite."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from alembic.config import Config
from httpx import AsyncClient

from alembic import command
from app.api.v1.molecular_export import MOLECULAR_XLSX_SHEETS
from tests.conftest import SeededTestEnv, login_headers, temporary_env

BACKEND_DIR = Path(__file__).resolve().parents[1]

SDS_SMILES = "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"
BHT_SMILES = "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1"
IBUPROFEN_SMILES = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
PAINS_RHODANINE_SMILES = "O=C1NC(=S)SC1=Cc2ccccc2"
INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


def _assert_airgapped_svg(svg_markup: str) -> None:
    """Ensure RDKit SVG markup is valid and strictly free of external network URLs."""
    assert "<svg" in svg_markup
    assert "</svg>" in svg_markup
    # Allow standard SVG XML namespace only; forbid external stylesheet/script/image URLs
    stripped = svg_markup.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped
    assert "https://" not in stripped


@pytest.mark.asyncio
async def test_validate_molecules_industrial_pains_and_invalid_smiles(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Validate real industrial molecules, PAINS rhodanine alert, and invalid SMILES."""
    client, env = test_env
    headers_viewer = await login_headers(
        client,
        email=env.viewer_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    for label, smi in (
        ("SDS", SDS_SMILES),
        ("BHT", BHT_SMILES),
        ("Ibuprofen", IBUPROFEN_SMILES),
    ):
        resp = await client.post(
            "/api/v1/molecules/validate",
            headers=headers_viewer,
            json={
                "smiles": smi,
                "reference_smiles": IBUPROFEN_SMILES,
                "excluded_smiles": [BHT_SMILES],
                "predict_properties": True,
                "alpha": 0.10,
            },
        )
        assert resp.status_code == 200, f"{label} failed: {resp.text}"
        data = resp.json()
        assert data["valid"] is True
        assert data["error_message"] is None
        assert data["canonical_smiles"]
        assert INCHIKEY_RE.match(data["inchikey"]), f"Bad InChIKey for {label}: {data['inchikey']}"
        _assert_airgapped_svg(data["svg_markup"])

        desc = data["descriptors"]
        assert desc is not None
        assert desc["mw"] > 0.0
        assert 1.0 <= desc["sa_score"] <= 10.0
        assert 0.0 <= desc["qed"] <= 1.0
        assert data["pains_alerts"] == []
        assert data["tanimoto_to_reference"] is not None
        assert 0.0 <= data["tanimoto_to_reference"] <= 1.0
        assert data["max_tanimoto_excluded"] is not None
        assert 0.0 <= data["max_tanimoto_excluded"] <= 1.0

        logs_iv = data["predicted_properties"]["logS"]
        assert logs_iv["y_low"] < logs_iv["y_hat"] < logs_iv["y_high"], (
            f"Degenerate MAPIE logS interval for {label}: {logs_iv}"
        )
        assert logs_iv["alpha"] == pytest.approx(0.10)

    # PAINS rhodanine must trigger PAINS alert
    pains_resp = await client.post(
        "/api/v1/molecules/validate",
        headers=headers_viewer,
        json={"smiles": PAINS_RHODANINE_SMILES, "predict_properties": True, "alpha": 0.10},
    )
    assert pains_resp.status_code == 200, pains_resp.text
    pains_data = pains_resp.json()
    assert pains_data["valid"] is True
    assert len(pains_data["pains_alerts"]) >= 1
    _assert_airgapped_svg(pains_data["svg_markup"])
    assert INCHIKEY_RE.match(pains_data["inchikey"])

    # Invalid SMILES returns 200 with valid=False and error_message
    invalid_resp = await client.post(
        "/api/v1/molecules/validate",
        headers=headers_viewer,
        json={"smiles": "not_a_smiles_123", "predict_properties": True},
    )
    assert invalid_resp.status_code == 200, invalid_resp.text
    invalid_data = invalid_resp.json()
    assert invalid_data["valid"] is False
    assert invalid_data["error_message"]
    assert invalid_data["canonical_smiles"] is None
    assert invalid_data["inchikey"] is None


@pytest.mark.asyncio
async def test_e2e_molecular_design_generation_retrosynthesis_exports_and_isolation(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Full Stage 4 E2E: design via gpu_compute -> DB persistence -> PDF/XLSX -> RBAC & RLS."""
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

    # 1. Create project under Tenant A
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=headers_tech,
        json={
            "name": "Молекулярный дизайн антиоксидантов и ПАВ",
            "vertical": "petrochem_specialties",
            "description": "Генерация аналогов с ретросинтезом и прогнозом logS",
            "mass_balance_epsilon": 0.5,
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id: str = proj_resp.json()["id"]

    # 2. Viewer cannot launch molecular design (403)
    viewer_resp = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_viewer,
        json={
            "seed_smiles": [IBUPROFEN_SMILES],
            "n_candidates": 6,
            "target_constraints": {},
            "excluded_smiles": [],
            "apply_pains_filter": True,
            "apply_brenk_filter": False,
            "min_tanimoto": 0.20,
            "max_tanimoto": 0.90,
            "novelty_tanimoto_threshold": 0.85,
            "max_sa_score": 6.0,
            "alpha": 0.10,
        },
    )
    assert viewer_resp.status_code == 403

    # 3. Syntactically invalid seed SMILES rejected with 422
    bad_seed_resp = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_tech,
        json={
            "seed_smiles": ["not_a_smiles_123"],
            "n_candidates": 6,
            "target_constraints": {},
            "excluded_smiles": [],
            "apply_pains_filter": True,
            "apply_brenk_filter": False,
            "min_tanimoto": 0.20,
            "max_tanimoto": 0.90,
            "novelty_tanimoto_threshold": 0.85,
            "max_sa_score": 6.0,
            "alpha": 0.10,
        },
    )
    assert bad_seed_resp.status_code == 422

    # 4. Launch Run #1 on Ibuprofen via Celery gpu_compute eager mode
    min_tan = 0.20
    max_tan = 0.90
    start_resp = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_tech,
        json={
            "seed_smiles": [IBUPROFEN_SMILES],
            "n_candidates": 8,
            "target_constraints": {"mw": [140.0, 400.0]},
            "excluded_smiles": [BHT_SMILES],
            "apply_pains_filter": True,
            "apply_brenk_filter": False,
            "min_tanimoto": min_tan,
            "max_tanimoto": max_tan,
            "novelty_tanimoto_threshold": 0.85,
            "max_sa_score": 6.0,
            "alpha": 0.10,
        },
    )
    assert start_resp.status_code == 202, start_resp.text
    start_data = start_resp.json()
    assert start_data["status"] == "SUCCEEDED"
    job_id: str = start_data["job_id"]
    run_id: str = start_data["run"]["id"]
    assert start_data["run"]["candidate_count"] >= 1
    assert start_data["run"]["compute_backend"] == "local_cpu"

    # Verify BackgroundJob status & queue
    job_resp = await client.get(f"/api/v1/jobs/{job_id}", headers=headers_tech)
    assert job_resp.status_code == 200, job_resp.text
    job_data = job_resp.json()
    assert job_data["queue_name"] == "gpu_compute"
    assert job_data["job_type"] == "molecular_design"
    assert job_data["status"] == "SUCCEEDED"
    assert job_data["progress_pct"] == 100

    # 5. Launch Run #2 on BHT + SDS to verify multi-seed & list ordering
    start_resp_2 = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_tech,
        json={
            "seed_smiles": [BHT_SMILES, SDS_SMILES],
            "n_candidates": 5,
            "target_constraints": {},
            "excluded_smiles": [],
            "apply_pains_filter": True,
            "apply_brenk_filter": False,
            "min_tanimoto": 0.20,
            "max_tanimoto": 0.95,
            "novelty_tanimoto_threshold": 0.90,
            "max_sa_score": 6.0,
            "alpha": 0.10,
        },
    )
    assert start_resp_2.status_code == 202, start_resp_2.text
    run_id_2: str = start_resp_2.json()["run"]["id"]
    assert start_resp_2.json()["status"] == "SUCCEEDED"

    # 6. List runs -> contains both runs
    list_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers_viewer,
    )
    assert list_resp.status_code == 200, list_resp.text
    runs_list = list_resp.json()
    assert len(runs_list) == 2
    assert {r["id"] for r in runs_list} == {run_id, run_id_2}

    # 7. Get Run #1 detail -> verify persisted candidates & scientific invariants
    detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}",
        headers=headers_viewer,
    )
    assert detail_resp.status_code == 200, detail_resp.text
    detail: dict[str, Any] = detail_resp.json()
    assert detail["status"] == "SUCCEEDED"
    assert detail["esol_cv_r2"] is not None
    assert detail["esol_cv_r2"] > 0.75
    assert detail["model_version"]
    assert detail["excluded_smiles"] == [BHT_SMILES]
    assert detail["target_constraints"] == {"mw": [140.0, 400.0]}

    candidates: list[dict[str, Any]] = detail["candidates"]
    assert len(candidates) >= 1
    assert [c["rank"] for c in candidates] == list(range(1, len(candidates) + 1))

    solved_any = False
    for cand in candidates:
        assert cand["canonical_smiles"]
        assert INCHIKEY_RE.match(cand["inchikey"])
        _assert_airgapped_svg(cand["svg_markup"])
        assert cand["pains_alerts"] == []
        assert cand["descriptors"] is not None
        assert cand["descriptors"]["sa_score"] <= 6.0 + 1e-6

        if cand["tanimoto_to_seed"] is not None:
            assert min_tan - 1e-4 <= cand["tanimoto_to_seed"] <= max_tan + 1e-4

        assert "logS" in cand["predicted_properties"]
        iv = cand["predicted_properties"]["logS"]
        assert iv["y_low"] < iv["y_hat"] < iv["y_high"]
        assert iv["alpha"] == pytest.approx(0.10)

        assert cand["route_tree"] is not None
        if cand["is_solved"]:
            solved_any = True
            assert cand["synthesis_steps"] is not None and cand["synthesis_steps"] >= 0
            assert len(cand["precursors"]) >= 1

    assert solved_any, "Expected at least one candidate with a solved retrosynthesis route"
    assert detail["solved_count"] >= 1

    # 8. Export PDF (air-gapped Cyrillic TTF)
    pdf_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}/export?format=pdf",
        headers=headers_viewer,
    )
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
    assert len(pdf_resp.content) > 2000
    assert b"/FontDescriptor" in pdf_resp.content or b"FormSynthMolecule" in pdf_resp.content

    # 9. Export XLSX (2 sheets)
    xlsx_resp = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}/export?format=xlsx",
        headers=headers_viewer,
    )
    assert xlsx_resp.status_code == 200, xlsx_resp.text
    assert (
        xlsx_resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    wb = openpyxl.load_workbook(BytesIO(xlsx_resp.content))
    assert wb.sheetnames == list(MOLECULAR_XLSX_SHEETS)
    ws_cands = wb["1_Кандидаты_молекулы"]
    ws_routes = wb["2_Маршруты_синтеза"]
    assert ws_cands.max_row == 5 + len(candidates)
    assert ws_routes.max_row == 4 + len(candidates)
    assert ws_cands.cell(row=6, column=3).value == candidates[0]["canonical_smiles"]
    assert ws_routes.cell(row=5, column=3).value == candidates[0]["canonical_smiles"]

    # 10. Cross-tenant isolation: Tenant B receives 404 on list, detail, PDF & XLSX exports
    for path in (
        f"/api/v1/projects/{project_id}/molecules/design",
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}",
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}/export?format=pdf",
        f"/api/v1/projects/{project_id}/molecules/design/{run_id}/export?format=xlsx",
    ):
        cross_resp = await client.get(path, headers=headers_tenant_b)
        assert cross_resp.status_code == 404, f"Expected 404 for Tenant B on {path}"


def test_alembic_0004_molecular_design_offline_rls_sql(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Alembic offline PG16 SQL for 0004 enforces RLS, formsynth_app, and <=63-char names."""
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
            "0003_optimization_and_active_learning:0004_molecular_design",
            sql=True,
        )
    emitted_sql = capsys.readouterr().out

    assert "CREATE TABLE molecular_runs" in emitted_sql
    assert "CREATE TABLE molecular_candidates" in emitted_sql
    assert "fk_mol_candidates_run_id" in emitted_sql
    assert "uq_mol_candidates_run_rank" in emitted_sql
    assert "uq_mol_candidates_run_code" in emitted_sql
    assert "trg_molecular_runs_set_updated_at" in emitted_sql
    assert "ALTER TABLE molecular_runs ENABLE ROW LEVEL SECURITY;" in emitted_sql
    assert "ALTER TABLE molecular_runs FORCE ROW LEVEL SECURITY;" in emitted_sql
    assert "CREATE POLICY tenant_isolation_molecular_runs ON molecular_runs" in emitted_sql
    assert "ALTER TABLE molecular_candidates ENABLE ROW LEVEL SECURITY;" in emitted_sql
    assert "ALTER TABLE molecular_candidates FORCE ROW LEVEL SECURITY;" in emitted_sql
    assert (
        "CREATE POLICY tenant_isolation_molecular_candidates ON molecular_candidates"
        in emitted_sql
    )
    assert "TO formsynth_app" in emitted_sql

    # Verify every PG16 identifier (constraint, index, policy, trigger, table) is <= 63 chars
    ident_pattern = re.compile(
        r"(?:CONSTRAINT|INDEX|POLICY|TRIGGER|TABLE)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        re.IGNORECASE,
    )
    identifiers = ident_pattern.findall(emitted_sql)
    assert len(identifiers) >= 15
    too_long = [ident for ident in identifiers if len(ident) > 63]
    assert too_long == [], f"PostgreSQL 16 identifiers exceeding 63 chars: {too_long}"
