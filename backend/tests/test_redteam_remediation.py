"""Regression tests for Red-Team audit remediation (zero mocks, zero monkeypatch)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import openpyxl
import pytest
from httpx import ASGITransport, AsyncClient
from scripts.bootstrap_local_dev import (
    DEFAULT_DEMO_EMAIL,
    DEFAULT_TENANT_SLUG,
    bootstrap_local_dev,
)
from sqlalchemy import select

from app.api.schemas import (
    ConformalInterval,
    MolecularCandidateOut,
    MolecularDesignRunDetailOut,
    MoleculeDescriptors,
    OptimizationCandidateOut,
    OptimizationRunDetailOut,
    PredictionIntervalOut,
    RetrotestMetricOut,
    RetrotestRunDetailOut,
)
from app.api.v1.molecular_export import build_molecular_report_xlsx
from app.api.v1.passport_export import (
    PassportIngredientSpec,
    PassportTargetSpec,
    build_passport_xlsx,
)
from app.api.v1.retrotest_export import _transliterate_ascii, build_retrotest_xlsx
from app.core.config import Settings, get_settings
from app.core.security import verify_password
from app.db.models import Tenant, User
from app.db.rls import RLS_TABLES
from app.db.session import create_engine_and_sessionmaker, dispose_db, init_db
from app.main import create_app
from tests.conftest import SeededTestEnv, login_headers, temporary_env


def _build_two_sheet_xlsx() -> bytes:
    """Create a real multi-sheet XLSX workbook for preview + auto-create ingredient tests."""
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Сырые_замесы"
    ws1.append(["Служебный заголовок журнала"])
    ws1.append(["Код замеса", "Новый_Полимер_X", "Наполнитель_Y", "Прочность, МПа"])
    ws1.append(["B-01", 60.0, 40.0, 42.5])
    ws1.append(["B-02", 55.0, 45.0, 44.0])
    ws1.append(["B-03", 50.0, 50.0, 46.2])
    ws1.append(["B-04", 65.0, 35.0, 40.1])
    ws1.append(["B-05", 70.0, 30.0, 38.4])
    ws1.append(["B-06", 58.0, 42.0, 43.3])

    ws2 = wb.create_sheet(title="Лист_2")
    ws2.append(["Заголовок 0"])
    ws2.append(["Заголовок 1"])
    ws2.append(["Batch_ID", "Comp_A", "Comp_B", "Target_Z"])
    ws2.append(["S2-1", 75.0, 25.0, 12.3])
    ws2.append(["S2-2", 80.0, 20.0, 14.1])

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_rls_tables_and_colab_api_settings_and_translit() -> None:
    """Verify RLS_TABLES includes molecular tables, colab_api is valid, and translit has no '?'."""
    assert "molecular_runs" in RLS_TABLES
    assert "molecular_candidates" in RLS_TABLES

    cfg = Settings(compute_backend="colab_api")
    assert cfg.compute_backend == "colab_api"
    assert "http://localhost:5173" in cfg.cors_origins_list
    assert "http://127.0.0.1:5173" in cfg.cors_origins_list

    special = "Тест… 1200 ₽ • ≥10 ≤20 ±0.5 2×3 м² м³ 200°C"
    translit = _transliterate_ascii(special)
    assert "?" not in translit
    assert "..." in translit
    assert "RUB" in translit
    assert ">=" in translit
    assert "<=" in translit


@pytest.mark.asyncio
async def test_etl_preview_and_auto_create_ingredient_and_actual_engine(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify live preview endpoint, auto-creation of unmapped ingredients, and actual_engine."""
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
        json={"name": "RedTeam ETL + ML Check", "vertical": "petrochem_specialties"},
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id = proj_resp.json()["id"]

    xlsx_bytes = _build_two_sheet_xlsx()
    upload_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads",
        headers=headers,
        files={
            "file": (
                "multi_sheet_log.xlsx",
                xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_resp.status_code == 201, upload_resp.text
    upload_data = upload_resp.json()
    upload_id = upload_data["upload_id"]
    assert set(upload_data["sheets"]) == {"Сырые_замесы", "Лист_2"}

    # Live preview switching to sheet 2 with explicit header_row_index=2
    preview_s2 = await client.get(
        f"/api/v1/projects/{project_id}/uploads/{upload_id}/preview",
        headers=headers,
        params={"sheet_name": "Лист_2", "header_row_index": 2},
    )
    assert preview_s2.status_code == 200, preview_s2.text
    s2_data = preview_s2.json()
    assert s2_data["selected_sheet"] == "Лист_2"
    assert s2_data["detected_header_row"] == 2
    assert s2_data["columns"] == ["Batch_ID", "Comp_A", "Comp_B", "Target_Z"]
    assert len(s2_data["preview_rows"]) == 2

    # Switch back to sheet 1 with header_row_index=1
    preview_s1 = await client.get(
        f"/api/v1/projects/{project_id}/uploads/{upload_id}/preview",
        headers=headers,
        params={"sheet_name": "Сырые_замесы", "header_row_index": 1},
    )
    assert preview_s1.status_code == 200, preview_s1.text
    assert preview_s1.json()["columns"] == [
        "Код замеса",
        "Новый_Полимер_X",
        "Наполнитель_Y",
        "Прочность, МПа",
    ]

    # Commit with role="ingredient" and canonical_ingredient_id=None -> MUST auto-create!
    commit_resp = await client.post(
        f"/api/v1/projects/{project_id}/uploads/{upload_id}/commit",
        headers=headers,
        json={
            "sheet_name": "Сырые_замесы",
            "header_row_index": 1,
            "import_detected_targets": False,
            "column_mapping": [
                {"column_name": "Код замеса", "role": "batch_code"},
                {
                    "column_name": "Новый_Полимер_X",
                    "role": "ingredient",
                    "canonical_ingredient_id": None,
                },
                {
                    "column_name": "Наполнитель_Y",
                    "role": "ingredient",
                    "canonical_ingredient_id": None,
                },
                {"column_name": "Прочность, МПа", "role": "target_property"},
            ],
        },
    )
    assert commit_resp.status_code == 202, commit_resp.text
    # Eager mode must return SUCCEEDED immediately (not stale PENDING)
    assert commit_resp.json()["status"] == "SUCCEEDED"

    # Verify both ingredients were auto-created with default bounds 0..100 and default 100 RUB/kg
    ings_resp = await client.get(
        f"/api/v1/projects/{project_id}/ingredients",
        headers=headers,
    )
    assert ings_resp.status_code == 200
    ings = ings_resp.json()
    assert len(ings) == 2
    by_name = {item["canonical_name"]: item for item in ings}
    assert "Новый_Полимер_X" in by_name
    assert "Наполнитель_Y" in by_name
    assert by_name["Новый_Полимер_X"]["min_pct"] == 0.0
    assert by_name["Новый_Полимер_X"]["max_pct"] == 100.0
    assert by_name["Новый_Полимер_X"]["price_rub_per_kg"] == 100.0

    # Verify all 6 batches preserved both ingredients (zero silent loss!)
    batches_resp = await client.get(f"/api/v1/projects/{project_id}/batches", headers=headers)
    assert batches_resp.status_code == 200
    batches_data = batches_resp.json()
    assert batches_data["total"] == 6
    for batch in batches_data["items"]:
        assert len(batch["ingredients"]) == 2
        assert batch["mass_sum_pct"] == pytest.approx(100.0, abs=1e-3)

    # Verify SynonymAuditLog recorded auto-created ingredients
    summary_resp = await client.get(f"/api/v1/projects/{project_id}/etl-summary", headers=headers)
    assert summary_resp.status_code == 200
    audit_raw_names = {row["raw_name"] for row in summary_resp.json()["synonym_audit"]}
    assert {"Новый_Полимер_X", "Наполнитель_Y"}.issubset(audit_raw_names)

    # Target spec is now auto-created by ETL commit; refine its min_limit via PATCH
    targets_resp = await client.get(f"/api/v1/projects/{project_id}/targets", headers=headers)
    assert targets_resp.status_code == 200
    auto_targets = targets_resp.json()
    strength_target = next(t for t in auto_targets if t["property_name"] == "Прочность, МПа")
    tgt_resp = await client.patch(
        f"/api/v1/projects/{project_id}/targets/{strength_target['id']}",
        headers=headers,
        json={"unit": "МПа", "min_limit": 38.0, "direction": "maximize"},
    )
    assert tgt_resp.status_code == 200, tgt_resp.text

    # Retrotest -> verify actual_engine propagated
    rt_start = await client.post(
        f"/api/v1/projects/{project_id}/retrotest",
        headers=headers,
        json={"mode": "kfold", "n_splits": 3, "alpha": 0.10},
    )
    assert rt_start.status_code == 202, rt_start.text
    rt_id = rt_start.json()["run_id"]
    rt_detail = await client.get(
        f"/api/v1/projects/{project_id}/retrotest/{rt_id}",
        headers=headers,
    )
    assert rt_detail.status_code == 200
    assert rt_detail.json()["actual_engine"] == "catboost_et_hgb_cpu"

    rt_list = await client.get(f"/api/v1/projects/{project_id}/retrotest", headers=headers)
    assert rt_list.status_code == 200
    assert rt_list.json()[0]["actual_engine"] == "catboost_et_hgb_cpu"

    # Optimization -> verify actual_engine propagated
    opt_start = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers,
        json={"n_candidates": 5, "alpha": 0.10},
    )
    assert opt_start.status_code == 202, opt_start.text
    opt_id = opt_start.json()["run_id"]
    opt_detail = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{opt_id}",
        headers=headers,
    )
    assert opt_detail.status_code == 200
    assert opt_detail.json()["actual_engine"] == "catboost_pareto_cpu"

    opt_list = await client.get(f"/api/v1/projects/{project_id}/optimizations", headers=headers)
    assert opt_list.status_code == 200
    assert opt_list.json()[0]["actual_engine"] == "catboost_pareto_cpu"

    # Molecular design -> verify actual_engine propagated
    mol_start = await client.post(
        f"/api/v1/projects/{project_id}/molecules/design",
        headers=headers,
        json={
            "seed_smiles": ["CC(=O)Oc1ccccc1C(=O)O"],
            "n_candidates": 3,
            "target_constraints": {},
            "excluded_smiles": [],
            "apply_pains_filter": True,
            "apply_brenk_filter": False,
            "min_tanimoto": 0.10,
            "max_tanimoto": 0.99,
            "novelty_tanimoto_threshold": 0.95,
            "max_sa_score": 8.0,
            "alpha": 0.10,
        },
    )
    assert mol_start.status_code == 202, mol_start.text
    assert mol_start.json()["run"]["actual_engine"] == "rdkit_brics_esol_catboost_cpu"
    mol_id = mol_start.json()["run"]["id"]

    mol_detail = await client.get(
        f"/api/v1/projects/{project_id}/molecules/design/{mol_id}",
        headers=headers,
    )
    assert mol_detail.status_code == 200
    assert mol_detail.json()["actual_engine"] == "rdkit_brics_esol_catboost_cpu"


@pytest.mark.asyncio
async def test_ingredients_targets_and_group_constraints_integrity(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify 409 on duplicate code/target updates and 422 on empty/foreign group constraints."""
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

    proj_a = (
        await client.post(
            "/api/v1/projects",
            headers=headers_a,
            json={"name": "Integrity A", "vertical": "petrochem_specialties"},
        )
    ).json()["id"]
    proj_b = (
        await client.post(
            "/api/v1/projects",
            headers=headers_b,
            json={"name": "Integrity B", "vertical": "petrochem_specialties"},
        )
    ).json()["id"]

    ing1 = (
        await client.post(
            f"/api/v1/projects/{proj_a}/ingredients",
            headers=headers_a,
            json={
                "canonical_code": "POLY_A",
                "canonical_name": "Polymer A",
                "price_rub_per_kg": 150.0,
                "min_pct": 0.0,
                "max_pct": 100.0,
            },
        )
    ).json()["id"]
    ing2 = (
        await client.post(
            f"/api/v1/projects/{proj_a}/ingredients",
            headers=headers_a,
            json={
                "canonical_code": "POLY_B",
                "canonical_name": "Polymer B",
                "price_rub_per_kg": 180.0,
                "min_pct": 0.0,
                "max_pct": 100.0,
            },
        )
    ).json()["id"]
    foreign_ing = (
        await client.post(
            f"/api/v1/projects/{proj_b}/ingredients",
            headers=headers_b,
            json={
                "canonical_code": "FOREIGN_X",
                "canonical_name": "Foreign X",
                "price_rub_per_kg": 100.0,
                "min_pct": 0.0,
                "max_pct": 100.0,
            },
        )
    ).json()["id"]

    # Updating ing2 to duplicate canonical_code "POLY_A" -> 409 Conflict
    dup_ing = await client.patch(
        f"/api/v1/projects/{proj_a}/ingredients/{ing2}",
        headers=headers_a,
        json={"canonical_code": "POLY_A"},
    )
    assert dup_ing.status_code == 409, dup_ing.text

    # Updating target2 to duplicate property_name -> 409 Conflict
    t1 = (
        await client.post(
            f"/api/v1/projects/{proj_a}/targets",
            headers=headers_a,
            json={"property_name": "Tensile", "direction": "maximize"},
        )
    ).json()["id"]
    t2 = (
        await client.post(
            f"/api/v1/projects/{proj_a}/targets",
            headers=headers_a,
            json={"property_name": "Impact", "direction": "maximize"},
        )
    ).json()["id"]
    assert t1 != t2

    dup_tgt = await client.patch(
        f"/api/v1/projects/{proj_a}/targets/{t2}",
        headers=headers_a,
        json={"property_name": "Tensile"},
    )
    assert dup_tgt.status_code == 409, dup_tgt.text

    # Empty group constraint -> 422
    empty_grp = await client.post(
        f"/api/v1/projects/{proj_a}/constraints/groups",
        headers=headers_a,
        json={
            "name": "Empty group",
            "category": None,
            "ingredient_ids": [],
            "min_sum_pct": 0.0,
            "max_sum_pct": 50.0,
        },
    )
    assert empty_grp.status_code == 422, empty_grp.text

    # Foreign/missing ingredient_id in group constraint -> 422
    foreign_grp = await client.post(
        f"/api/v1/projects/{proj_a}/constraints/groups",
        headers=headers_a,
        json={
            "name": "Foreign group",
            "ingredient_ids": [ing1, foreign_ing],
            "min_sum_pct": 0.0,
            "max_sum_pct": 50.0,
        },
    )
    assert foreign_grp.status_code == 422, foreign_grp.text


def test_xlsx_formula_injection_neutralized_while_live_formulas_active() -> None:
    """Verify dangerous project names are neutralized with leading ' while =SUM remains active."""
    malicious_name = "=CMD|' /C calc'!A0"
    now = datetime.now(UTC)

    # 1. Retrotest XLSX
    rt_detail = RetrotestRunDetailOut(
        id=uuid4(),
        project_id=uuid4(),
        job_id=None,
        mode="kfold",
        alpha=0.10,
        n_splits=5,
        compute_backend="local_cpu",
        actual_engine="catboost_et_hgb_cpu",
        model_version="local-cpu-catboost-et-hgb-mapie-v1",
        status="SUCCEEDED",
        n_batches_used=10,
        n_excluded_batches=0,
        target_names=["+PROP_X"],
        metrics=[
            RetrotestMetricOut(
                property_name="+PROP_X",
                r2=0.85,
                mae=1.2,
                rmse=1.5,
                picp=0.90,
                baseline_r2=0.60,
                baseline_mae=2.5,
                n_evaluated=10,
            )
        ],
        error_message=None,
        created_at=now,
        updated_at=now,
        feature_names=["ing:A"],
        ood_summary=None,
        predictions={},
        top_errors={},
    )
    rt_wb = openpyxl.load_workbook(BytesIO(build_retrotest_xlsx(malicious_name, rt_detail)))
    ws_rt = rt_wb["Метрики_ретротеста"]
    assert ws_rt["B3"].value == f"'{malicious_name}"

    # 2. Candidate Passport XLSX (must neutralize malicious_name AND preserve live =SUM & cost!)
    opt_detail = OptimizationRunDetailOut(
        id=uuid4(),
        project_id=uuid4(),
        job_id=None,
        retrotest_run_id=None,
        parent_run_id=None,
        iteration_number=1,
        baseline_batch_id=None,
        baseline_cost_per_ton_rub=150000.0,
        n_candidates=1,
        alpha=0.10,
        compute_backend="local_cpu",
        actual_engine="catboost_pareto_cpu",
        model_version="local-cpu-catboost-et-hgb-mapie-pareto-v1",
        status="SUCCEEDED",
        n_training_samples=10,
        candidate_count=1,
        feedback_count=0,
        error_message=None,
        created_at=now,
        updated_at=now,
        warnings=[],
        pareto_points=[],
        retrotest_metrics=[],
        primary_property_name="Impact",
        candidates=[
            OptimizationCandidateOut(
                id=uuid4(),
                rank=1,
                candidate_code="FS-2026-001",
                ingredient_shares={"ING_A": 60.0, "ING_B": 40.0},
                mass_sum_pct=100.0,
                process_params={},
                predictions={
                    "Impact": PredictionIntervalOut(y_hat=25.0, y_low=22.0, y_high=28.0, alpha=0.10)
                },
                compliance={"Impact": "PASS"},
                cost_per_ton_rub=120000.0,
                savings_rub_per_ton=30000.0,
                savings_pct=20.0,
                ood_status="IN_DOMAIN",
                ood_distance=0.5,
                feedback_batch_id=None,
            )
        ],
    )
    passport_wb = openpyxl.load_workbook(
        BytesIO(
            build_passport_xlsx(
                project_name=malicious_name,
                vertical="petrochem_specialties",
                detail=opt_detail,
                ingredients=[
                    PassportIngredientSpec("ING_A", "=BAD_ING", None, 100.0, 0.0, 100.0, False),
                    PassportIngredientSpec("ING_B", "Normal B", None, 150.0, 0.0, 100.0, False),
                ],
                targets=[PassportTargetSpec("Impact", "kJ/m2", 20.0, None, "maximize", False)],
            )
        )
    )
    ws_metrics = passport_wb["3_Метрики_модели"]
    assert ws_metrics["B3"].value == f"'{malicious_name}"

    ws_passport = passport_wb["1_Паспорт_кандидатов"]
    # Column E (5) is "Сумма долей, %" =SUM(C4:D4)
    sum_cell_val = ws_passport.cell(row=4, column=5).value
    assert isinstance(sum_cell_val, str) and sum_cell_val.startswith("=SUM(")
    # Column J (10) is "Себестоимость, ₽/т" live formula
    cost_cell_val = ws_passport.cell(row=4, column=10).value
    assert isinstance(cost_cell_val, str) and cost_cell_val.startswith("=(")

    # 3. Molecular Design XLSX
    mol_detail = MolecularDesignRunDetailOut(
        id=uuid4(),
        project_id=uuid4(),
        job_id=None,
        status="SUCCEEDED",
        compute_backend="local_cpu",
        actual_engine="rdkit_brics_esol_catboost_cpu",
        model_version="local-cpu-rdkit-brics-esol-catboost-mapie-v1",
        seed_smiles=["CCO"],
        n_candidates=1,
        candidate_count=1,
        solved_count=1,
        apply_pains_filter=True,
        apply_brenk_filter=False,
        min_tanimoto=0.2,
        max_tanimoto=0.9,
        novelty_tanimoto_threshold=0.85,
        max_sa_score=6.0,
        esol_cv_r2=0.82,
        error_message=None,
        created_at=now,
        updated_at=now,
        excluded_smiles=[],
        target_constraints={},
        warnings=[],
        candidates=[
            MolecularCandidateOut(
                id=uuid4(),
                run_id=uuid4(),
                rank=1,
                candidate_code="@MOL-001",
                canonical_smiles="CCO",
                inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                svg_markup="<svg></svg>",
                descriptors=MoleculeDescriptors(
                    mw=46.07,
                    logp=-0.01,
                    tpsa=20.23,
                    hbd=1,
                    hba=1,
                    rotatable_bonds=0,
                    qed=0.41,
                    sa_score=1.2,
                ),
                predicted_properties={
                    "logS": ConformalInterval(y_hat=0.1, y_low=-0.2, y_high=0.4, alpha=0.10)
                },
                pains_alerts=[],
                brenk_alerts=[],
                tanimoto_to_seed=0.8,
                max_tanimoto_excluded=None,
                novelty_passed=True,
                is_solved=True,
                synthesis_steps=1,
                precursors=["CCO"],
                route_tree=None,
                composite_score=0.9,
                created_at=now,
            )
        ],
    )
    mol_wb = openpyxl.load_workbook(
        BytesIO(
            build_molecular_report_xlsx(
                project_name=malicious_name,
                vertical="pharma_biotech",
                detail=mol_detail,
            )
        )
    )
    ws_mol = mol_wb["1_Кандидаты_молекулы"]
    assert ws_mol.cell(row=6, column=2).value == "'@MOL-001"


@pytest.mark.asyncio
async def test_bootstrap_local_dev_isolated_sqlite(tmp_path: Path) -> None:
    """Verify bootstrap_local_dev initializes isolated SQLite DB and working admin login."""
    local_dir = tmp_path / ".local_dev"
    result = await bootstrap_local_dev(base_dir=local_dir)

    assert result.db_path.is_file()
    assert result.storage_dir.is_dir()
    assert result.credentials_path.is_file()
    assert result.email == DEFAULT_DEMO_EMAIL
    assert result.tenant_slug == DEFAULT_TENANT_SLUG

    creds = json.loads(result.credentials_path.read_text(encoding="utf-8"))
    assert creds["email"] == DEFAULT_DEMO_EMAIL
    assert len(creds["password"]) >= 16
    assert len(creds["jwt_secret_key"]) >= 32

    engine, session_factory = create_engine_and_sessionmaker(result.database_url)
    try:
        async with session_factory() as session:
            tenant = (
                await session.execute(select(Tenant).where(Tenant.slug == DEFAULT_TENANT_SLUG))
            ).scalar_one()
            user = (
                await session.execute(
                    select(User).where(
                        User.tenant_id == tenant.id,
                        User.email == DEFAULT_DEMO_EMAIL,
                    )
                )
            ).scalar_one()
            assert user.role == "admin"
            assert user.is_active is True
            assert verify_password(creds["password"], user.password_hash)
    finally:
        await engine.dispose()

    # Verify real FastAPI login works against the bootstrapped SQLite DB
    with temporary_env(
        {
            "DATABASE_URL": result.database_url,
            "STORAGE_DIR": str(result.storage_dir),
            "JWT_SECRET_KEY": creds["jwt_secret_key"],
            "COMPUTE_BACKEND": "local_cpu",
            "CELERY_TASK_ALWAYS_EAGER": "true",
        }
    ):
        get_settings.cache_clear()
        await dispose_db()
        init_db(result.database_url)
        app = create_app()
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                resp = await client.post(
                    "/api/v1/auth/login",
                    json={
                        "email": DEFAULT_DEMO_EMAIL,
                        "password": creds["password"],
                        "tenant_slug": DEFAULT_TENANT_SLUG,
                    },
                )
                assert resp.status_code == 200, resp.text
                assert resp.json()["user"]["role"] == "admin"
        finally:
            await dispose_db()
            get_settings.cache_clear()
