"""Real PostgreSQL 16 Row-Level Security (RLS) multi-tenant physical isolation tests."""

from __future__ import annotations

import os
import secrets
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select, text

from alembic import command
from app.core.config import get_settings
from app.core.security import hash_password
from app.db.models import (
    EtlUpload,
    ExperimentBatch,
    Ingredient,
    MolecularCandidate,
    MolecularRun,
    OptimizationCandidate,
    OptimizationRun,
    Project,
    RetrotestRun,
    Tenant,
    User,
)
from app.db.rls import set_tenant_context
from app.db.session import create_engine_and_sessionmaker, dispose_db, init_db
from app.main import create_app
from tests.conftest import temporary_env


def _run_alembic_upgrade(migration_db_url: str) -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    prev = os.environ.get("MIGRATION_DATABASE_URL")
    os.environ["MIGRATION_DATABASE_URL"] = migration_db_url
    try:
        command.upgrade(alembic_cfg, "head")
    finally:
        if prev is None:
            os.environ.pop("MIGRATION_DATABASE_URL", None)
        else:
            os.environ["MIGRATION_DATABASE_URL"] = prev


@pytest.mark.asyncio
async def test_postgresql16_rls_physical_tenant_isolation(
    tmp_path: Path,
) -> None:
    """Verify PG16 RLS physically returns 0 Tenant B rows when querying as Tenant A or unset."""
    test_db_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not test_db_url:
        pytest.skip("PG16 TEST_DATABASE_URL not set")

    migration_db_url = (
        os.environ.get("TEST_MIGRATION_DATABASE_URL", "").strip()
        or os.environ.get("MIGRATION_DATABASE_URL", "").strip()
    )
    if migration_db_url:
        _run_alembic_upgrade(migration_db_url)

    app_engine, app_session_factory = create_engine_and_sessionmaker(test_db_url)

    # 1. Confirm runtime connection is a non-superuser role with NOBYPASSRLS (formsynth_app)
    async with app_session_factory() as check_session:
        role_row = (
            await check_session.execute(
                text(
                    "SELECT current_user, rolsuper, rolbypassrls "
                    "FROM pg_roles WHERE rolname = current_user"
                )
            )
        ).mappings().one()
        assert role_row["rolsuper"] is False, "Runtime DB role must NOT be a superuser"
        assert role_row["rolbypassrls"] is False, "Runtime DB role must have NOBYPASSRLS"

    # 2. Seed Tenant A & Tenant B data (via migrator if available, else via tenant-scoped inserts)
    run_suffix = secrets.token_hex(4)
    tenant_a_id = uuid4()
    tenant_b_id = uuid4()
    proj_a_id = uuid4()
    proj_b_id = uuid4()
    ing_a_id = uuid4()
    ing_b_id = uuid4()
    upload_a_id = uuid4()
    upload_b_id = uuid4()
    batch_a_id = uuid4()
    batch_b_id = uuid4()
    run_a_id = uuid4()
    run_b_id = uuid4()
    opt_run_a_id = uuid4()
    opt_run_b_id = uuid4()
    cand_a_id = uuid4()
    cand_b_id = uuid4()
    mol_run_a_id = uuid4()
    mol_run_b_id = uuid4()
    mol_cand_a_id = uuid4()
    mol_cand_b_id = uuid4()

    password = f"RlsTest-{secrets.token_hex(6)}!"
    pw_hash = hash_password(password)
    email_a = f"rls_a_{run_suffix}@tenant-a.local"
    email_b = f"rls_b_{run_suffix}@tenant-b.local"
    slug_a = f"rls-tenant-a-{run_suffix}"
    slug_b = f"rls-tenant-b-{run_suffix}"

    seed_url = migration_db_url or test_db_url
    seed_engine, seed_session_factory = create_engine_and_sessionmaker(seed_url)

    try:
        for (
            tid,
            slug,
            name,
            email,
            pid,
            iid,
            uid,
            bid,
            rid,
            orid,
            cid,
            mrid,
            mcid,
            code,
        ) in (
            (
                tenant_a_id,
                slug_a,
                "RLS Tenant A",
                email_a,
                proj_a_id,
                ing_a_id,
                upload_a_id,
                batch_a_id,
                run_a_id,
                opt_run_a_id,
                cand_a_id,
                mol_run_a_id,
                mol_cand_a_id,
                "A-001",
            ),
            (
                tenant_b_id,
                slug_b,
                "RLS Tenant B",
                email_b,
                proj_b_id,
                ing_b_id,
                upload_b_id,
                batch_b_id,
                run_b_id,
                opt_run_b_id,
                cand_b_id,
                mol_run_b_id,
                mol_cand_b_id,
                "B-001",
            ),
        ):
            async with seed_session_factory() as s:
                await set_tenant_context(s, tid)
                s.add(Tenant(id=tid, name=name, slug=slug, plan="enterprise"))
                await s.flush()
                user = User(
                    tenant_id=tid,
                    email=email,
                    full_name=name,
                    role="technologist",
                    password_hash=pw_hash,
                    is_active=True,
                )
                s.add(user)
                await s.flush()
                s.add(
                    Project(
                        id=pid,
                        tenant_id=tid,
                        name=f"Project {slug}",
                        vertical="petrochem_specialties",
                        created_by=user.id,
                    )
                )
                await s.flush()
                s.add(
                    Ingredient(
                        id=iid,
                        tenant_id=tid,
                        project_id=pid,
                        canonical_code=f"ING_{code}",
                        canonical_name=f"Material {code}",
                        price_rub_per_kg=Decimal("100.00"),
                        min_pct=Decimal("0.000"),
                        max_pct=Decimal("100.000"),
                    )
                )
                s.add(
                    EtlUpload(
                        id=uid,
                        tenant_id=tid,
                        project_id=pid,
                        filename=f"{code}.xlsx",
                        file_format="xlsx",
                        storage_path=f"{tid}/{pid}/{code}.xlsx",
                        status="COMPLETED",
                        uploaded_by=user.id,
                    )
                )
                await s.flush()
                s.add(
                    ExperimentBatch(
                        id=bid,
                        tenant_id=tid,
                        project_id=pid,
                        upload_id=uid,
                        batch_code=code,
                        mass_sum_pct=Decimal("100.0000"),
                    )
                )
                s.add(
                    RetrotestRun(
                        id=rid,
                        tenant_id=tid,
                        project_id=pid,
                        mode="kfold",
                        alpha=0.10,
                        n_splits=5,
                        compute_backend="local_cpu",
                        status="SUCCEEDED",
                        n_batches_used=10,
                        n_excluded_batches=0,
                        created_by=user.id,
                    )
                )
                await s.flush()
                s.add(
                    OptimizationRun(
                        id=orid,
                        tenant_id=tid,
                        project_id=pid,
                        retrotest_run_id=rid,
                        iteration_number=1,
                        n_candidates=8,
                        alpha=0.10,
                        compute_backend="local_cpu",
                        status="SUCCEEDED",
                        n_training_samples=10,
                        created_by=user.id,
                    )
                )
                await s.flush()
                s.add(
                    OptimizationCandidate(
                        id=cid,
                        tenant_id=tid,
                        project_id=pid,
                        run_id=orid,
                        rank=1,
                        candidate_code=f"FS-{code}",
                        ingredient_shares_json={f"ING_{code}": 100.0},
                        mass_sum_pct=100.0,
                        process_params_json={},
                        predictions_json={},
                        compliance_json={},
                        cost_per_ton_rub=100000.0,
                        ood_status="IN_DOMAIN",
                        ood_distance=0.5,
                    )
                )
                s.add(
                    MolecularRun(
                        id=mrid,
                        tenant_id=tid,
                        project_id=pid,
                        created_by=user.id,
                        seed_smiles_json=["CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
                        excluded_smiles_json=[],
                        n_candidates=5,
                        apply_pains_filter=True,
                        apply_brenk_filter=False,
                        min_tanimoto=0.20,
                        max_tanimoto=0.90,
                        novelty_tanimoto_threshold=0.85,
                        max_sa_score=6.0,
                        alpha=0.10,
                        target_constraints_json={},
                        compute_backend="local_cpu",
                        status="SUCCEEDED",
                    )
                )
                await s.flush()
                s.add(
                    MolecularCandidate(
                        id=mcid,
                        tenant_id=tid,
                        project_id=pid,
                        run_id=mrid,
                        rank=1,
                        candidate_code=f"MOL-{code}",
                        canonical_smiles="CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                        inchikey="HEFNNWSXXWATRW-UHFFFAOYSA-N",
                        svg_markup="<svg></svg>",
                        descriptors_json=None,
                        predicted_properties_json={},
                        pains_alerts_json=[],
                        brenk_alerts_json=[],
                        novelty_passed=True,
                        is_solved=True,
                        synthesis_steps=1,
                        precursors_json=["CCO"],
                        route_tree_json=None,
                        composite_score=0.85,
                    )
                )
                await s.commit()

        # 3. Unset app.current_tenant_id MUST physically return 0 rows on every business table
        async with app_session_factory() as unset_sess:
            for model_cls in (
                Project,
                Ingredient,
                EtlUpload,
                ExperimentBatch,
                RetrotestRun,
                OptimizationRun,
                OptimizationCandidate,
                MolecularRun,
                MolecularCandidate,
            ):
                rows = list((await unset_sess.execute(select(model_cls))).scalars())
                assert len(rows) == 0, f"Unset tenant context leaked rows from {model_cls.__name__}"

        # 4. Raw queries (NO WHERE tenant_id!) as Tenant A MUST return 0 Tenant B rows
        async with app_session_factory() as sess_a:
            await set_tenant_context(sess_a, tenant_a_id)
            proj_ids = {p.id for p in (await sess_a.execute(select(Project))).scalars()}
            ing_ids = {i.id for i in (await sess_a.execute(select(Ingredient))).scalars()}
            upload_ids = {u.id for u in (await sess_a.execute(select(EtlUpload))).scalars()}
            batch_ids = {b.id for b in (await sess_a.execute(select(ExperimentBatch))).scalars()}
            run_ids = {r.id for r in (await sess_a.execute(select(RetrotestRun))).scalars()}
            opt_run_ids = {o.id for o in (await sess_a.execute(select(OptimizationRun))).scalars()}
            cand_ids = {
                c.id for c in (await sess_a.execute(select(OptimizationCandidate))).scalars()
            }
            mol_run_ids = {m.id for m in (await sess_a.execute(select(MolecularRun))).scalars()}
            mol_cand_ids = {
                mc.id for mc in (await sess_a.execute(select(MolecularCandidate))).scalars()
            }

            assert proj_a_id in proj_ids and proj_b_id not in proj_ids
            assert ing_a_id in ing_ids and ing_b_id not in ing_ids
            assert upload_a_id in upload_ids and upload_b_id not in upload_ids
            assert batch_a_id in batch_ids and batch_b_id not in batch_ids
            assert run_a_id in run_ids and run_b_id not in run_ids
            assert opt_run_a_id in opt_run_ids and opt_run_b_id not in opt_run_ids
            assert cand_a_id in cand_ids and cand_b_id not in cand_ids
            assert mol_run_a_id in mol_run_ids and mol_run_b_id not in mol_run_ids
            assert mol_cand_a_id in mol_cand_ids and mol_cand_b_id not in mol_cand_ids

        # 5. FastAPI HTTP requests with Tenant A JWT via PG16 auth_lookup_user()
        with temporary_env(
            {
                "DATABASE_URL": test_db_url,
                "STORAGE_DIR": str(tmp_path / "uploads"),
                "JWT_SECRET_KEY": secrets.token_urlsafe(48),
                "CELERY_TASK_ALWAYS_EAGER": "true",
            }
        ):
            get_settings.cache_clear()
            await dispose_db()
            init_db(test_db_url)

            app = create_app()
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                login_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": email_a, "password": password, "tenant_slug": slug_a},
                )
                assert login_resp.status_code == 200, login_resp.text
                headers_a = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

                proj_list_resp = await client.get("/api/v1/projects", headers=headers_a)
                assert proj_list_resp.status_code == 200
                returned_ids = {item["id"] for item in proj_list_resp.json()}
                assert str(proj_a_id) in returned_ids
                assert str(proj_b_id) not in returned_ids

                cross_resp = await client.get(f"/api/v1/projects/{proj_b_id}", headers=headers_a)
                assert cross_resp.status_code == 404

                cross_batches = await client.get(
                    f"/api/v1/projects/{proj_b_id}/batches",
                    headers=headers_a,
                )
                assert cross_batches.status_code == 404

                cross_retro = await client.get(
                    f"/api/v1/projects/{proj_b_id}/retrotest/{run_b_id}",
                    headers=headers_a,
                )
                assert cross_retro.status_code == 404

                cross_opt = await client.get(
                    f"/api/v1/projects/{proj_b_id}/optimizations/{opt_run_b_id}",
                    headers=headers_a,
                )
                assert cross_opt.status_code == 404

                cross_mol = await client.get(
                    f"/api/v1/projects/{proj_b_id}/molecules/design/{mol_run_b_id}",
                    headers=headers_a,
                )
                assert cross_mol.status_code == 404
    finally:
        # Clean up seeded test tenants
        for tid in (tenant_a_id, tenant_b_id):
            async with seed_session_factory() as cleanup_sess:
                await set_tenant_context(cleanup_sess, tid)
                await cleanup_sess.execute(delete(Tenant).where(Tenant.id == tid))
                await cleanup_sess.commit()
        await dispose_db()
        await app_engine.dispose()
        await seed_engine.dispose()
        get_settings.cache_clear()
