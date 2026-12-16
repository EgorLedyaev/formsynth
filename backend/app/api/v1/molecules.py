"""Molecular Design Engine (Stage 4 / Core 2) validation, generation, and export routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal, cast
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status
from ml_core.molecules.cheminformatics import parse_and_canonicalize, validate_molecule
from ml_core.molecules.custom_qsar import (
    CustomMolecularQsarPredictor,
    list_project_custom_qsar_models,
    predict_project_custom_qsar,
)
from ml_core.molecules.retrosynthesis import estimate_precursor_cost_rub_per_kg
from ml_core.molecules.solubility_model import get_esol_predictor
from ml_core.schemas.molecules import MoleculeGenerateRequest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    ComputeBackendMode,
    ConformalInterval,
    CustomQsarModelOut,
    CustomQsarPredictionOut,
    EsolOodStatus,
    JobStatus,
    MolecularCandidateOut,
    MolecularDesignRunCreateRequest,
    MolecularDesignRunDetailOut,
    MolecularDesignRunSummaryOut,
    MolecularDesignStartResponse,
    MoleculeDescriptors,
    MoleculeValidateApiRequest,
    MoleculeValidateRequest,
    MoleculeValidateResponse,
    RetrosynthesisNode,
)
from app.api.v1.molecular_export import (
    build_molecular_report_pdf,
    build_molecular_report_xlsx,
)
from app.core.config import get_settings
from app.db.models import BackgroundJob, MolecularCandidate, MolecularRun, Project
from app.db.rls import set_tenant_context
from app.workers.dispatch import dispatch_celery_task
from app.workers.ml_tasks import run_molecular_design_task

router = APIRouter(tags=["molecules"])
_MAX_QSAR_CSV_BYTES = 15 * 1024 * 1024


async def _ensure_project(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
) -> Project:
    project = (
        await session.execute(
            select(Project).where(Project.id == project_id, Project.tenant_id == tenant_id)
        )
    ).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


async def _get_molecular_run_or_404(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    run_id: UUID,
) -> MolecularRun:
    run = (
        await session.execute(
            select(MolecularRun)
            .options(selectinload(MolecularRun.candidates))
            .where(
                MolecularRun.id == run_id,
                MolecularRun.project_id == project_id,
                MolecularRun.tenant_id == tenant_id,
            )
        )
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Molecular design run not found.",
        )
    return run


def _serialize_candidate(cand: MolecularCandidate) -> MolecularCandidateOut:
    descriptors = (
        MoleculeDescriptors.model_validate(cand.descriptors_json)
        if isinstance(cand.descriptors_json, dict)
        else None
    )

    predicted_properties: dict[str, ConformalInterval] = {}
    custom_qsar_predictions: dict[str, CustomQsarPredictionOut] = {}
    max_tanimoto_esol: float | None = None
    esol_ood_status: EsolOodStatus | None = None
    precursor_cost_rub_per_kg: float | None = None
    raw_preds = (
        cand.predicted_properties_json if isinstance(cand.predicted_properties_json, dict) else {}
    )
    for prop_name, iv_raw in raw_preds.items():
        if prop_name == "_esol_ood" and isinstance(iv_raw, dict):
            raw_tan = iv_raw.get("max_tanimoto_esol")
            if raw_tan is not None:
                max_tanimoto_esol = float(raw_tan)
            raw_st = iv_raw.get("esol_ood_status")
            if raw_st in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
                esol_ood_status = cast(EsolOodStatus, str(raw_st))
            raw_cost = iv_raw.get("precursor_cost_rub_per_kg")
            if raw_cost is not None:
                precursor_cost_rub_per_kg = float(raw_cost)
            continue
        if prop_name == "_custom_qsar" and isinstance(iv_raw, dict):
            for c_prop, c_data in iv_raw.items():
                if isinstance(c_data, dict):
                    custom_qsar_predictions[str(c_prop)] = CustomQsarPredictionOut.model_validate(
                        c_data
                    )
            continue
        if isinstance(iv_raw, dict):
            predicted_properties[str(prop_name)] = ConformalInterval.model_validate(iv_raw)

    precursors_list = [str(p) for p in (cand.precursors_json or [])]
    if precursor_cost_rub_per_kg is None and bool(cand.is_solved) and precursors_list:
        precursor_cost_rub_per_kg = estimate_precursor_cost_rub_per_kg(precursors_list)

    route_tree = (
        RetrosynthesisNode.model_validate(cand.route_tree_json)
        if isinstance(cand.route_tree_json, dict)
        else None
    )

    return MolecularCandidateOut(
        id=cand.id,
        run_id=cand.run_id,
        rank=int(cand.rank),
        candidate_code=cand.candidate_code,
        canonical_smiles=cand.canonical_smiles,
        inchikey=cand.inchikey,
        svg_markup=cand.svg_markup,
        descriptors=descriptors,
        predicted_properties=predicted_properties,
        pains_alerts=[str(a) for a in (cand.pains_alerts_json or [])],
        brenk_alerts=[str(a) for a in (cand.brenk_alerts_json or [])],
        tanimoto_to_seed=(
            float(cand.tanimoto_to_seed) if cand.tanimoto_to_seed is not None else None
        ),
        max_tanimoto_excluded=(
            float(cand.max_tanimoto_excluded) if cand.max_tanimoto_excluded is not None else None
        ),
        max_tanimoto_esol=max_tanimoto_esol,
        esol_ood_status=esol_ood_status,
        custom_qsar_predictions=custom_qsar_predictions,
        novelty_passed=bool(cand.novelty_passed),
        is_solved=bool(cand.is_solved),
        synthesis_steps=int(cand.synthesis_steps) if cand.synthesis_steps is not None else None,
        precursors=precursors_list,
        precursor_cost_rub_per_kg=precursor_cost_rub_per_kg,
        route_tree=route_tree,
        composite_score=float(cand.composite_score),
        created_at=cand.created_at,
    )


def _infer_actual_engine(model_version: str | None) -> str | None:
    """Deterministically infer actual_engine for older molecular runs without job metadata."""
    if not model_version:
        return None
    lowered = model_version.lower()
    if any(tok in lowered for tok in ("chemprop", "reinvent", "aizynth")):
        return "chemprop_reinvent_aizynth_gpu"
    return "rdkit_brics_esol_catboost_cpu"


async def _load_actual_engines_by_job_id(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    job_ids: list[UUID],
) -> dict[UUID, str]:
    """Read persisted actual_engine values from linked BackgroundJob.result_json records."""
    if not job_ids:
        return {}
    rows = (
        await session.execute(
            select(BackgroundJob.id, BackgroundJob.result_json).where(
                BackgroundJob.tenant_id == tenant_id,
                BackgroundJob.id.in_(job_ids),
            )
        )
    ).all()
    resolved: dict[UUID, str] = {}
    for jid, result_json in rows:
        if isinstance(result_json, dict):
            raw_engine = result_json.get("actual_engine")
            if isinstance(raw_engine, str) and raw_engine.strip():
                resolved[jid] = raw_engine.strip()
    return resolved


def _serialize_summary(
    run: MolecularRun,
    *,
    actual_engine: str | None = None,
) -> MolecularDesignRunSummaryOut:
    candidates = list(run.candidates)
    solved_count = sum(1 for c in candidates if c.is_solved)
    resolved_engine = actual_engine or _infer_actual_engine(run.model_version)
    return MolecularDesignRunSummaryOut(
        id=run.id,
        project_id=run.project_id,
        job_id=run.job_id,
        status=cast(JobStatus, run.status),
        compute_backend=cast(ComputeBackendMode, run.compute_backend),
        actual_engine=resolved_engine,
        model_version=run.model_version,
        seed_smiles=[str(s) for s in (run.seed_smiles_json or [])],
        n_candidates=int(run.n_candidates),
        candidate_count=len(candidates),
        solved_count=solved_count,
        apply_pains_filter=bool(run.apply_pains_filter),
        apply_brenk_filter=bool(run.apply_brenk_filter),
        min_tanimoto=float(run.min_tanimoto),
        max_tanimoto=float(run.max_tanimoto),
        novelty_tanimoto_threshold=float(run.novelty_tanimoto_threshold),
        max_sa_score=float(run.max_sa_score),
        esol_cv_r2=float(run.esol_cv_r2) if run.esol_cv_r2 is not None else None,
        error_message=run.error_message,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


def _serialize_detail(
    run: MolecularRun,
    *,
    actual_engine: str | None = None,
) -> MolecularDesignRunDetailOut:
    summary = _serialize_summary(run, actual_engine=actual_engine)
    sorted_candidates = sorted(run.candidates, key=lambda c: c.rank)

    constraints: dict[str, tuple[float | None, float | None]] = {}
    raw_constraints = (
        run.target_constraints_json if isinstance(run.target_constraints_json, dict) else {}
    )
    for prop_name, bounds in raw_constraints.items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo = float(bounds[0]) if bounds[0] is not None else None
            hi = float(bounds[1]) if bounds[1] is not None else None
            constraints[str(prop_name)] = (lo, hi)

    return MolecularDesignRunDetailOut(
        **summary.model_dump(),
        excluded_smiles=[str(s) for s in (run.excluded_smiles_json or [])],
        target_constraints=constraints,
        warnings=[str(w) for w in (run.warnings_json or [])],
        candidates=[_serialize_candidate(c) for c in sorted_candidates],
    )


@router.post("/molecules/validate", response_model=MoleculeValidateResponse)
async def validate_single_molecule(
    payload: MoleculeValidateApiRequest,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> MoleculeValidateResponse:
    """Validate SMILES via RDKit, screen PAINS/Brenk, render air-gapped SVG, and predict logS."""
    if payload.project_id is not None:
        await _ensure_project(
            session,
            tenant_id=current_user.tenant_id,
            project_id=payload.project_id,
        )

    core_payload = MoleculeValidateRequest(**payload.model_dump(exclude={"project_id"}))
    predictor = (
        get_esol_predictor(alpha=core_payload.alpha) if core_payload.predict_properties else None
    )
    try:
        resp = validate_molecule(core_payload, predictor=predictor)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid reference SMILES: {exc}",
        ) from exc

    if (
        payload.project_id is not None
        and resp.valid
        and core_payload.predict_properties
        and resp.canonical_smiles
    ):
        mol, _, _ = parse_and_canonicalize(resp.canonical_smiles)
        storage_dir = Path(get_settings().storage_dir)
        custom_preds_batch = await asyncio.to_thread(
            predict_project_custom_qsar,
            str(payload.project_id),
            [mol],
            storage_dir=storage_dir,
        )
        if custom_preds_batch and custom_preds_batch[0]:
            for prop_name, pred in custom_preds_batch[0].items():
                resp.custom_qsar_predictions[prop_name] = pred
                resp.predicted_properties[prop_name] = pred.interval

    return resp


@router.get(
    "/projects/{project_id}/molecules/qsar",
    response_model=list[CustomQsarModelOut],
)
async def list_custom_qsar_models(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[CustomQsarModelOut]:
    """List persisted project-specific custom CSV QSAR models (newest first)."""
    await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )
    storage_dir = Path(get_settings().storage_dir)
    models = list_project_custom_qsar_models(str(project_id), storage_dir=storage_dir)
    return [CustomQsarModelOut.model_validate(m.model_dump()) for m in models]


@router.post(
    "/projects/{project_id}/molecules/qsar/train",
    response_model=CustomQsarModelOut,
    status_code=status.HTTP_201_CREATED,
)
async def train_custom_qsar_model(
    project_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
    file: Annotated[UploadFile, File(...)],
    target_column: Annotated[str, Form(...)],
    property_name: Annotated[str, Form(...)],
    unit: Annotated[str | None, Form()] = None,
    smiles_column: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.10,
) -> CustomQsarModelOut:
    """Train a leakage-free 5-fold GroupKFold CatBoost+MAPIE custom QSAR model from CSV."""
    await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )
    csv_bytes = await file.read()
    if len(csv_bytes) > _MAX_QSAR_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded QSAR CSV exceeds the 15 MB limit.",
        )
    if not csv_bytes.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded QSAR CSV file is empty.",
        )

    try:
        predictor = await asyncio.to_thread(
            CustomMolecularQsarPredictor.train_from_csv,
            csv_bytes,
            target_column=target_column,
            property_name=property_name,
            unit=unit,
            smiles_column=smiles_column,
            alpha=alpha,
        )
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Ошибка обучения пользовательской QSAR-модели: {exc}",
        ) from exc

    storage_dir = Path(get_settings().storage_dir)
    await asyncio.to_thread(
        predictor.save_for_project,
        str(project_id),
        storage_dir=storage_dir,
    )
    return CustomQsarModelOut.model_validate(predictor.metadata.model_dump())


@router.post(
    "/projects/{project_id}/molecules/design",
    response_model=MolecularDesignStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_molecular_design_run(
    project_id: UUID,
    payload: MolecularDesignRunCreateRequest,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> MolecularDesignStartResponse:
    """Launch a Molecular Design Engine run on the gpu_compute queue."""
    project = await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )

    canonical_seeds: list[str] = []
    for idx, smi in enumerate(payload.seed_smiles):
        try:
            _, canon, _ = parse_and_canonicalize(smi)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Некорректный исходный SMILES #{idx + 1} ('{smi}'): {exc}",
            ) from exc
        canonical_seeds.append(canon)

    try:
        generate_req = MoleculeGenerateRequest(
            seed_smiles=canonical_seeds,
            n_candidates=payload.n_candidates,
            target_constraints=payload.target_constraints,
            excluded_smiles=payload.excluded_smiles,
            apply_pains_filter=payload.apply_pains_filter,
            apply_brenk_filter=payload.apply_brenk_filter,
            min_tanimoto=payload.min_tanimoto,
            max_tanimoto=payload.max_tanimoto,
            novelty_tanimoto_threshold=payload.novelty_tanimoto_threshold,
            max_sa_score=payload.max_sa_score,
            alpha=payload.alpha,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Ошибка валидации параметров молекулярного дизайна: {exc}",
        ) from exc

    settings = get_settings()

    job = BackgroundJob(
        tenant_id=current_user.tenant_id,
        project_id=project.id,
        queue_name="gpu_compute",
        job_type="molecular_design",
        status="PENDING",
        progress_pct=0,
        created_by=current_user.id,
    )
    session.add(job)
    await session.flush()

    run = MolecularRun(
        tenant_id=current_user.tenant_id,
        project_id=project.id,
        job_id=job.id,
        created_by=current_user.id,
        seed_smiles_json=canonical_seeds,
        excluded_smiles_json=list(payload.excluded_smiles),
        n_candidates=payload.n_candidates,
        apply_pains_filter=payload.apply_pains_filter,
        apply_brenk_filter=payload.apply_brenk_filter,
        min_tanimoto=payload.min_tanimoto,
        max_tanimoto=payload.max_tanimoto,
        novelty_tanimoto_threshold=payload.novelty_tanimoto_threshold,
        max_sa_score=payload.max_sa_score,
        alpha=payload.alpha,
        target_constraints_json={
            k: [lo, hi] for k, (lo, hi) in payload.target_constraints.items()
        },
        compute_backend=settings.compute_backend,
        status="PENDING",
    )
    session.add(run)
    await session.flush()
    job_id = job.id
    run_id = run.id
    await session.commit()

    try:
        async_result = await dispatch_celery_task(
            run_molecular_design_task,
            kwargs={
                "tenant_id": str(current_user.tenant_id),
                "project_id": str(project.id),
                "job_id": str(job_id),
                "run_id": str(run_id),
                "molecule_payload": generate_req.model_dump(mode="json"),
            },
            queue="gpu_compute",
        )
    except Exception as exc:
        session.expire_all()
        await set_tenant_context(session, current_user.tenant_id)
        failed_job = (
            await session.execute(
                select(BackgroundJob).where(
                    BackgroundJob.id == job_id,
                    BackgroundJob.tenant_id == current_user.tenant_id,
                )
            )
        ).scalar_one_or_none()
        if failed_job is not None:
            failed_job.status = "FAILED"
            failed_job.error_message = str(exc)
        failed_run = (
            await session.execute(
                select(MolecularRun).where(
                    MolecularRun.id == run_id,
                    MolecularRun.tenant_id == current_user.tenant_id,
                )
            )
        ).scalar_one_or_none()
        if failed_run is not None:
            failed_run.status = "FAILED"
            failed_run.error_message = str(exc)
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Task queue unavailable: {exc}",
        ) from exc
    task_id = str(async_result.id) if async_result.id is not None else None

    # Re-bind PG RLS context and expire identity map after commit / eager execution
    session.expire_all()
    await set_tenant_context(session, current_user.tenant_id)

    refreshed_job = (
        await session.execute(
            select(BackgroundJob).where(
                BackgroundJob.id == job_id,
                BackgroundJob.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one()
    refreshed_job.celery_task_id = task_id

    refreshed_run = (
        await session.execute(
            select(MolecularRun)
            .options(selectinload(MolecularRun.candidates))
            .where(
                MolecularRun.id == run_id,
                MolecularRun.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one()
    await session.flush()

    raw_engine = (
        refreshed_job.result_json.get("actual_engine")
        if isinstance(refreshed_job.result_json, dict)
        else None
    )
    resolved_engine = (
        str(raw_engine).strip() if isinstance(raw_engine, str) and raw_engine else None
    )
    summary = _serialize_summary(refreshed_run, actual_engine=resolved_engine)
    return MolecularDesignStartResponse(
        run=summary,
        job_id=refreshed_job.id,
        status=summary.status,
    )


@router.get(
    "/projects/{project_id}/molecules/design",
    response_model=list[MolecularDesignRunSummaryOut],
)
async def list_molecular_design_runs(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[MolecularDesignRunSummaryOut]:
    """List project Molecular Design Engine runs ordered newest-first."""
    await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )
    runs = list(
        (
            await session.execute(
                select(MolecularRun)
                .options(selectinload(MolecularRun.candidates))
                .where(
                    MolecularRun.project_id == project_id,
                    MolecularRun.tenant_id == current_user.tenant_id,
                )
                .order_by(MolecularRun.created_at.desc())
            )
        ).scalars()
    )
    job_ids = [r.job_id for r in runs if r.job_id is not None]
    engine_by_job = await _load_actual_engines_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=job_ids,
    )
    return [
        _serialize_summary(
            r,
            actual_engine=engine_by_job.get(r.job_id) if r.job_id is not None else None,
        )
        for r in runs
    ]


@router.get(
    "/projects/{project_id}/molecules/design/{run_id}",
    response_model=MolecularDesignRunDetailOut,
)
async def get_molecular_design_run(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> MolecularDesignRunDetailOut:
    """Fetch Molecular Design Engine run detail with ranked candidates and retrosynthesis trees."""
    await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )
    run = await _get_molecular_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    engine_by_job = await _load_actual_engines_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    actual_engine = engine_by_job.get(run.job_id) if run.job_id is not None else None
    return _serialize_detail(run, actual_engine=actual_engine)


@router.get("/projects/{project_id}/molecules/design/{run_id}/export")
async def export_molecular_design_report(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    export_format: Annotated[Literal["pdf", "xlsx"], Query(alias="format")] = "pdf",
) -> Response:
    """Export air-gapped Molecular Design report as Cyrillic PDF or 2-sheet XLSX."""
    project = await _ensure_project(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )
    run = await _get_molecular_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    if run.status != "SUCCEEDED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Экспорт отчёта молекулярного дизайна доступен только для завершённых запусков "
                f"(текущий статус: {run.status})."
            ),
        )

    engine_by_job = await _load_actual_engines_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    actual_engine = engine_by_job.get(run.job_id) if run.job_id is not None else None
    detail = _serialize_detail(run, actual_engine=actual_engine)
    short_id = str(run.id)[:8]

    if export_format == "xlsx":
        content = build_molecular_report_xlsx(
            project_name=project.name,
            vertical=project.vertical,
            detail=detail,
        )
        return Response(
            content=content,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="molecular_design_{short_id}.xlsx"'
                )
            },
        )

    content = build_molecular_report_pdf(
        project_name=project.name,
        vertical=project.vertical,
        detail=detail,
    )
    return Response(
        content=content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="molecular_design_{short_id}.pdf"'
        },
    )
