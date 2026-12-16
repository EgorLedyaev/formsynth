"""Blind retrotesting (Stage 2) API routes: launch, inspect, and air-gapped XLSX/PDF export."""

from __future__ import annotations

import math
from datetime import date
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response, status
from ml_core.schemas.common import SplitMode as MlSplitMode
from ml_core.schemas.formulation import RetrotestRequest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    ComputeBackendMode,
    JobStatus,
    OodStatus,
    OodSummaryOut,
    RetrotestMetricOut,
    RetrotestPointOut,
    RetrotestRunAcceptedOut,
    RetrotestRunCreate,
    RetrotestRunDetailOut,
    RetrotestRunSummaryOut,
    SplitMode,
)
from app.api.v1.retrotest_export import build_retrotest_pdf, build_retrotest_xlsx
from app.core.config import get_settings
from app.db.models import (
    BackgroundJob,
    BatchProperty,
    ExperimentBatch,
    Ingredient,
    ProcessParamDefinition,
    Project,
    RetrotestRun,
    TargetSpec,
)
from app.db.rls import set_tenant_context
from app.workers.dispatch import dispatch_celery_task
from app.workers.ml_tasks import run_retrotest_task

router = APIRouter(prefix="/projects/{project_id}", tags=["retrotest"])

_MIN_USABLE_BATCHES = 5
_TOP_ERRORS_LIMIT = 15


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


async def _get_run_or_404(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    run_id: UUID,
) -> RetrotestRun:
    run = (
        await session.execute(
            select(RetrotestRun).where(
                RetrotestRun.id == run_id,
                RetrotestRun.project_id == project_id,
                RetrotestRun.tenant_id == tenant_id,
            )
        )
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Retrotest run not found.",
        )
    return run


def _parse_metrics(raw_metrics: list[dict[str, Any]] | None) -> list[RetrotestMetricOut]:
    if not raw_metrics:
        return []
    return [RetrotestMetricOut.model_validate(item) for item in raw_metrics]


def _parse_ood_summary(raw_ood: dict[str, Any] | None) -> OodSummaryOut | None:
    if not raw_ood:
        return None
    return OodSummaryOut.model_validate(raw_ood)


def _infer_actual_engine(model_version: str | None) -> str | None:
    """Deterministically infer actual_engine for older runs lacking BackgroundJob metadata."""
    if not model_version:
        return None
    lowered = model_version.lower()
    if "tabpfn" in lowered:
        return "tabpfn_v2_gpu" if "gpu" in lowered else "tabpfn_v2_cpu"
    return "catboost_et_hgb_cpu"


async def _load_retrotest_job_meta_by_job_id(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    job_ids: list[UUID],
) -> dict[UUID, dict[str, Any]]:
    """Read persisted engine & split-strategy metadata from BackgroundJob.result_json."""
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
    resolved: dict[UUID, dict[str, Any]] = {}
    for jid, result_json in rows:
        if isinstance(result_json, dict):
            meta: dict[str, Any] = {}
            raw_engine = result_json.get("actual_engine")
            if isinstance(raw_engine, str) and raw_engine.strip():
                meta["actual_engine"] = raw_engine.strip()
            raw_strategy = result_json.get("split_strategy_applied")
            if isinstance(raw_strategy, str) and raw_strategy.strip():
                meta["split_strategy_applied"] = raw_strategy.strip()
            raw_unique = result_json.get("n_unique_formulations")
            if isinstance(raw_unique, int):
                meta["n_unique_formulations"] = raw_unique
            raw_dup = result_json.get("duplicate_formulation_rows")
            if isinstance(raw_dup, int):
                meta["duplicate_formulation_rows"] = raw_dup
            raw_overlap = result_json.get("overlap_formulations_pct")
            if isinstance(raw_overlap, (int, float)):
                meta["overlap_formulations_pct"] = float(raw_overlap)
            if meta:
                resolved[jid] = meta
    return resolved


def _serialize_summary(
    run: RetrotestRun,
    *,
    job_meta: dict[str, Any] | None = None,
) -> RetrotestRunSummaryOut:
    meta = job_meta or {}
    raw_engine = meta.get("actual_engine")
    resolved_engine = (
        str(raw_engine)
        if isinstance(raw_engine, str) and raw_engine.strip()
        else _infer_actual_engine(run.model_version)
    )
    return RetrotestRunSummaryOut(
        id=run.id,
        project_id=run.project_id,
        job_id=run.job_id,
        mode=cast(SplitMode, run.mode),
        alpha=float(run.alpha),
        n_splits=int(run.n_splits),
        compute_backend=cast(ComputeBackendMode, run.compute_backend),
        actual_engine=resolved_engine,
        model_version=run.model_version,
        status=cast(JobStatus, run.status),
        n_batches_used=int(run.n_batches_used),
        n_excluded_batches=int(run.n_excluded_batches),
        target_names=list(run.target_names_json or []),
        metrics=_parse_metrics(run.metrics_json),
        error_message=run.error_message,
        split_strategy_applied=meta.get("split_strategy_applied"),
        n_unique_formulations=meta.get("n_unique_formulations"),
        duplicate_formulation_rows=meta.get("duplicate_formulation_rows"),
        overlap_formulations_pct=meta.get("overlap_formulations_pct"),
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


def _serialize_detail(
    run: RetrotestRun,
    *,
    job_meta: dict[str, Any] | None = None,
) -> RetrotestRunDetailOut:
    summary = _serialize_summary(run, job_meta=job_meta)
    batch_map: dict[str, dict[str, Any]] = (
        run.batch_id_map_json if isinstance(run.batch_id_map_json, dict) else {}
    )
    raw_preds: dict[str, Any] = (
        run.predictions_json if isinstance(run.predictions_json, dict) else {}
    )

    predictions: dict[str, list[RetrotestPointOut]] = {}
    top_errors: dict[str, list[RetrotestPointOut]] = {}

    for prop_name, raw_points in raw_preds.items():
        if not isinstance(raw_points, list):
            continue
        enriched_points: list[RetrotestPointOut] = []
        for raw_pt in raw_points:
            if not isinstance(raw_pt, dict):
                continue
            row_idx = int(raw_pt["row_index"])
            meta = batch_map.get(str(row_idx), {})
            raw_bid = meta.get("batch_id")
            batch_id = UUID(str(raw_bid)) if raw_bid else None
            batch_code = str(meta.get("batch_code") or f"ROW-{row_idx}")
            raw_date = meta.get("experiment_date")
            exp_date = date.fromisoformat(str(raw_date)) if raw_date else None

            y_true = float(raw_pt["y_true"])
            y_pred_obj = raw_pt.get("y_pred", {})
            y_hat = float(y_pred_obj["y_hat"])
            y_low = float(y_pred_obj["y_low"])
            y_high = float(y_pred_obj["y_high"])
            pt_alpha = float(y_pred_obj.get("alpha", run.alpha))

            abs_error = abs(y_true - y_hat)
            rel_error_pct = (abs_error / abs(y_true) * 100.0) if abs(y_true) > 1e-12 else None
            inside_interval = y_low <= y_true <= y_high

            raw_ood_status = raw_pt.get("ood_status")
            ood_status = cast(OodStatus | None, str(raw_ood_status) if raw_ood_status else None)
            raw_ood_dist = raw_pt.get("ood_distance")
            ood_distance = float(raw_ood_dist) if raw_ood_dist is not None else None
            is_censored = bool(raw_pt.get("is_censored", False))

            enriched_points.append(
                RetrotestPointOut(
                    row_index=row_idx,
                    batch_id=batch_id,
                    batch_code=batch_code,
                    experiment_date=exp_date,
                    y_true=y_true,
                    y_hat=y_hat,
                    y_low=y_low,
                    y_high=y_high,
                    alpha=pt_alpha,
                    abs_error=abs_error,
                    rel_error_pct=rel_error_pct,
                    inside_interval=inside_interval,
                    ood_status=ood_status,
                    ood_distance=ood_distance,
                    is_censored=is_censored,
                )
            )

        predictions[prop_name] = enriched_points
        top_errors[prop_name] = sorted(
            enriched_points,
            key=lambda p: (-p.abs_error, p.row_index),
        )[:_TOP_ERRORS_LIMIT]

    return RetrotestRunDetailOut(
        **summary.model_dump(),
        feature_names=list(run.feature_names_json or []),
        ood_summary=_parse_ood_summary(run.ood_summary_json),
        predictions=predictions,
        top_errors=top_errors,
    )


def _is_usable_numeric(prop: BatchProperty | None) -> bool:
    return (
        prop is not None
        and not prop.is_missing
        and prop.value is not None
        and math.isfinite(float(prop.value))
    )


@router.post(
    "/retrotest",
    response_model=RetrotestRunAcceptedOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_retrotest_run(
    project_id: UUID,
    payload: RetrotestRunCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> RetrotestRunAcceptedOut:
    """Build de-identified formulation matrix and dispatch blind retrotest to gpu_compute."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    batches = list(
        (
            await session.execute(
                select(ExperimentBatch)
                .options(
                    selectinload(ExperimentBatch.ingredients),
                    selectinload(ExperimentBatch.process_params),
                    selectinload(ExperimentBatch.properties),
                )
                .where(
                    ExperimentBatch.project_id == project_id,
                    ExperimentBatch.tenant_id == current_user.tenant_id,
                )
                .order_by(ExperimentBatch.batch_code.asc(), ExperimentBatch.created_at.asc())
            )
        ).scalars()
    )

    usable_batches: list[ExperimentBatch] = []
    n_excluded_batches = 0
    for batch in batches:
        # Always retain passed_spec=False experiments; exclude only explicit flags.
        is_excluded = batch.excluded_from_training or (
            payload.exclude_mass_balance_errors and batch.mass_balance_error
        )
        if is_excluded:
            n_excluded_batches += 1
        else:
            usable_batches.append(batch)

    if len(usable_batches) < _MIN_USABLE_BATCHES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Недостаточно замесов для слепого ретро-теста: доступно {len(usable_batches)}, "
                f"требуется минимум {_MIN_USABLE_BATCHES} "
                f"(At least {_MIN_USABLE_BATCHES} usable batches are required)."
            ),
        )

    ingredients = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    code_by_ing_id = {ing.id: ing.canonical_code for ing in ingredients}

    proc_defs = list(
        (
            await session.execute(
                select(ProcessParamDefinition).where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    name_by_proc_id = {pdef.id: pdef.name for pdef in proc_defs}

    target_specs = list(
        (
            await session.execute(
                select(TargetSpec).where(
                    TargetSpec.project_id == project_id,
                    TargetSpec.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    cost_target_names = {ts.property_name for ts in target_specs if ts.is_cost_target}

    # Collect deterministic sorted ingredient canonical codes and process parameter names
    ing_code_set: set[str] = set()
    proc_name_set: set[str] = set()
    props_by_batch_id: dict[UUID, dict[str, BatchProperty]] = {}
    all_observed_prop_names: set[str] = set()

    for batch in usable_batches:
        for bi in batch.ingredients:
            code = code_by_ing_id.get(bi.ingredient_id)
            if code:
                ing_code_set.add(code)
        for bp in batch.process_params:
            pname = name_by_proc_id.get(bp.param_def_id)
            if pname:
                proc_name_set.add(pname)
        prop_map: dict[str, BatchProperty] = {}
        for prop in batch.properties:
            prop_map[prop.property_name] = prop
            all_observed_prop_names.add(prop.property_name)
        props_by_batch_id[batch.id] = prop_map

    sorted_ing_codes = sorted(ing_code_set)
    sorted_proc_names = sorted(proc_name_set)
    feature_names = [f"ing:{code}" for code in sorted_ing_codes] + [
        f"proc:{pname}" for pname in sorted_proc_names
    ]
    if not feature_names:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Не найдены признаки рецептуры или режима для обучения модели "
                "(No ingredient or process parameter features found in usable batches)."
            ),
        )

    # Determine valid target properties (>= 5 finite numeric observations, excluding cost targets)
    def _count_valid_obs(prop_name: str) -> int:
        return sum(
            1
            for batch in usable_batches
            if _is_usable_numeric(props_by_batch_id[batch.id].get(prop_name))
        )

    if payload.target_names is None:
        selected_targets = [
            pname
            for pname in sorted(all_observed_prop_names)
            if pname not in cost_target_names and _count_valid_obs(pname) >= _MIN_USABLE_BATCHES
        ]
    else:
        deduped_requested: list[str] = []
        seen_req: set[str] = set()
        for raw_name in payload.target_names:
            if raw_name not in seen_req:
                seen_req.add(raw_name)
                deduped_requested.append(raw_name)
        if not deduped_requested:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Список целевых свойств не может быть пустым "
                    "(target_names must contain at least one target property)."
                ),
            )
        insufficient = [
            f"{tname} ({_count_valid_obs(tname)})"
            for tname in deduped_requested
            if _count_valid_obs(tname) < _MIN_USABLE_BATCHES
        ]
        if insufficient:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Недостаточно непустых наблюдений (< 5) для целевых свойств: "
                    f"{', '.join(insufficient)} "
                    "(Each target requires at least 5 numeric observations)."
                ),
            )
        selected_targets = deduped_requested

    if not selected_targets:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Не найдено ни одного целевого свойства с >= 5 числовыми наблюдениями "
                "(No valid non-cost target properties with >= 5 numeric observations found)."
            ),
        )

    # Build de-identified numeric matrix X, targets y, censored_masks, dates, and local ID map
    x_matrix: list[list[float | None]] = []
    y_map: dict[str, list[float | None]] = {tname: [] for tname in selected_targets}
    censored_masks: dict[str, list[bool]] = {tname: [] for tname in selected_targets}
    censored_directions: dict[str, list[Literal["lt", "gt"] | None]] = {
        tname: [] for tname in selected_targets
    }
    dates_list: list[date | None] = []
    batch_id_map: dict[str, dict[str, str | None]] = {}

    for row_idx, batch in enumerate(usable_batches):
        ing_shares: dict[str, float] = {}
        for bi in batch.ingredients:
            code = code_by_ing_id.get(bi.ingredient_id)
            if code:
                ing_shares[code] = ing_shares.get(code, 0.0) + float(bi.effective_share_pct)

        proc_vals: dict[str, float | None] = {}
        for bp in batch.process_params:
            pname = name_by_proc_id.get(bp.param_def_id)
            if pname:
                if bp.is_missing or bp.value is None or not math.isfinite(float(bp.value)):
                    proc_vals[pname] = None
                else:
                    proc_vals[pname] = float(bp.value)

        row_values: list[float | None] = [
            float(ing_shares.get(code, 0.0)) for code in sorted_ing_codes
        ]
        row_values.extend(proc_vals.get(pname) for pname in sorted_proc_names)
        x_matrix.append(row_values)

        prop_map = props_by_batch_id[batch.id]
        for tname in selected_targets:
            prop_item = prop_map.get(tname)
            if _is_usable_numeric(prop_item):
                if prop_item is None or prop_item.value is None:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=f"Unexpected null property value for target '{tname}'.",
                    )
                y_map[tname].append(float(prop_item.value))
            else:
                y_map[tname].append(None)
            censored_masks[tname].append(
                bool(prop_item is not None and prop_item.censored_flag is not None)
            )
            raw_flag = prop_item.censored_flag if prop_item is not None else None
            if raw_flag == "gt":
                censored_directions[tname].append("gt")
            elif raw_flag == "lt":
                censored_directions[tname].append("lt")
            else:
                censored_directions[tname].append(None)

        dates_list.append(batch.experiment_date)
        batch_id_map[str(row_idx)] = {
            "batch_id": str(batch.id),
            "batch_code": batch.batch_code,
            "experiment_date": (
                batch.experiment_date.isoformat() if batch.experiment_date is not None else None
            ),
        }

    ing_props_map = {
        ing.canonical_code: {str(k): float(v) for k, v in ing.properties_json.items()}
        for ing in ingredients
        if isinstance(ing.properties_json, dict) and ing.properties_json
    }

    try:
        retrotest_req = RetrotestRequest(
            feature_names=feature_names,
            target_names=selected_targets,
            X=x_matrix,
            y=y_map,
            censored_masks=censored_masks,
            censored_directions=censored_directions,
            dates=dates_list,
            mode=MlSplitMode(payload.mode),
            alpha=payload.alpha,
            n_splits=payload.n_splits,
            ingredient_properties=ing_props_map or None,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Ошибка валидации матрицы ретро-теста (Retrotest payload validation failed): {exc}"
            ),
        ) from exc

    settings = get_settings()

    job = BackgroundJob(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        queue_name="gpu_compute",
        job_type="formulation_retrotest",
        status="PENDING",
        progress_pct=0,
        created_by=current_user.id,
    )
    session.add(job)
    await session.flush()

    run = RetrotestRun(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        job_id=job.id,
        mode=payload.mode,
        alpha=payload.alpha,
        n_splits=payload.n_splits,
        compute_backend=settings.compute_backend,
        status="PENDING",
        n_batches_used=len(usable_batches),
        n_excluded_batches=n_excluded_batches,
        feature_names_json=feature_names,
        target_names_json=selected_targets,
        batch_id_map_json=batch_id_map,
        created_by=current_user.id,
    )
    session.add(run)
    await session.flush()
    job_id = job.id
    run_id = run.id
    await session.commit()

    try:
        async_result = await dispatch_celery_task(
            run_retrotest_task,
            kwargs={
                "tenant_id": str(current_user.tenant_id),
                "project_id": str(project_id),
                "job_id": str(job_id),
                "run_id": str(run_id),
                "retrotest_payload": retrotest_req.model_dump(mode="json"),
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
                select(RetrotestRun).where(
                    RetrotestRun.id == run_id,
                    RetrotestRun.tenant_id == current_user.tenant_id,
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

    # Re-bind PG RLS context and expire identity map after commit / eager task execution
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
            select(RetrotestRun).where(
                RetrotestRun.id == run_id,
                RetrotestRun.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one()
    await session.flush()

    return RetrotestRunAcceptedOut(
        run_id=refreshed_run.id,
        job_id=refreshed_job.id,
        celery_task_id=task_id,
        queue="gpu_compute",
        status=cast(JobStatus, refreshed_run.status),
    )


@router.get("/retrotest", response_model=list[RetrotestRunSummaryOut])
async def list_retrotest_runs(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[RetrotestRunSummaryOut]:
    """List blind retrotest runs for a project ordered by newest first."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    runs = list(
        (
            await session.execute(
                select(RetrotestRun)
                .where(
                    RetrotestRun.project_id == project_id,
                    RetrotestRun.tenant_id == current_user.tenant_id,
                )
                .order_by(RetrotestRun.created_at.desc())
            )
        ).scalars()
    )
    job_ids = [r.job_id for r in runs if r.job_id is not None]
    meta_by_job = await _load_retrotest_job_meta_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=job_ids,
    )
    return [
        _serialize_summary(
            run,
            job_meta=meta_by_job.get(run.job_id) if run.job_id is not None else None,
        )
        for run in runs
    ]


@router.get("/retrotest/{run_id}", response_model=RetrotestRunDetailOut)
async def get_retrotest_run(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> RetrotestRunDetailOut:
    """Fetch full blind retrotest report with enriched predictions, OOD summary, and top errors."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    run = await _get_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    meta_by_job = await _load_retrotest_job_meta_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    job_meta = meta_by_job.get(run.job_id) if run.job_id is not None else None
    return _serialize_detail(run, job_meta=job_meta)


@router.get("/retrotest/{run_id}/export")
async def export_retrotest_run(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    export_format: Annotated[Literal["xlsx", "pdf"], Query(alias="format")] = "xlsx",
) -> Response:
    """Export a completed blind retrotest report as air-gapped XLSX or PDF."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    run = await _get_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    if run.status != "SUCCEEDED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Экспорт доступен только для завершенных ретро-тестов "
                f"(текущий статус: {run.status})."
            ),
        )

    meta_by_job = await _load_retrotest_job_meta_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    job_meta = meta_by_job.get(run.job_id) if run.job_id is not None else None
    detail = _serialize_detail(run, job_meta=job_meta)
    filename_base = f"retrotest_{run.mode}_{str(run.id)[:8]}"

    if export_format == "xlsx":
        xlsx_bytes = build_retrotest_xlsx(project.name, detail)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="{filename_base}.xlsx"',
            },
        )

    pdf_bytes = build_retrotest_pdf(project.name, detail)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename_base}.pdf"',
        },
    )
