"""ETL upload preview, async Celery commit, batch inspection/patching, and ETL summary routes."""

from __future__ import annotations

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    BatchIngredientOut,
    BatchListOut,
    BatchOut,
    BatchProcessParamOut,
    BatchPropertyOut,
    BatchUpdateRequest,
    CensoredFlag,
    ColumnMappingItem,
    DetectedTargetOut,
    EtlSummaryOut,
    OutlierDetail,
    SynonymAuditItem,
    UploadCommitRequest,
    UploadCommitResponse,
    UploadPreviewOut,
)
from app.core.storage import get_storage_backend, sanitize_filename
from app.db.models import (
    BackgroundJob,
    BatchProcessParam,
    BatchProperty,
    EtlUpload,
    ExperimentBatch,
    Ingredient,
    ProcessParamDefinition,
    Project,
    SynonymAuditLog,
)
from app.db.rls import set_tenant_context
from app.etl.parsers import FileFormat, parse_file
from app.etl.synonyms import CatalogIngredientEntry, suggest_column_mapping
from app.etl.validators import (
    DEFAULT_MASS_BALANCE_EPSILON,
    calculate_batch_cost,
    check_ingredient_bounds,
    check_mass_balance,
    normalize_shares_to_100,
)
from app.workers.dispatch import dispatch_celery_task
from app.workers.etl_tasks import process_etl_upload_task

router = APIRouter(prefix="/projects/{project_id}", tags=["etl"])

_ALLOWED_EXTENSIONS: dict[str, FileFormat] = {
    ".xlsx": "xlsx",
    ".csv": "csv",
    ".pdf": "pdf",
}
_FOUR_DP = Decimal("0.0001")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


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


def _json_safe_cell(val: Any) -> str | int | float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return str(val)


def _serialize_batch(
    batch: ExperimentBatch,
    ingredients_by_id: dict[UUID, Ingredient],
    proc_defs_by_id: dict[UUID, ProcessParamDefinition],
) -> BatchOut:
    raw_outliers = (
        batch.outlier_details_json.get("items", [])
        if isinstance(batch.outlier_details_json, dict)
        else []
    )
    outlier_details = [
        OutlierDetail(
            property_name=str(item.get("property_name", "")),
            value=float(item.get("value", 0.0)),
            modified_z_score=float(item.get("modified_z_score", 0.0)),
            reason=str(item.get("reason", "")),
        )
        for item in raw_outliers
        if isinstance(item, dict)
    ]

    ing_outs: list[BatchIngredientOut] = []
    for bi in batch.ingredients:
        cat_ing = ingredients_by_id.get(bi.ingredient_id)
        ing_outs.append(
            BatchIngredientOut(
                ingredient_id=bi.ingredient_id,
                canonical_code=cat_ing.canonical_code if cat_ing else "",
                canonical_name=cat_ing.canonical_name if cat_ing else "",
                raw_column_name=bi.raw_column_name,
                raw_share_pct=float(bi.raw_share_pct),
                effective_share_pct=float(bi.effective_share_pct),
                out_of_bounds_flag=bi.out_of_bounds_flag,
            )
        )

    proc_outs: list[BatchProcessParamOut] = []
    for bp in batch.process_params:
        pdef = proc_defs_by_id.get(bp.param_def_id)
        proc_outs.append(
            BatchProcessParamOut(
                name=pdef.name if pdef else str(bp.param_def_id),
                unit=pdef.unit if pdef else None,
                value=bp.value,
                raw_value=bp.raw_value,
                is_missing=bp.is_missing,
            )
        )

    prop_outs = [
        BatchPropertyOut(
            property_name=prop.property_name,
            value=prop.value,
            raw_value=prop.raw_value,
            is_missing=prop.is_missing,
            censored_flag=cast(CensoredFlag | None, prop.censored_flag),
            censored_limit=prop.censored_limit,
            outlier_suspect=prop.outlier_suspect,
            modified_z_score=prop.modified_z_score,
        )
        for prop in batch.properties
    ]

    return BatchOut(
        id=batch.id,
        project_id=batch.project_id,
        upload_id=batch.upload_id,
        batch_code=batch.batch_code,
        experiment_date=batch.experiment_date,
        mass_sum_pct=float(batch.mass_sum_pct) if batch.mass_sum_pct is not None else None,
        mass_balance_error=batch.mass_balance_error,
        mass_normalized=batch.mass_normalized,
        outlier_suspect=batch.outlier_suspect,
        outlier_details=outlier_details,
        passed_spec=batch.passed_spec,
        excluded_from_training=batch.excluded_from_training,
        cost_per_ton_rub=(
            float(batch.cost_per_ton_rub) if batch.cost_per_ton_rub is not None else None
        ),
        technologist_note=batch.technologist_note,
        ingredients=ing_outs,
        process_params=proc_outs,
        properties=prop_outs,
    )


async def _load_catalog_entries(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
) -> list[CatalogIngredientEntry]:
    catalog_models = list(
        (
            await session.execute(
                select(Ingredient)
                .options(selectinload(Ingredient.synonyms))
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    return [
        CatalogIngredientEntry(
            ingredient_id=ing.id,
            canonical_code=ing.canonical_code,
            canonical_name=ing.canonical_name,
            synonyms=tuple(s.synonym_text for s in ing.synonyms),
        )
        for ing in catalog_models
    ]


@router.post("/uploads", response_model=UploadPreviewOut, status_code=status.HTTP_201_CREATED)
async def upload_file_preview(
    project_id: UUID,
    file: Annotated[UploadFile, File(...)],
    current_user: WriteUserDep,
    session: TenantSessionDep,
    sheet_name: Annotated[str | None, Query()] = None,
    header_row_index: Annotated[int | None, Query(ge=0)] = None,
) -> UploadPreviewOut:
    """Upload Excel/CSV/PDF lab log, auto-detect header/targets, and suggest column mapping."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    original_filename = file.filename or "upload.xlsx"
    suffix = Path(original_filename).suffix.lower()
    file_format = _ALLOWED_EXTENSIONS.get(suffix)
    if file_format is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{suffix}'. Allowed: .xlsx, .csv, .pdf.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds the 25 MB limit.",
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        parsed = parse_file(
            raw_bytes,
            file_format,
            sheet_name=sheet_name,
            header_row_index=header_row_index,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse uploaded {file_format} file: {exc}",
        ) from exc

    upload_id = uuid4()
    safe_name = sanitize_filename(original_filename)
    storage = get_storage_backend()
    rel_key = f"{current_user.tenant_id}/{project_id}/{upload_id}_{safe_name}"
    stored_path = storage.save_bytes(rel_key, raw_bytes)

    catalog_entries = await _load_catalog_entries(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )

    suggested = suggest_column_mapping(
        parsed.columns,
        group_headers=parsed.group_headers,
        catalog=catalog_entries,
        detected_targets=parsed.detected_targets,
        sample_rows=parsed.rows[:25],
    )
    suggested_items = [
        ColumnMappingItem(
            column_name=item.column_name,
            role=item.role,
            canonical_ingredient_id=item.canonical_ingredient_id,
            canonical_code=item.canonical_code,
            match_method=item.match_method,
            confidence=item.confidence,
            unit=item.unit,
        )
        for item in suggested
    ]
    detected_targets_out = [
        DetectedTargetOut(
            property_name=t.property_name,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            direction=t.direction,
            unit=t.unit,
            is_cost_target=t.is_cost_target,
        )
        for t in parsed.detected_targets
    ]

    upload_row = EtlUpload(
        id=upload_id,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        filename=original_filename,
        file_format=file_format,
        storage_path=stored_path,
        selected_sheet=parsed.selected_sheet,
        header_row_index=parsed.header_row_index,
        column_mapping_json={"items": [item.model_dump(mode="json") for item in suggested_items]},
        status="PREVIEWED",
        uploaded_by=current_user.id,
    )
    session.add(upload_row)
    await session.flush()

    preview_rows = [
        {col: _json_safe_cell(row.get(col)) for col in parsed.columns}
        for row in parsed.rows[:15]
    ]

    return UploadPreviewOut(
        upload_id=upload_row.id,
        filename=upload_row.filename,
        file_format=file_format,
        sheets=parsed.sheets,
        selected_sheet=parsed.selected_sheet,
        detected_header_row=parsed.header_row_index,
        columns=parsed.columns,
        preview_rows=preview_rows,
        suggested_mapping=suggested_items,
        detected_targets=detected_targets_out,
    )


@router.get("/uploads/{upload_id}/preview", response_model=UploadPreviewOut)
async def preview_upload(
    project_id: UUID,
    upload_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
    sheet_name: Annotated[str | None, Query()] = None,
    header_row_index: Annotated[int | None, Query(ge=0)] = None,
) -> UploadPreviewOut:
    """Reload stored upload, re-parse selected sheet/header row, and refresh suggested mapping."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    upload = (
        await session.execute(
            select(EtlUpload).where(
                EtlUpload.id == upload_id,
                EtlUpload.project_id == project_id,
                EtlUpload.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if upload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ETL upload not found.")

    storage = get_storage_backend()
    try:
        raw_bytes = storage.read_bytes(upload.storage_path)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored ETL upload file not found.",
        ) from exc

    file_format = cast(FileFormat, upload.file_format)
    resolved_sheet = sheet_name if sheet_name is not None else upload.selected_sheet
    try:
        parsed = parse_file(
            raw_bytes,
            file_format,
            sheet_name=resolved_sheet,
            header_row_index=header_row_index,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse uploaded {file_format} file: {exc}",
        ) from exc

    catalog_entries = await _load_catalog_entries(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
    )

    suggested = suggest_column_mapping(
        parsed.columns,
        group_headers=parsed.group_headers,
        catalog=catalog_entries,
        detected_targets=parsed.detected_targets,
        sample_rows=parsed.rows[:25],
    )
    suggested_items = [
        ColumnMappingItem(
            column_name=item.column_name,
            role=item.role,
            canonical_ingredient_id=item.canonical_ingredient_id,
            canonical_code=item.canonical_code,
            match_method=item.match_method,
            confidence=item.confidence,
            unit=item.unit,
        )
        for item in suggested
    ]
    detected_targets_out = [
        DetectedTargetOut(
            property_name=t.property_name,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            direction=t.direction,
            unit=t.unit,
            is_cost_target=t.is_cost_target,
        )
        for t in parsed.detected_targets
    ]

    upload.selected_sheet = parsed.selected_sheet
    upload.header_row_index = parsed.header_row_index
    upload.column_mapping_json = {
        "items": [item.model_dump(mode="json") for item in suggested_items]
    }
    await session.flush()

    preview_rows = [
        {col: _json_safe_cell(row.get(col)) for col in parsed.columns}
        for row in parsed.rows[:15]
    ]

    return UploadPreviewOut(
        upload_id=upload.id,
        filename=upload.filename,
        file_format=file_format,
        sheets=parsed.sheets,
        selected_sheet=parsed.selected_sheet,
        detected_header_row=parsed.header_row_index,
        columns=parsed.columns,
        preview_rows=preview_rows,
        suggested_mapping=suggested_items,
        detected_targets=detected_targets_out,
    )


@router.post(
    "/uploads/{upload_id}/commit",
    response_model=UploadCommitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def commit_upload(
    project_id: UUID,
    upload_id: UUID,
    payload: UploadCommitRequest,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> UploadCommitResponse:
    """Confirm column mapping and dispatch async ETL job onto the Celery 'cpu_etl' queue."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    upload = (
        await session.execute(
            select(EtlUpload).where(
                EtlUpload.id == upload_id,
                EtlUpload.project_id == project_id,
                EtlUpload.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if upload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ETL upload not found.")

    job = BackgroundJob(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        queue_name="cpu_etl",
        job_type="etl_commit",
        status="PENDING",
        progress_pct=0,
        created_by=current_user.id,
    )
    session.add(job)
    upload.status = "QUEUED"
    await session.flush()
    job_id = job.id
    await session.commit()

    commit_dict = payload.model_dump(mode="json")
    try:
        async_result = await dispatch_celery_task(
            process_etl_upload_task,
            kwargs={
                "tenant_id": str(current_user.tenant_id),
                "project_id": str(project_id),
                "upload_id": str(upload_id),
                "job_id": str(job_id),
                "commit_payload": commit_dict,
            },
            queue="cpu_etl",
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
        failed_upload = (
            await session.execute(
                select(EtlUpload).where(
                    EtlUpload.id == upload_id,
                    EtlUpload.tenant_id == current_user.tenant_id,
                )
            )
        ).scalar_one_or_none()
        if failed_upload is not None:
            failed_upload.status = "FAILED"
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Task queue unavailable: {exc}",
        ) from exc
    task_id = str(async_result.id) if async_result.id is not None else None

    # Expire identity map and re-bind PG RLS context after commit / eager task execution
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
    await session.flush()

    return UploadCommitResponse(
        job_id=refreshed_job.id,
        celery_task_id=task_id,
        queue="cpu_etl",
        status=refreshed_job.status,
    )


@router.get("/batches", response_model=BatchListOut)
async def list_batches(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    only_errors: Annotated[bool, Query()] = False,
    only_outliers: Annotated[bool, Query()] = False,
    include_excluded: Annotated[bool, Query()] = True,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> BatchListOut:
    """List experiment batches with filters for mass errors, outliers, and exclusions."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    base_filters = [
        ExperimentBatch.project_id == project_id,
        ExperimentBatch.tenant_id == current_user.tenant_id,
    ]
    if only_errors:
        base_filters.append(ExperimentBatch.mass_balance_error.is_(True))
    if only_outliers:
        base_filters.append(ExperimentBatch.outlier_suspect.is_(True))
    if not include_excluded:
        base_filters.append(ExperimentBatch.excluded_from_training.is_(False))

    total = int(
        (await session.execute(select(func.count(ExperimentBatch.id)).where(*base_filters)))
        .scalar_one()
    )

    batches = list(
        (
            await session.execute(
                select(ExperimentBatch)
                .options(
                    selectinload(ExperimentBatch.ingredients),
                    selectinload(ExperimentBatch.process_params),
                    selectinload(ExperimentBatch.properties),
                )
                .where(*base_filters)
                .order_by(ExperimentBatch.batch_code.asc(), ExperimentBatch.created_at.asc())
                .offset(offset)
                .limit(limit)
            )
        ).scalars()
    )

    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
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

    ings_by_id = {i.id: i for i in ings}
    procs_by_id = {p.id: p for p in proc_defs}

    return BatchListOut(
        total=total,
        items=[_serialize_batch(b, ings_by_id, procs_by_id) for b in batches],
    )


@router.patch("/batches/{batch_id}", response_model=BatchOut)
async def update_batch(
    project_id: UUID,
    batch_id: UUID,
    payload: BatchUpdateRequest,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> BatchOut:
    """Update training exclusion checkbox, manual shares, or opt-in 100% mass normalization."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    batch = (
        await session.execute(
            select(ExperimentBatch)
            .options(
                selectinload(ExperimentBatch.ingredients),
                selectinload(ExperimentBatch.process_params),
                selectinload(ExperimentBatch.properties),
            )
            .where(
                ExperimentBatch.id == batch_id,
                ExperimentBatch.project_id == project_id,
                ExperimentBatch.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if batch is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found.")

    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    ings_by_id = {i.id: i for i in ings}
    prices_by_code = {i.canonical_code: float(i.price_rub_per_kg) for i in ings}

    if payload.excluded_from_training is not None:
        batch.excluded_from_training = payload.excluded_from_training

    shares_modified = False

    if payload.updated_shares:
        for bi in batch.ingredients:
            cat_ing = ings_by_id.get(bi.ingredient_id)
            key_candidates = [str(bi.ingredient_id)]
            if cat_ing is not None:
                key_candidates.append(cat_ing.canonical_code)
            for key in key_candidates:
                if key in payload.updated_shares:
                    new_val = payload.updated_shares[key]
                    if new_val < 0.0:
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Ingredient share must be >= 0.",
                        )
                    bi.effective_share_pct = Decimal(str(new_val)).quantize(
                        _FOUR_DP, rounding=ROUND_HALF_UP
                    )
                    shares_modified = True
                    break

    if payload.normalize_mass_balance:
        # Opt-in normalization: preserves raw_share_pct untouched, updates effective_share_pct!
        source_shares = {
            bi.id: (bi.effective_share_pct if shares_modified else bi.raw_share_pct)
            for bi in batch.ingredients
        }
        try:
            normalized = normalize_shares_to_100(source_shares)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        for bi in batch.ingredients:
            bi.effective_share_pct = normalized[bi.id]
        batch.mass_normalized = True
        shares_modified = True

    if shares_modified:
        effective_map = {bi.id: bi.effective_share_pct for bi in batch.ingredients}
        epsilon = project.mass_balance_epsilon or DEFAULT_MASS_BALANCE_EPSILON
        mass_sum, has_error = check_mass_balance(effective_map, epsilon=epsilon)
        batch.mass_sum_pct = mass_sum
        batch.mass_balance_error = has_error

        shares_by_code: dict[str, float] = {}
        for bi in batch.ingredients:
            cat_ing = ings_by_id.get(bi.ingredient_id)
            if cat_ing is not None:
                bi.out_of_bounds_flag = check_ingredient_bounds(
                    bi.effective_share_pct, cat_ing.min_pct, cat_ing.max_pct
                )
                shares_by_code[cat_ing.canonical_code] = (
                    shares_by_code.get(cat_ing.canonical_code, 0.0)
                    + float(bi.effective_share_pct)
                )
        batch.cost_per_ton_rub = calculate_batch_cost(shares_by_code, prices_by_code)

    await session.flush()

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
    procs_by_id = {p.id: p for p in proc_defs}

    return _serialize_batch(batch, ings_by_id, procs_by_id)


@router.get("/etl-summary", response_model=EtlSummaryOut)
async def get_etl_summary(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> EtlSummaryOut:
    """Return live ETL data-quality metrics, missingness ratios, and synonym audit trail."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    batches = list(
        (
            await session.execute(
                select(ExperimentBatch).where(
                    ExperimentBatch.project_id == project_id,
                    ExperimentBatch.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    total_batches = len(batches)
    batch_ids = [b.id for b in batches]

    failed_spec_batches = sum(1 for b in batches if b.passed_spec is False)
    mass_balance_error_count = sum(1 for b in batches if b.mass_balance_error)
    outlier_suspect_count = sum(1 for b in batches if b.outlier_suspect)
    excluded_count = sum(1 for b in batches if b.excluded_from_training)

    censored_count = 0
    missing_by_col: dict[str, int] = {}
    total_by_col: dict[str, int] = {}

    if batch_ids:
        props = list(
            (
                await session.execute(
                    select(BatchProperty).where(
                        BatchProperty.batch_id.in_(batch_ids),
                        BatchProperty.tenant_id == current_user.tenant_id,
                    )
                )
            ).scalars()
        )
        for prop in props:
            if prop.censored_flag is not None:
                censored_count += 1
            total_by_col[prop.property_name] = total_by_col.get(prop.property_name, 0) + 1
            if prop.is_missing:
                missing_by_col[prop.property_name] = missing_by_col.get(prop.property_name, 0) + 1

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
        proc_name_by_id = {p.id: p.name for p in proc_defs}
        proc_vals = list(
            (
                await session.execute(
                    select(BatchProcessParam).where(
                        BatchProcessParam.batch_id.in_(batch_ids),
                        BatchProcessParam.tenant_id == current_user.tenant_id,
                    )
                )
            ).scalars()
        )
        for pv in proc_vals:
            pname = proc_name_by_id.get(pv.param_def_id, str(pv.param_def_id))
            total_by_col[pname] = total_by_col.get(pname, 0) + 1
            if pv.is_missing:
                missing_by_col[pname] = missing_by_col.get(pname, 0) + 1

    missing_ratio_by_column: dict[str, float] = {
        col: round(missing_by_col.get(col, 0) / cnt, 4) if cnt > 0 else 0.0
        for col, cnt in total_by_col.items()
    }

    audit_rows = (
        await session.execute(
            select(SynonymAuditLog, Ingredient)
            .join(Ingredient, Ingredient.id == SynonymAuditLog.canonical_ingredient_id)
            .where(
                SynonymAuditLog.project_id == project_id,
                SynonymAuditLog.tenant_id == current_user.tenant_id,
            )
            .order_by(SynonymAuditLog.created_at.desc())
        )
    ).all()

    synonym_audit = [
        SynonymAuditItem(
            id=log.id,
            raw_name=log.raw_name,
            canonical_ingredient_id=log.canonical_ingredient_id,
            canonical_code=ing.canonical_code,
            canonical_name=ing.canonical_name,
            match_method=log.match_method,
            confidence=log.confidence,
            created_at=log.created_at,
        )
        for log, ing in audit_rows
    ]

    return EtlSummaryOut(
        total_batches=total_batches,
        failed_spec_batches=failed_spec_batches,
        mass_balance_error_count=mass_balance_error_count,
        outlier_suspect_count=outlier_suspect_count,
        censored_value_count=censored_count,
        excluded_from_training_count=excluded_count,
        missing_ratio_by_column=missing_ratio_by_column,
        synonym_audit=synonym_audit,
    )
