"""Multi-objective optimization, Candidate Passport export, and Active Learning routes (Stage 3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
from collections import OrderedDict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO
from statistics import median
from typing import Annotated, Any, Literal, cast
from uuid import UUID

import openpyxl
from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile, status
from ml_core.contracts.errors import ComputeBackendError
from ml_core.formulation.doe import generate_cold_start_doe
from ml_core.formulation.what_if import (
    FormulationWhatIfModel,
    fit_what_if_model,
    predict_single_what_if,
)
from ml_core.schemas.common import OptimizationDirection
from ml_core.schemas.formulation import (
    DoeRequest,
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    ProcessParamBoundsSchema,
    RatioConstraintSchema,
    TargetSpecSchema,
    compute_cost_per_ton,
)
from ml_core.schemas.passport import PASSPORT_XLSX_SHEETS
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    ActiveLearningFeedbackItemCreate,
    ActiveLearningFeedbackOut,
    ActiveLearningFeedbackRequest,
    ComputeBackendMode,
    DoeExperimentPointOut,
    DoeGenerateRequest,
    DoeGenerateResponse,
    GoalComplianceStatus,
    JobStatus,
    OodStatus,
    OptimizationCandidateOut,
    OptimizationRunAcceptedOut,
    OptimizationRunCreate,
    OptimizationRunDetailOut,
    OptimizationRunSummaryOut,
    ParetoPointOut,
    PredictionIntervalOut,
    RetrotestMetricOut,
    WhatIfPredictRequest,
    WhatIfPredictResponse,
    WhatIfPropertyPredictionOut,
)
from app.api.v1.passport_export import (
    PassportIngredientSpec,
    PassportTargetSpec,
    build_batch_sheet_xlsx,
    build_doe_logbook_xlsx,
    build_passport_pdf,
    build_passport_xlsx,
)
from app.core.config import get_settings
from app.db.models import (
    BackgroundJob,
    BatchIngredient,
    BatchProcessParam,
    BatchProperty,
    ExperimentBatch,
    ForbiddenIngredientPair,
    Ingredient,
    IngredientGroupConstraint,
    IngredientRatioConstraint,
    OptimizationCandidate,
    OptimizationRun,
    ProcessParamDefinition,
    Project,
    RetrotestRun,
    TargetSpec,
)
from app.db.rls import set_tenant_context
from app.etl.cleaner import parse_date_value, parse_numeric_value
from app.etl.synonyms import normalize_synonym_text
from app.etl.validators import TargetLimitCheck, check_ingredient_bounds, evaluate_passed_spec
from app.workers.dispatch import dispatch_celery_task
from app.workers.ml_tasks import run_optimization_task

router = APIRouter(prefix="/projects/{project_id}", tags=["optimizations"])

_MIN_TRAINING_BATCHES = 5
_MIN_TARGET_OBSERVATIONS = 3
_FOUR_DP = Decimal("0.0001")
_TWO_DP = Decimal("0.01")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

_WHAT_IF_CACHE_MAX_SIZE = 32
_WHAT_IF_CACHE_LOCK = threading.Lock()
_WHAT_IF_MODEL_CACHE: OrderedDict[tuple[str, str, str, float], FormulationWhatIfModel] = (
    OrderedDict()
)


def _get_cached_what_if_model(
    cache_key: tuple[str, str, str, float],
) -> FormulationWhatIfModel | None:
    with _WHAT_IF_CACHE_LOCK:
        model = _WHAT_IF_MODEL_CACHE.get(cache_key)
        if model is not None:
            _WHAT_IF_MODEL_CACHE.move_to_end(cache_key)
        return model


def _store_cached_what_if_model(
    cache_key: tuple[str, str, str, float],
    model: FormulationWhatIfModel,
) -> None:
    with _WHAT_IF_CACHE_LOCK:
        _WHAT_IF_MODEL_CACHE[cache_key] = model
        _WHAT_IF_MODEL_CACHE.move_to_end(cache_key)
        while len(_WHAT_IF_MODEL_CACHE) > _WHAT_IF_CACHE_MAX_SIZE:
            _WHAT_IF_MODEL_CACHE.popitem(last=False)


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


async def _get_optimization_run_or_404(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    run_id: UUID,
) -> OptimizationRun:
    run = (
        await session.execute(
            select(OptimizationRun)
            .options(selectinload(OptimizationRun.candidates))
            .where(
                OptimizationRun.id == run_id,
                OptimizationRun.project_id == project_id,
                OptimizationRun.tenant_id == tenant_id,
            )
        )
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Optimization run not found.",
        )
    return run


def _serialize_candidate(cand: OptimizationCandidate) -> OptimizationCandidateOut:
    preds: dict[str, PredictionIntervalOut] = {}
    feature_contributions: dict[str, dict[str, float]] = {}
    raw_preds = cand.predictions_json if isinstance(cand.predictions_json, dict) else {}
    for prop_name, iv_raw in raw_preds.items():
        if isinstance(iv_raw, dict):
            preds[prop_name] = PredictionIntervalOut(
                y_hat=float(iv_raw["y_hat"]),
                y_low=float(iv_raw["y_low"]),
                y_high=float(iv_raw["y_high"]),
                alpha=float(iv_raw.get("alpha", 0.10)),
            )
            raw_fc = iv_raw.get("feature_contributions")
            if isinstance(raw_fc, dict):
                feature_contributions[prop_name] = {
                    str(code): float(val) for code, val in raw_fc.items()
                }

    raw_comp = cand.compliance_json if isinstance(cand.compliance_json, dict) else {}
    compliance: dict[str, GoalComplianceStatus] = {
        prop: cast(GoalComplianceStatus, "PASS" if str(val) == "PASS" else "RISK")
        for prop, val in raw_comp.items()
    }

    raw_shares = (
        cand.ingredient_shares_json if isinstance(cand.ingredient_shares_json, dict) else {}
    )
    raw_proc = cand.process_params_json if isinstance(cand.process_params_json, dict) else {}

    return OptimizationCandidateOut(
        id=cand.id,
        rank=int(cand.rank),
        candidate_code=cand.candidate_code,
        ingredient_shares={str(k): float(v) for k, v in raw_shares.items()},
        mass_sum_pct=float(cand.mass_sum_pct),
        process_params={str(k): float(v) for k, v in raw_proc.items()},
        predictions=preds,
        compliance=compliance,
        cost_per_ton_rub=float(cand.cost_per_ton_rub),
        savings_rub_per_ton=(
            float(cand.savings_rub_per_ton) if cand.savings_rub_per_ton is not None else None
        ),
        savings_pct=float(cand.savings_pct) if cand.savings_pct is not None else None,
        ood_status=cast(OodStatus, cand.ood_status),
        ood_distance=float(cand.ood_distance),
        feedback_batch_id=cand.feedback_batch_id,
        feature_contributions=feature_contributions,
    )


def _infer_actual_engine(model_version: str | None) -> str | None:
    """Deterministically infer actual_engine for older runs lacking BackgroundJob metadata."""
    if not model_version:
        return None
    lowered = model_version.lower()
    has_tabpfn = "tabpfn" in lowered
    has_botorch = "botorch" in lowered or "qnehvi" in lowered
    if has_tabpfn and has_botorch:
        return "tabpfn_v2_botorch_qnehvi_gpu"
    if has_botorch:
        return "catboost_botorch_qnehvi_gpu"
    if has_tabpfn:
        return "tabpfn_v2_pareto_gpu"
    return "catboost_pareto_cpu"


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
    run: OptimizationRun,
    *,
    actual_engine: str | None = None,
) -> OptimizationRunSummaryOut:
    candidates = list(run.candidates)
    feedback_count = sum(1 for c in candidates if c.feedback_batch_id is not None)
    resolved_engine = actual_engine or _infer_actual_engine(run.model_version)

    best_savings_rub: float | None = None
    best_savings_pct: float | None = None
    cands_with_savings = [c for c in candidates if c.savings_rub_per_ton is not None]
    if cands_with_savings:
        passing_cands = [
            c
            for c in cands_with_savings
            if isinstance(c.compliance_json, dict)
            and all(str(v) == "PASS" for v in c.compliance_json.values())
        ]
        pool_for_best = passing_cands if passing_cands else cands_with_savings
        best_cand = max(
            pool_for_best,
            key=lambda c: float(c.savings_rub_per_ton or 0.0),
        )
        if best_cand.savings_rub_per_ton is not None:
            best_savings_rub = float(best_cand.savings_rub_per_ton)
        if best_cand.savings_pct is not None:
            best_savings_pct = float(best_cand.savings_pct)

    return OptimizationRunSummaryOut(
        id=run.id,
        project_id=run.project_id,
        job_id=run.job_id,
        retrotest_run_id=run.retrotest_run_id,
        parent_run_id=run.parent_run_id,
        iteration_number=int(run.iteration_number),
        baseline_batch_id=run.baseline_batch_id,
        baseline_cost_per_ton_rub=(
            float(run.baseline_cost_per_ton_rub)
            if run.baseline_cost_per_ton_rub is not None
            else None
        ),
        n_candidates=int(run.n_candidates),
        alpha=float(run.alpha),
        compute_backend=cast(ComputeBackendMode, run.compute_backend),
        actual_engine=resolved_engine,
        model_version=run.model_version,
        status=cast(JobStatus, run.status),
        n_training_samples=int(run.n_training_samples),
        candidate_count=len(candidates),
        feedback_count=feedback_count,
        best_savings_rub_per_ton=best_savings_rub,
        best_savings_pct=best_savings_pct,
        error_message=run.error_message,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


def _serialize_detail(
    run: OptimizationRun,
    *,
    retrotest_run: RetrotestRun | None,
    actual_engine: str | None = None,
) -> OptimizationRunDetailOut:
    summary = _serialize_summary(run, actual_engine=actual_engine)
    sorted_cands = sorted(run.candidates, key=lambda c: c.rank)
    candidates_out = [_serialize_candidate(c) for c in sorted_cands]

    raw_pareto = run.pareto_points_json if isinstance(run.pareto_points_json, list) else []
    pareto_points = [ParetoPointOut.model_validate(pt) for pt in raw_pareto]

    retrotest_metrics: list[RetrotestMetricOut] = []
    if retrotest_run is not None and isinstance(retrotest_run.metrics_json, list):
        retrotest_metrics = [
            RetrotestMetricOut.model_validate(m) for m in retrotest_run.metrics_json
        ]

    warnings_list = [str(w) for w in (run.warnings_json or [])]

    return OptimizationRunDetailOut(
        **summary.model_dump(),
        warnings=warnings_list,
        pareto_points=pareto_points,
        candidates=candidates_out,
        retrotest_metrics=retrotest_metrics,
        primary_property_name=run.primary_property_name,
    )


def _is_finite_prop(prop: BatchProperty | None) -> bool:
    return (
        prop is not None
        and not prop.is_missing
        and prop.value is not None
        and math.isfinite(float(prop.value))
    )


def _compute_batch_cost_float(
    batch: ExperimentBatch,
    *,
    code_by_ing_id: dict[UUID, str],
    prices_by_code: dict[str, float],
) -> float | None:
    if batch.cost_per_ton_rub is not None:
        val = float(batch.cost_per_ton_rub)
        if math.isfinite(val) and val >= 0.0:
            return val

    shares: dict[str, float] = {}
    for bi in batch.ingredients:
        code = code_by_ing_id.get(bi.ingredient_id)
        if code:
            shares[code] = shares.get(code, 0.0) + float(bi.effective_share_pct)
    if not shares or any(code not in prices_by_code for code in shares):
        return None
    return round(compute_cost_per_ton(shares, prices_by_code), 2)


def _extract_batch_property_value(
    batch: ExperimentBatch,
    property_name: str | None,
) -> float | None:
    if property_name is None:
        return None
    for prop in batch.properties:
        if prop.property_name == property_name and _is_finite_prop(prop):
            if prop.value is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Unexpected null property value for '{property_name}'.",
                )
            return float(prop.value)
    return None


async def _launch_optimization_run(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_id: UUID,
    project: Project,
    payload: OptimizationRunCreate,
) -> OptimizationRunAcceptedOut:
    """Validate data, construct de-identified OptimizeRequest, and dispatch to gpu_compute."""
    project_id = project.id

    # 1. Load ingredients, constraints, targets, process defs, and batches
    ingredients = list(
        (
            await session.execute(
                select(Ingredient)
                .where(Ingredient.project_id == project_id, Ingredient.tenant_id == tenant_id)
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    if not ingredients:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Каталог сырья проекта пуст — сначала загрузите прайс-лист и границы сырья "
                "(Project has no ingredients configured)."
            ),
        )
    code_by_ing_id = {ing.id: ing.canonical_code for ing in ingredients}
    prices_by_code = {ing.canonical_code: float(ing.price_rub_per_kg) for ing in ingredients}

    forbidden_pairs_db = list(
        (
            await session.execute(
                select(ForbiddenIngredientPair).where(
                    ForbiddenIngredientPair.project_id == project_id,
                    ForbiddenIngredientPair.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    group_constraints_db = list(
        (
            await session.execute(
                select(IngredientGroupConstraint).where(
                    IngredientGroupConstraint.project_id == project_id,
                    IngredientGroupConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    ratio_constraints_db = list(
        (
            await session.execute(
                select(IngredientRatioConstraint).where(
                    IngredientRatioConstraint.project_id == project_id,
                    IngredientRatioConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    target_specs_db = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(TargetSpec.project_id == project_id, TargetSpec.tenant_id == tenant_id)
                .order_by(TargetSpec.is_cost_target.asc(), TargetSpec.property_name.asc())
            )
        ).scalars()
    )
    proc_defs_db = list(
        (
            await session.execute(
                select(ProcessParamDefinition)
                .where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == tenant_id,
                )
                .order_by(ProcessParamDefinition.name.asc())
            )
        ).scalars()
    )
    name_by_proc_id = {p.id: p.name for p in proc_defs_db}

    all_batches = list(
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
                    ExperimentBatch.tenant_id == tenant_id,
                )
                .order_by(ExperimentBatch.created_at.asc(), ExperimentBatch.batch_code.asc())
            )
        ).scalars()
    )

    usable_batches = [
        batch
        for batch in all_batches
        if not batch.excluded_from_training
        and not (payload.exclude_mass_balance_errors and batch.mass_balance_error)
    ]
    if len(usable_batches) < _MIN_TRAINING_BATCHES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Недостаточно замесов для оптимизации: доступно {len(usable_batches)}, "
                f"требуется минимум {_MIN_TRAINING_BATCHES} "
                f"(At least {_MIN_TRAINING_BATCHES} usable training batches are required)."
            ),
        )

    if not target_specs_db:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "В проекте не заданы целевые свойства ГОСТ/ТУ (TargetSpecs) "
                "(Project must define at least one TargetSpec before optimization)."
            ),
        )

    # 2. Filter valid targets (keep cost targets + non-cost targets with >= 3 finite observations)
    obs_counts: dict[str, int] = {}
    for batch in usable_batches:
        for prop in batch.properties:
            if _is_finite_prop(prop):
                obs_counts[prop.property_name] = obs_counts.get(prop.property_name, 0) + 1

    valid_target_schemas: list[TargetSpecSchema] = []
    non_cost_target_names: list[str] = []
    for ts in target_specs_db:
        if ts.is_cost_target:
            valid_target_schemas.append(
                TargetSpecSchema(
                    property_name=ts.property_name,
                    unit=ts.unit,
                    min_limit=ts.min_limit,
                    max_limit=ts.max_limit,
                    direction=OptimizationDirection(ts.direction),
                    is_cost_target=True,
                )
            )
        elif obs_counts.get(ts.property_name, 0) >= _MIN_TARGET_OBSERVATIONS:
            valid_target_schemas.append(
                TargetSpecSchema(
                    property_name=ts.property_name,
                    unit=ts.unit,
                    min_limit=ts.min_limit,
                    max_limit=ts.max_limit,
                    direction=OptimizationDirection(ts.direction),
                    is_cost_target=False,
                )
            )
            non_cost_target_names.append(ts.property_name)

    if not non_cost_target_names:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Ни одно целевое свойство (кроме себестоимости) не имеет >= 3 числовых замеров "
                "(At least one non-cost target property requires >= 3 finite observations)."
            ),
        )

    # 3. Resolve primary_property_name
    resolved_primary: str
    if payload.primary_property_name is not None:
        if payload.primary_property_name not in non_cost_target_names:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Ключевое свойство '{payload.primary_property_name}' отсутствует среди "
                    f"доступных целевых свойств: {non_cost_target_names}."
                ),
            )
        resolved_primary = payload.primary_property_name
    else:
        directional = [
            t.property_name
            for t in valid_target_schemas
            if not t.is_cost_target
            and t.direction in {OptimizationDirection.MAXIMIZE, OptimizationDirection.MINIMIZE}
        ]
        resolved_primary = directional[0] if directional else non_cost_target_names[0]

    # 4. Resolve iteration_number and parent_run_id
    parent_run: OptimizationRun | None = None
    if payload.parent_run_id is not None:
        parent_run = (
            await session.execute(
                select(OptimizationRun).where(
                    OptimizationRun.id == payload.parent_run_id,
                    OptimizationRun.project_id == project_id,
                    OptimizationRun.tenant_id == tenant_id,
                )
            )
        ).scalar_one_or_none()
        if parent_run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Parent optimization run not found.",
            )
        iteration_number = int(parent_run.iteration_number) + 1
    else:
        max_iter = (
            await session.execute(
                select(func.max(OptimizationRun.iteration_number)).where(
                    OptimizationRun.project_id == project_id,
                    OptimizationRun.tenant_id == tenant_id,
                )
            )
        ).scalar_one()
        iteration_number = int(max_iter or 0) + 1

    # 5. Resolve linked RetrotestRun (explicit or latest SUCCEEDED)
    resolved_retrotest_id: UUID | None = None
    if payload.retrotest_run_id is not None:
        rt_run = (
            await session.execute(
                select(RetrotestRun).where(
                    RetrotestRun.id == payload.retrotest_run_id,
                    RetrotestRun.project_id == project_id,
                    RetrotestRun.tenant_id == tenant_id,
                )
            )
        ).scalar_one_or_none()
        if rt_run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Linked retrotest run not found.",
            )
        resolved_retrotest_id = rt_run.id
    else:
        latest_rt = (
            await session.execute(
                select(RetrotestRun)
                .where(
                    RetrotestRun.project_id == project_id,
                    RetrotestRun.tenant_id == tenant_id,
                    RetrotestRun.status == "SUCCEEDED",
                )
                .order_by(RetrotestRun.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if latest_rt is not None:
            resolved_retrotest_id = latest_rt.id

    # 6. Resolve baseline_batch_id, baseline_cost_per_ton_rub, baseline_property_value
    resolved_baseline_batch_id: UUID | None = None
    resolved_baseline_cost: float | None = None
    resolved_baseline_prop: float | None = None

    if payload.baseline_batch_id is not None:
        base_batch = next(
            (b for b in all_batches if b.id == payload.baseline_batch_id),
            None,
        )
        if base_batch is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Baseline experiment batch not found in project.",
            )
        resolved_baseline_batch_id = base_batch.id
        resolved_baseline_cost = (
            float(payload.baseline_cost_per_ton_rub)
            if payload.baseline_cost_per_ton_rub is not None
            else _compute_batch_cost_float(
                base_batch,
                code_by_ing_id=code_by_ing_id,
                prices_by_code=prices_by_code,
            )
        )
        resolved_baseline_prop = _extract_batch_property_value(base_batch, resolved_primary)
    elif payload.baseline_cost_per_ton_rub is not None:
        resolved_baseline_cost = float(payload.baseline_cost_per_ton_rub)
        passing_props = [
            v
            for b in usable_batches
            if b.passed_spec is True
            and (v := _extract_batch_property_value(b, resolved_primary)) is not None
        ]
        if passing_props:
            resolved_baseline_prop = float(median(passing_props))
    else:
        passing_batches = [b for b in usable_batches if b.passed_spec is True]
        passing_batches.sort(
            key=lambda b: (b.experiment_date or date.min, b.created_at),
            reverse=True,
        )
        for cand_base in passing_batches:
            b_cost = _compute_batch_cost_float(
                cand_base,
                code_by_ing_id=code_by_ing_id,
                prices_by_code=prices_by_code,
            )
            if b_cost is not None:
                resolved_baseline_batch_id = cand_base.id
                resolved_baseline_cost = b_cost
                resolved_baseline_prop = _extract_batch_property_value(cand_base, resolved_primary)
                break

        if resolved_baseline_cost is None:
            hist_costs = [
                c
                for b in usable_batches
                if (
                    c := _compute_batch_cost_float(
                        b,
                        code_by_ing_id=code_by_ing_id,
                        prices_by_code=prices_by_code,
                    )
                )
                is not None
            ]
            if hist_costs:
                resolved_baseline_cost = round(float(median(hist_costs)), 2)
            hist_props = [
                v
                for b in usable_batches
                if (v := _extract_batch_property_value(b, resolved_primary)) is not None
            ]
            if hist_props:
                resolved_baseline_prop = float(median(hist_props))

    # 7. Build strictly de-identified OptimizeRequest (ZERO PII!)
    ing_schemas = [
        IngredientConstraintSchema(
            canonical_code=ing.canonical_code,
            price_rub_per_kg=float(ing.price_rub_per_kg),
            min_pct=float(ing.min_pct),
            max_pct=float(ing.max_pct),
            category=ing.category,
            is_import_replaced=bool(ing.is_import_replaced),
            properties={
                str(k): float(v)
                for k, v in (
                    ing.properties_json.items() if isinstance(ing.properties_json, dict) else ()
                )
            },
        )
        for ing in ingredients
    ]

    forbidden_schemas: list[ForbiddenPairSchema] = []
    seen_pairs: set[tuple[str, str]] = set()
    for fp in forbidden_pairs_db:
        code_a = code_by_ing_id.get(fp.ingredient_a_id)
        code_b = code_by_ing_id.get(fp.ingredient_b_id)
        if code_a and code_b and code_a != code_b:
            pair_key = (min(code_a, code_b), max(code_a, code_b))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                forbidden_schemas.append(
                    ForbiddenPairSchema(
                        ingredient_a_code=pair_key[0],
                        ingredient_b_code=pair_key[1],
                    )
                )

    group_schemas: list[GroupConstraintSchema] = []
    for gc in group_constraints_db:
        codes_in_group: list[str] = []
        if gc.ingredient_ids:
            codes_in_group = [
                code_by_ing_id[iid] for iid in gc.ingredient_ids if iid in code_by_ing_id
            ]
        elif gc.category:
            codes_in_group = [
                ing.canonical_code for ing in ingredients if ing.category == gc.category
            ]
        deduped_codes = list(dict.fromkeys(codes_in_group))
        if deduped_codes:
            group_schemas.append(
                GroupConstraintSchema(
                    name=gc.name,
                    ingredient_codes=deduped_codes,
                    min_sum_pct=float(gc.min_sum_pct),
                    max_sum_pct=float(gc.max_sum_pct),
                )
            )

    ratio_schemas: list[RatioConstraintSchema] = []
    for rc in ratio_constraints_db:
        num_code = code_by_ing_id.get(rc.numerator_ingredient_id)
        den_code = code_by_ing_id.get(rc.denominator_ingredient_id)
        if num_code and den_code and num_code != den_code:
            ratio_schemas.append(
                RatioConstraintSchema(
                    name=rc.name,
                    numerator_code=num_code,
                    denominator_code=den_code,
                    min_ratio=float(rc.min_ratio) if rc.min_ratio is not None else None,
                    max_ratio=float(rc.max_ratio) if rc.max_ratio is not None else None,
                )
            )

    proc_bounds_schemas = [
        ProcessParamBoundsSchema(
            name=p.name,
            min_value=p.min_value,
            max_value=p.max_value,
            unit=p.unit,
        )
        for p in proc_defs_db
    ]

    non_cost_set = set(non_cost_target_names)
    historical_samples: list[FormulationSampleSchema] = []
    for sample_idx, batch in enumerate(usable_batches):
        shares_map: dict[str, float] = {}
        for bi in batch.ingredients:
            code = code_by_ing_id.get(bi.ingredient_id)
            if code:
                shares_map[code] = shares_map.get(code, 0.0) + float(bi.effective_share_pct)

        proc_map: dict[str, float | None] = {}
        for bp in batch.process_params:
            pname = name_by_proc_id.get(bp.param_def_id)
            if pname:
                if bp.is_missing or bp.value is None or not math.isfinite(float(bp.value)):
                    proc_map[pname] = None
                else:
                    proc_map[pname] = float(bp.value)

        targets_map: dict[str, float | None] = {}
        for prop in batch.properties:
            if prop.property_name in non_cost_set:
                if _is_finite_prop(prop):
                    if prop.value is None:
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=f"Unexpected null property value for '{prop.property_name}'.",
                        )
                    targets_map[prop.property_name] = float(prop.value)
                else:
                    targets_map[prop.property_name] = None

        mass_sum = (
            float(batch.mass_sum_pct)
            if batch.mass_sum_pct is not None
            else float(sum(shares_map.values()))
        )
        historical_samples.append(
            FormulationSampleSchema(
                sample_index=sample_idx,
                experiment_date=batch.experiment_date,
                ingredient_shares=shares_map,
                process_params=proc_map,
                targets=targets_map,
                mass_sum_pct=max(0.0, mass_sum),
                mass_balance_error=bool(batch.mass_balance_error),
                outlier_suspect=bool(batch.outlier_suspect),
                passed_spec=batch.passed_spec,
            )
        )

    candidate_prefix = (
        "FS-2026" if iteration_number == 1 else f"FS-2026-I{iteration_number}"
    )

    baseline_shares_map: dict[str, float] | None = None
    baseline_proc_map: dict[str, float | None] | None = None
    if resolved_baseline_batch_id is not None:
        base_obj = next((b for b in usable_batches if b.id == resolved_baseline_batch_id), None)
        if base_obj is not None:
            b_shares: dict[str, float] = {}
            for bi in base_obj.ingredients:
                code = code_by_ing_id.get(bi.ingredient_id)
                if code:
                    b_shares[code] = b_shares.get(code, 0.0) + float(bi.effective_share_pct)
            if b_shares:
                baseline_shares_map = b_shares
            b_proc: dict[str, float | None] = {}
            for bp in base_obj.process_params:
                pname = name_by_proc_id.get(bp.param_def_id)
                if pname:
                    if bp.is_missing or bp.value is None or not math.isfinite(float(bp.value)):
                        b_proc[pname] = None
                    else:
                        b_proc[pname] = float(bp.value)
            if b_proc:
                baseline_proc_map = b_proc

    try:
        optimize_req = OptimizeRequest(
            ingredients=ing_schemas,
            forbidden_pairs=forbidden_schemas,
            group_constraints=group_schemas,
            ratio_constraints=ratio_schemas,
            targets=valid_target_schemas,
            historical_samples=historical_samples,
            baseline_cost_per_ton_rub=resolved_baseline_cost,
            baseline_ingredient_shares=baseline_shares_map,
            baseline_process_params=baseline_proc_map,
            n_candidates=payload.n_candidates,
            alpha=payload.alpha,
            mass_balance_epsilon=float(project.mass_balance_epsilon),
            process_param_bounds=proc_bounds_schemas,
            random_seed=42 + iteration_number - 1,
            candidate_id_prefix=candidate_prefix,
            primary_property_name=resolved_primary,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Ошибка валидации ограничений оптимизации "
                f"(Optimization constraints validation failed): {exc}"
            ),
        ) from exc

    settings = get_settings()

    job = BackgroundJob(
        tenant_id=tenant_id,
        project_id=project_id,
        queue_name="gpu_compute",
        job_type="formulation_optimize",
        status="PENDING",
        progress_pct=0,
        created_by=user_id,
    )
    session.add(job)
    await session.flush()

    run = OptimizationRun(
        tenant_id=tenant_id,
        project_id=project_id,
        job_id=job.id,
        retrotest_run_id=resolved_retrotest_id,
        parent_run_id=parent_run.id if parent_run is not None else None,
        iteration_number=iteration_number,
        baseline_batch_id=resolved_baseline_batch_id,
        baseline_cost_per_ton_rub=resolved_baseline_cost,
        baseline_property_value=resolved_baseline_prop,
        primary_property_name=resolved_primary,
        n_candidates=payload.n_candidates,
        alpha=payload.alpha,
        compute_backend=settings.compute_backend,
        status="PENDING",
        n_training_samples=len(historical_samples),
        created_by=user_id,
    )
    session.add(run)
    await session.flush()
    job_id = job.id
    run_id = run.id
    await session.commit()

    try:
        async_result = await dispatch_celery_task(
            run_optimization_task,
            kwargs={
                "tenant_id": str(tenant_id),
                "project_id": str(project_id),
                "job_id": str(job_id),
                "run_id": str(run_id),
                "optimize_payload": optimize_req.model_dump(mode="json"),
                "primary_property_name": resolved_primary,
                "baseline_property_value": resolved_baseline_prop,
            },
            queue="gpu_compute",
        )
    except Exception as exc:
        session.expire_all()
        await set_tenant_context(session, tenant_id)
        failed_job = (
            await session.execute(
                select(BackgroundJob).where(
                    BackgroundJob.id == job_id,
                    BackgroundJob.tenant_id == tenant_id,
                )
            )
        ).scalar_one_or_none()
        if failed_job is not None:
            failed_job.status = "FAILED"
            failed_job.error_message = str(exc)
        failed_run = (
            await session.execute(
                select(OptimizationRun).where(
                    OptimizationRun.id == run_id,
                    OptimizationRun.tenant_id == tenant_id,
                )
            )
        ).scalar_one_or_none()
        if failed_run is not None:
            failed_run.status = "FAILED"
            failed_run.error_message = str(exc)
        await session.commit()
        if isinstance(exc, (ComputeBackendError, ValueError)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Не удалось выполнить оптимизацию при заданных ограничениях: {exc}",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Task queue unavailable: {exc}",
        ) from exc
    task_id = str(async_result.id) if async_result.id is not None else None

    # Re-bind PG RLS context and expire identity map after commit / eager execution
    session.expire_all()
    await set_tenant_context(session, tenant_id)
    refreshed_job = (
        await session.execute(
            select(BackgroundJob).where(
                BackgroundJob.id == job_id,
                BackgroundJob.tenant_id == tenant_id,
            )
        )
    ).scalar_one()
    refreshed_job.celery_task_id = task_id

    refreshed_run = (
        await session.execute(
            select(OptimizationRun).where(
                OptimizationRun.id == run_id,
                OptimizationRun.tenant_id == tenant_id,
            )
        )
    ).scalar_one()
    await session.flush()

    return OptimizationRunAcceptedOut(
        run_id=refreshed_run.id,
        job_id=refreshed_job.id,
        celery_task_id=task_id,
        queue="gpu_compute",
        status=cast(JobStatus, refreshed_run.status),
        iteration_number=int(refreshed_run.iteration_number),
    )


@router.post(
    "/optimizations",
    response_model=OptimizationRunAcceptedOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_optimization_run(
    project_id: UUID,
    payload: OptimizationRunCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> OptimizationRunAcceptedOut:
    """Launch multi-objective Pareto formulation optimization on the gpu_compute queue."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    return await _launch_optimization_run(
        session,
        tenant_id=current_user.tenant_id,
        user_id=current_user.id,
        project=project,
        payload=payload,
    )


@router.get("/optimizations", response_model=list[OptimizationRunSummaryOut])
async def list_optimization_runs(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[OptimizationRunSummaryOut]:
    """List optimization runs for a project ordered newest-first."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    runs = list(
        (
            await session.execute(
                select(OptimizationRun)
                .options(selectinload(OptimizationRun.candidates))
                .where(
                    OptimizationRun.project_id == project_id,
                    OptimizationRun.tenant_id == current_user.tenant_id,
                )
                .order_by(
                    OptimizationRun.created_at.desc(),
                    OptimizationRun.iteration_number.desc(),
                )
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


@router.get("/optimizations/{run_id}", response_model=OptimizationRunDetailOut)
async def get_optimization_run(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> OptimizationRunDetailOut:
    """Fetch optimization run detail with ranked candidates, Pareto points, and metrics."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    run = await _get_optimization_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    retrotest_run: RetrotestRun | None = None
    if run.retrotest_run_id is not None:
        retrotest_run = (
            await session.execute(
                select(RetrotestRun).where(
                    RetrotestRun.id == run.retrotest_run_id,
                    RetrotestRun.tenant_id == current_user.tenant_id,
                )
            )
        ).scalar_one_or_none()
    engine_by_job = await _load_actual_engines_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    actual_engine = engine_by_job.get(run.job_id) if run.job_id is not None else None
    return _serialize_detail(run, retrotest_run=retrotest_run, actual_engine=actual_engine)


@router.get("/optimizations/{run_id}/passport")
async def export_candidate_passport(
    project_id: UUID,
    run_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    export_format: Annotated[Literal["pdf", "xlsx"], Query(alias="format")] = "pdf",
) -> Response:
    """Export air-gapped Candidate Passport (PDF with vector Pareto chart or 3-sheet live XLSX)."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    run = await _get_optimization_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    if run.status != "SUCCEEDED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Паспорт кандидатов доступен только для завершенных запусков оптимизации "
                f"(текущий статус: {run.status})."
            ),
        )

    retrotest_run: RetrotestRun | None = None
    if run.retrotest_run_id is not None:
        retrotest_run = (
            await session.execute(
                select(RetrotestRun).where(
                    RetrotestRun.id == run.retrotest_run_id,
                    RetrotestRun.tenant_id == current_user.tenant_id,
                )
            )
        ).scalar_one_or_none()

    engine_by_job = await _load_actual_engines_by_job_id(
        session,
        tenant_id=current_user.tenant_id,
        job_ids=[run.job_id] if run.job_id is not None else [],
    )
    actual_engine = engine_by_job.get(run.job_id) if run.job_id is not None else None
    detail = _serialize_detail(run, retrotest_run=retrotest_run, actual_engine=actual_engine)

    ingredients_db = list(
        (
            await session.execute(
                select(Ingredient)
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    ing_specs = [
        PassportIngredientSpec(
            canonical_code=ing.canonical_code,
            canonical_name=ing.canonical_name,
            category=ing.category,
            price_rub_per_kg=float(ing.price_rub_per_kg),
            min_pct=float(ing.min_pct),
            max_pct=float(ing.max_pct),
            is_import_replaced=bool(ing.is_import_replaced),
        )
        for ing in ingredients_db
    ]

    targets_db = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(
                    TargetSpec.project_id == project_id,
                    TargetSpec.tenant_id == current_user.tenant_id,
                )
                .order_by(TargetSpec.is_cost_target.asc(), TargetSpec.property_name.asc())
            )
        ).scalars()
    )
    target_specs = [
        PassportTargetSpec(
            property_name=t.property_name,
            unit=t.unit,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            direction=t.direction,
            is_cost_target=bool(t.is_cost_target),
        )
        for t in targets_db
    ]

    filename_base = f"passport_iter{run.iteration_number}_{str(run.id)[:8]}"

    if export_format == "xlsx":
        xlsx_bytes = build_passport_xlsx(
            project_name=project.name,
            vertical=project.vertical,
            detail=detail,
            ingredients=ing_specs,
            targets=target_specs,
        )
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="{filename_base}.xlsx"',
            },
        )

    # Extract actual-vs-predicted pairs for PDF trust block mini-charts if available
    retrotest_points: dict[str, list[tuple[float, float]]] | None = None
    if retrotest_run is not None and isinstance(retrotest_run.predictions_json, dict):
        parsed_pts: dict[str, list[tuple[float, float]]] = {}
        for prop_name, raw_list in retrotest_run.predictions_json.items():
            if not isinstance(raw_list, list):
                continue
            pairs: list[tuple[float, float]] = []
            for pt in raw_list:
                if not isinstance(pt, dict):
                    continue
                y_true = pt.get("y_true")
                y_pred_obj = pt.get("y_pred")
                if y_true is not None and isinstance(y_pred_obj, dict) and "y_hat" in y_pred_obj:
                    pairs.append((float(y_true), float(y_pred_obj["y_hat"])))
            if pairs:
                parsed_pts[str(prop_name)] = pairs
        if parsed_pts:
            retrotest_points = parsed_pts

    pdf_bytes = build_passport_pdf(
        project_name=project.name,
        vertical=project.vertical,
        detail=detail,
        ingredients=ing_specs,
        targets=target_specs,
        retrotest_points=retrotest_points,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename_base}.pdf"',
        },
    )


async def _record_feedback_items(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_id: UUID,
    project: Project,
    run: OptimizationRun,
    items: list[ActiveLearningFeedbackItemCreate],
    trigger_next_iteration: bool,
) -> ActiveLearningFeedbackOut:
    """Persist lab measurements as new ExperimentBatch records linked to source candidates."""
    if run.status != "SUCCEEDED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Загрузка результатов лабораторных испытаний доступна только для завершенного "
                f"запуска оптимизации (текущий статус: {run.status})."
            ),
        )

    cand_by_code = {c.candidate_code: c for c in run.candidates}
    cand_by_lower = {c.candidate_code.strip().lower(): c for c in run.candidates}

    ingredients_db = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project.id,
                    Ingredient.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    ing_by_code = {ing.canonical_code: ing for ing in ingredients_db}

    target_specs_db = list(
        (
            await session.execute(
                select(TargetSpec).where(
                    TargetSpec.project_id == project.id,
                    TargetSpec.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    spec_by_exact = {ts.property_name: ts for ts in target_specs_db}
    spec_by_norm = {normalize_synonym_text(ts.property_name): ts for ts in target_specs_db}
    target_limit_checks = [
        TargetLimitCheck(
            property_name=ts.property_name,
            min_limit=ts.min_limit,
            max_limit=ts.max_limit,
            is_cost_target=bool(ts.is_cost_target),
        )
        for ts in target_specs_db
    ]

    proc_defs_db = list(
        (
            await session.execute(
                select(ProcessParamDefinition).where(
                    ProcessParamDefinition.project_id == project.id,
                    ProcessParamDefinition.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    proc_by_exact = {p.name: p for p in proc_defs_db}
    proc_by_norm = {normalize_synonym_text(p.name): p for p in proc_defs_db}

    existing_codes = set(
        (
            await session.execute(
                select(ExperimentBatch.batch_code).where(
                    ExperimentBatch.project_id == project.id,
                    ExperimentBatch.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )

    created_batch_ids: list[UUID] = []
    linked_codes: list[str] = []

    for item in items:
        raw_code = item.candidate_code.strip()
        cand = cand_by_code.get(raw_code) or cand_by_lower.get(raw_code.lower())
        if cand is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Кандидат '{item.candidate_code}' не найден в запуске оптимизации {run.id}."
                ),
            )

        # Parse all measured property values using Stage 1 cleaner (commas, <limit, >limit, missing)
        parsed_props: list[tuple[str, TargetSpec | None, Any]] = []
        numeric_prop_values: dict[str, float | None] = {}
        for raw_prop_name, raw_val in item.measured_properties.items():
            matched_spec = spec_by_exact.get(raw_prop_name) or spec_by_norm.get(
                normalize_synonym_text(raw_prop_name)
            )
            canonical_prop_name = (
                matched_spec.property_name if matched_spec is not None else raw_prop_name.strip()
            )
            parsed = parse_numeric_value(raw_val)
            parsed_props.append((canonical_prop_name, matched_spec, parsed))
            numeric_prop_values[canonical_prop_name] = parsed.value

        passed_spec = evaluate_passed_spec(
            item.technologist_note,
            numeric_prop_values,
            target_limit_checks,
        )

        # Generate unique batch_code (e.g., FS-2026-001-LAB, FS-2026-001-LAB2)
        base_code = f"{cand.candidate_code}-LAB"
        batch_code = base_code
        suffix = 2
        while batch_code in existing_codes:
            batch_code = f"{base_code}{suffix}"
            suffix += 1
        existing_codes.add(batch_code)

        mass_sum_dec = Decimal(str(round(float(cand.mass_sum_pct), 4))).quantize(
            _FOUR_DP, rounding=ROUND_HALF_UP
        )
        cost_dec = Decimal(str(round(float(cand.cost_per_ton_rub), 2))).quantize(
            _TWO_DP, rounding=ROUND_HALF_UP
        )

        batch = ExperimentBatch(
            tenant_id=tenant_id,
            project_id=project.id,
            upload_id=None,
            source_candidate_id=cand.id,
            batch_code=batch_code,
            experiment_date=item.experiment_date or date.today(),
            mass_sum_pct=mass_sum_dec,
            mass_balance_error=False,
            mass_normalized=False,
            outlier_suspect=False,
            passed_spec=passed_spec,
            excluded_from_training=False,
            cost_per_ton_rub=cost_dec,
            technologist_note=item.technologist_note,
        )
        session.add(batch)
        await session.flush()

        # Persist candidate ingredient shares onto new ExperimentBatch
        shares_dict = (
            cand.ingredient_shares_json if isinstance(cand.ingredient_shares_json, dict) else {}
        )
        for ing_code, share_val in shares_dict.items():
            ing_obj = ing_by_code.get(str(ing_code))
            if ing_obj is None:
                continue
            share_dec = Decimal(str(round(float(share_val), 4))).quantize(
                _FOUR_DP, rounding=ROUND_HALF_UP
            )
            oob = check_ingredient_bounds(share_dec, ing_obj.min_pct, ing_obj.max_pct)
            session.add(
                BatchIngredient(
                    tenant_id=tenant_id,
                    batch_id=batch.id,
                    ingredient_id=ing_obj.id,
                    raw_share_pct=share_dec,
                    effective_share_pct=share_dec,
                    out_of_bounds_flag=oob,
                    raw_column_name=ing_obj.canonical_code,
                )
            )

        # Merge candidate recommended process params with any actual overrides from lab
        merged_proc: dict[str, float | None] = {}
        cand_proc = cand.process_params_json if isinstance(cand.process_params_json, dict) else {}
        for pname, pval in cand_proc.items():
            merged_proc[str(pname)] = float(pval)
        for pname, override_val in item.actual_process_params.items():
            if override_val is not None and math.isfinite(float(override_val)):
                merged_proc[str(pname)] = float(override_val)

        for pname, merged_val in merged_proc.items():
            pdef = proc_by_exact.get(pname) or proc_by_norm.get(normalize_synonym_text(pname))
            if pdef is None:
                pdef = ProcessParamDefinition(
                    tenant_id=tenant_id,
                    project_id=project.id,
                    name=pname,
                )
                session.add(pdef)
                await session.flush()
                proc_by_exact[pname] = pdef
                proc_by_norm[normalize_synonym_text(pname)] = pdef

            session.add(
                BatchProcessParam(
                    tenant_id=tenant_id,
                    batch_id=batch.id,
                    param_def_id=pdef.id,
                    value=merged_val,
                    raw_value=str(merged_val) if merged_val is not None else None,
                    is_missing=merged_val is None,
                )
            )

        # Persist measured properties
        for canonical_prop_name, matched_spec, parsed in parsed_props:
            session.add(
                BatchProperty(
                    tenant_id=tenant_id,
                    batch_id=batch.id,
                    target_spec_id=matched_spec.id if matched_spec is not None else None,
                    property_name=canonical_prop_name,
                    value=parsed.value,
                    raw_value=parsed.raw_value,
                    is_missing=parsed.is_missing,
                    censored_flag=parsed.censored_flag,
                    censored_limit=parsed.censored_limit,
                    outlier_suspect=False,
                )
            )

        cand.feedback_batch_id = batch.id
        created_batch_ids.append(batch.id)
        linked_codes.append(cand.candidate_code)

    await session.flush()

    next_run_out: OptimizationRunAcceptedOut | None = None
    if trigger_next_iteration:
        # Commit recorded lab batches first so next iteration queries them cleanly
        parent_run_id = run.id
        baseline_batch_id = run.baseline_batch_id
        baseline_cost = run.baseline_cost_per_ton_rub
        n_candidates = int(run.n_candidates)
        alpha = float(run.alpha)
        retrotest_run_id = run.retrotest_run_id
        primary_prop = run.primary_property_name

        await session.commit()
        await set_tenant_context(session, tenant_id)

        next_payload = OptimizationRunCreate(
            baseline_batch_id=baseline_batch_id,
            baseline_cost_per_ton_rub=baseline_cost,
            n_candidates=n_candidates,
            alpha=alpha,
            retrotest_run_id=retrotest_run_id,
            parent_run_id=parent_run_id,
            primary_property_name=primary_prop,
            exclude_mass_balance_errors=False,
        )
        next_run_out = await _launch_optimization_run(
            session,
            tenant_id=tenant_id,
            user_id=user_id,
            project=project,
            payload=next_payload,
        )

    return ActiveLearningFeedbackOut(
        recorded_batches=len(created_batch_ids),
        batch_ids=created_batch_ids,
        linked_candidate_codes=linked_codes,
        next_run=next_run_out,
    )


@router.post(
    "/optimizations/{run_id}/feedback",
    response_model=ActiveLearningFeedbackOut,
)
async def submit_active_learning_feedback(
    project_id: UUID,
    run_id: UUID,
    payload: ActiveLearningFeedbackRequest,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> ActiveLearningFeedbackOut:
    """Record lab test results for candidates and optionally trigger the next iteration."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    run = await _get_optimization_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    return await _record_feedback_items(
        session,
        tenant_id=current_user.tenant_id,
        user_id=current_user.id,
        project=project,
        run=run,
        items=payload.items,
        trigger_next_iteration=payload.trigger_next_iteration,
    )


@router.post(
    "/optimizations/{run_id}/feedback/upload-xlsx",
    response_model=ActiveLearningFeedbackOut,
)
async def upload_active_learning_feedback_xlsx(
    project_id: UUID,
    run_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
    file: Annotated[UploadFile, File(...)],
    trigger_next_iteration: Annotated[bool, Query()] = False,
) -> ActiveLearningFeedbackOut:
    """Parse completed '2_Бланк_лаборатории' XLSX workbook and persist Active Learning feedback."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    run = await _get_optimization_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds the 25 MB limit.",
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Загруженный файл бланка лаборатории пуст (Uploaded XLSX file is empty).",
        )

    try:
        wb = openpyxl.load_workbook(BytesIO(raw_bytes), data_only=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Не удалось прочитать XLSX файл бланка лаборатории: {exc}",
        ) from exc

    lab_sheet_name = PASSPORT_XLSX_SHEETS[1]
    if lab_sheet_name in wb.sheetnames:
        ws = wb[lab_sheet_name]
    else:
        ws = wb.active
        if ws is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Загруженный XLSX файл не содержит активного листа.",
            )

    # Locate header row containing "Candidate ID" within top 10 rows
    header_row_idx: int | None = None
    headers: list[str] = []
    for r_idx in range(1, min(ws.max_row, 10) + 1):
        row_vals = [
            str(ws.cell(row=r_idx, column=c_idx).value or "").strip()
            for c_idx in range(1, ws.max_column + 1)
        ]
        if any(val.lower() == "candidate id" for val in row_vals):
            header_row_idx = r_idx
            headers = row_vals
            break

    if header_row_idx is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"На листе '{ws.title}' не найдена колонка 'Candidate ID' "
                "(Expected column 'Candidate ID' in sheet '2_Бланк_лаборатории')."
            ),
        )

    # Identify known process parameter names to separate Факт_<param> from Факт_<property>
    proc_defs_db = list(
        (
            await session.execute(
                select(ProcessParamDefinition).where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    known_proc_norm: set[str] = {normalize_synonym_text(p.name) for p in proc_defs_db}
    for cand in run.candidates:
        if isinstance(cand.process_params_json, dict):
            for pname in cand.process_params_json:
                known_proc_norm.add(normalize_synonym_text(str(pname)))

    cid_col: int | None = None
    date_col: int | None = None
    note_col: int | None = None
    prop_cols: list[tuple[int, str]] = []
    proc_cols: list[tuple[int, str]] = []

    for col_idx, header_text in enumerate(headers, start=1):
        h_lower = header_text.lower()
        if h_lower == "candidate id":
            cid_col = col_idx
        elif h_lower in {"дата_испытания", "дата", "experiment_date", "date"}:
            date_col = col_idx
        elif h_lower in {"примечание", "note", "technologist_note"}:
            note_col = col_idx
        elif header_text.startswith("Факт_") or h_lower.startswith("факт_"):
            suffix_name = header_text[5:].strip()
            if not suffix_name:
                continue
            if normalize_synonym_text(suffix_name) in known_proc_norm:
                proc_cols.append((col_idx, suffix_name))
            else:
                prop_cols.append((col_idx, suffix_name))

    if cid_col is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to resolve 'Candidate ID' column index on lab sheet.",
        )
    if not prop_cols:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "На листе бланка лаборатории не найдены колонки 'Факт_*' для свойств "
                "(No 'Факт_<property>' columns found on lab sheet)."
            ),
        )

    feedback_items: list[ActiveLearningFeedbackItemCreate] = []
    for r_idx in range(header_row_idx + 1, ws.max_row + 1):
        raw_cid = ws.cell(row=r_idx, column=cid_col).value
        if raw_cid is None or not str(raw_cid).strip():
            continue
        candidate_code = str(raw_cid).strip()

        measured_props: dict[str, float | str | None] = {}
        has_any_measurement = False
        for c_idx, prop_name in prop_cols:
            cell_val = ws.cell(row=r_idx, column=c_idx).value
            if cell_val is not None and str(cell_val).strip() != "":
                has_any_measurement = True
                if isinstance(cell_val, (int, float)) and not isinstance(cell_val, bool):
                    measured_props[prop_name] = float(cell_val)
                else:
                    measured_props[prop_name] = str(cell_val).strip()
            else:
                measured_props[prop_name] = None

        # Skip candidate rows where the lab did not enter any property measurements
        if not has_any_measurement:
            continue

        actual_proc: dict[str, float | None] = {}
        for c_idx, proc_name in proc_cols:
            cell_val = ws.cell(row=r_idx, column=c_idx).value
            parsed_p = parse_numeric_value(cell_val)
            if not parsed_p.is_missing and parsed_p.value is not None:
                actual_proc[proc_name] = parsed_p.value

        exp_date = (
            parse_date_value(ws.cell(row=r_idx, column=date_col).value)
            if date_col is not None
            else None
        )
        raw_note = ws.cell(row=r_idx, column=note_col).value if note_col is not None else None
        note_str = str(raw_note).strip() if raw_note is not None and str(raw_note).strip() else None

        feedback_items.append(
            ActiveLearningFeedbackItemCreate(
                candidate_code=candidate_code,
                experiment_date=exp_date,
                measured_properties=measured_props,
                actual_process_params=actual_proc,
                technologist_note=note_str,
            )
        )

    if not feedback_items:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "В бланке лаборатории не обнаружено заполненных фактических замеров ('Факт_*') "
                "(No rows with filled 'Факт_*' measurements were found)."
            ),
        )

    return await _record_feedback_items(
        session,
        tenant_id=current_user.tenant_id,
        user_id=current_user.id,
        project=project,
        run=run,
        items=feedback_items,
        trigger_next_iteration=trigger_next_iteration,
    )


@router.post(
    "/optimizations/predict-single",
    response_model=WhatIfPredictResponse,
)
async def predict_single_formulation(
    project_id: UUID,
    payload: WhatIfPredictRequest,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> WhatIfPredictResponse:
    """Interactive What-If predictor with in-memory LRU surrogate caching (< 200 ms on hit)."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    tenant_id = current_user.tenant_id

    ingredients = list(
        (
            await session.execute(
                select(Ingredient)
                .where(Ingredient.project_id == project_id, Ingredient.tenant_id == tenant_id)
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    if not ingredients:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Каталог сырья проекта пуст.",
        )
    code_by_ing_id = {ing.id: ing.canonical_code for ing in ingredients}
    prices_by_code = {ing.canonical_code: float(ing.price_rub_per_kg) for ing in ingredients}

    forbidden_pairs_db = list(
        (
            await session.execute(
                select(ForbiddenIngredientPair).where(
                    ForbiddenIngredientPair.project_id == project_id,
                    ForbiddenIngredientPair.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    group_constraints_db = list(
        (
            await session.execute(
                select(IngredientGroupConstraint).where(
                    IngredientGroupConstraint.project_id == project_id,
                    IngredientGroupConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    ratio_constraints_db = list(
        (
            await session.execute(
                select(IngredientRatioConstraint).where(
                    IngredientRatioConstraint.project_id == project_id,
                    IngredientRatioConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    target_specs_db = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(TargetSpec.project_id == project_id, TargetSpec.tenant_id == tenant_id)
                .order_by(TargetSpec.is_cost_target.asc(), TargetSpec.property_name.asc())
            )
        ).scalars()
    )
    proc_defs_db = list(
        (
            await session.execute(
                select(ProcessParamDefinition)
                .where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == tenant_id,
                )
                .order_by(ProcessParamDefinition.name.asc())
            )
        ).scalars()
    )
    name_by_proc_id = {p.id: p.name for p in proc_defs_db}

    all_batches = list(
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
                    ExperimentBatch.tenant_id == tenant_id,
                )
                .order_by(ExperimentBatch.created_at.asc(), ExperimentBatch.batch_code.asc())
            )
        ).scalars()
    )
    usable_batches = [
        b for b in all_batches if not b.excluded_from_training and not b.mass_balance_error
    ]
    if len(usable_batches) < _MIN_TRAINING_BATCHES:
        usable_batches = [b for b in all_batches if not b.excluded_from_training]
    if len(usable_batches) < _MIN_TARGET_OBSERVATIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Недостаточно замесов для прогноза (требуется минимум 3 замеса).",
        )

    ing_schemas = [
        IngredientConstraintSchema(
            canonical_code=ing.canonical_code,
            price_rub_per_kg=float(ing.price_rub_per_kg),
            min_pct=float(ing.min_pct),
            max_pct=float(ing.max_pct),
            category=ing.category,
            is_import_replaced=bool(ing.is_import_replaced),
            properties={
                str(k): float(v)
                for k, v in (
                    ing.properties_json.items() if isinstance(ing.properties_json, dict) else ()
                )
            },
        )
        for ing in ingredients
    ]
    forbidden_schemas = [
        ForbiddenPairSchema(
            ingredient_a_code=min(
                code_by_ing_id[fp.ingredient_a_id], code_by_ing_id[fp.ingredient_b_id]
            ),
            ingredient_b_code=max(
                code_by_ing_id[fp.ingredient_a_id], code_by_ing_id[fp.ingredient_b_id]
            ),
        )
        for fp in forbidden_pairs_db
        if fp.ingredient_a_id in code_by_ing_id
        and fp.ingredient_b_id in code_by_ing_id
        and fp.ingredient_a_id != fp.ingredient_b_id
    ]
    group_schemas: list[GroupConstraintSchema] = []
    for gc in group_constraints_db:
        codes = (
            [code_by_ing_id[i] for i in gc.ingredient_ids if i in code_by_ing_id]
            if gc.ingredient_ids
            else [ing.canonical_code for ing in ingredients if ing.category == gc.category]
        )
        deduped = list(dict.fromkeys(codes))
        if deduped:
            group_schemas.append(
                GroupConstraintSchema(
                    name=gc.name,
                    ingredient_codes=deduped,
                    min_sum_pct=float(gc.min_sum_pct),
                    max_sum_pct=float(gc.max_sum_pct),
                )
            )
    ratio_schemas: list[RatioConstraintSchema] = []
    for rc in ratio_constraints_db:
        nc = code_by_ing_id.get(rc.numerator_ingredient_id)
        dc = code_by_ing_id.get(rc.denominator_ingredient_id)
        if nc and dc and nc != dc:
            ratio_schemas.append(
                RatioConstraintSchema(
                    name=rc.name,
                    numerator_code=nc,
                    denominator_code=dc,
                    min_ratio=float(rc.min_ratio) if rc.min_ratio is not None else None,
                    max_ratio=float(rc.max_ratio) if rc.max_ratio is not None else None,
                )
            )
    proc_bounds_schemas = [
        ProcessParamBoundsSchema(
            name=p.name, min_value=p.min_value, max_value=p.max_value, unit=p.unit
        )
        for p in proc_defs_db
    ]

    obs_counts: dict[str, int] = {}
    for batch in usable_batches:
        for prop in batch.properties:
            if _is_finite_prop(prop):
                obs_counts[prop.property_name] = obs_counts.get(prop.property_name, 0) + 1

    valid_target_schemas = [
        TargetSpecSchema(
            property_name=ts.property_name,
            unit=ts.unit,
            min_limit=ts.min_limit,
            max_limit=ts.max_limit,
            direction=OptimizationDirection(ts.direction),
            is_cost_target=bool(ts.is_cost_target),
        )
        for ts in target_specs_db
        if not ts.is_cost_target and obs_counts.get(ts.property_name, 0) >= _MIN_TARGET_OBSERVATIONS
    ]
    if not valid_target_schemas:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Нет целевых свойств с >= 3 числовыми замерами для симуляции.",
        )

    # Fingerprints for safe LRU cache invalidation on any batch/target/ingredient change
    batches_fp_raw = [
        {
            "id": str(b.id),
            "upd": b.updated_at.isoformat() if b.updated_at else "",
            "ing": sorted(
                (code_by_ing_id.get(bi.ingredient_id, ""), float(bi.effective_share_pct))
                for bi in b.ingredients
            ),
            "proc": sorted(
                (name_by_proc_id.get(bp.param_def_id, ""), bp.value) for bp in b.process_params
            ),
            "prop": sorted((p.property_name, p.value, p.is_missing) for p in b.properties),
        }
        for b in usable_batches
    ]
    batches_fp = hashlib.sha256(
        json.dumps(batches_fp_raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    targets_fp_raw = {
        "ingredients": [
            (
                ing.canonical_code,
                sorted(
                    (str(k), float(v))
                    for k, v in (
                        ing.properties_json.items()
                        if isinstance(ing.properties_json, dict)
                        else ()
                    )
                ),
            )
            for ing in ingredients
        ],
        "targets": [
            (t.property_name, t.min_limit, t.max_limit, t.direction.value)
            for t in valid_target_schemas
        ],
    }
    targets_fp = hashlib.sha256(
        json.dumps(targets_fp_raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    cache_key = (str(project_id), batches_fp, targets_fp, round(float(payload.alpha), 6))
    cached_model = _get_cached_what_if_model(cache_key)
    cache_hit = cached_model is not None

    if cached_model is None:
        non_cost_set = {t.property_name for t in valid_target_schemas}
        historical_samples: list[FormulationSampleSchema] = []
        for idx, batch in enumerate(usable_batches):
            s_map: dict[str, float] = {}
            for bi in batch.ingredients:
                c = code_by_ing_id.get(bi.ingredient_id)
                if c:
                    s_map[c] = s_map.get(c, 0.0) + float(bi.effective_share_pct)
            p_map: dict[str, float | None] = {}
            for bp in batch.process_params:
                pn = name_by_proc_id.get(bp.param_def_id)
                if pn:
                    p_map[pn] = (
                        None
                        if (bp.is_missing or bp.value is None or not math.isfinite(float(bp.value)))
                        else float(bp.value)
                    )
            t_map: dict[str, float | None] = {}
            for prop in batch.properties:
                if prop.property_name in non_cost_set:
                    t_map[prop.property_name] = (
                        float(prop.value)
                        if (_is_finite_prop(prop) and prop.value is not None)
                        else None
                    )
            msum = (
                float(batch.mass_sum_pct)
                if batch.mass_sum_pct is not None
                else float(sum(s_map.values()))
            )
            historical_samples.append(
                FormulationSampleSchema(
                    sample_index=idx,
                    experiment_date=batch.experiment_date,
                    ingredient_shares=s_map,
                    process_params=p_map,
                    targets=t_map,
                    mass_sum_pct=max(0.0, msum),
                    mass_balance_error=bool(batch.mass_balance_error),
                    outlier_suspect=bool(batch.outlier_suspect),
                    passed_spec=batch.passed_spec,
                )
            )
        try:
            cached_model = await asyncio.to_thread(
                fit_what_if_model,
                ingredients=ing_schemas,
                targets=valid_target_schemas,
                historical_samples=historical_samples,
                process_param_bounds=proc_bounds_schemas,
                alpha=float(payload.alpha),
                random_seed=42,
            )
        except ComputeBackendError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        _store_cached_what_if_model(cache_key, cached_model)

    # Resolve optional baseline batch for delta cost and feature_contributions
    base_shares: dict[str, float] | None = None
    base_proc: dict[str, float | None] | None = None
    base_cost: float | None = None
    base_obj: ExperimentBatch | None = None
    if payload.baseline_batch_id is not None:
        base_obj = next((b for b in all_batches if b.id == payload.baseline_batch_id), None)
    elif usable_batches:
        base_obj = next((b for b in usable_batches if b.passed_spec is True), usable_batches[0])

    if base_obj is not None:
        b_s: dict[str, float] = {}
        for bi in base_obj.ingredients:
            c = code_by_ing_id.get(bi.ingredient_id)
            if c:
                b_s[c] = b_s.get(c, 0.0) + float(bi.effective_share_pct)
        if b_s:
            base_shares = b_s
        b_p: dict[str, float | None] = {}
        for bp in base_obj.process_params:
            pn = name_by_proc_id.get(bp.param_def_id)
            if pn:
                b_p[pn] = (
                    None
                    if (bp.is_missing or bp.value is None or not math.isfinite(float(bp.value)))
                    else float(bp.value)
                )
        if b_p:
            base_proc = b_p
        base_cost = _compute_batch_cost_float(
            base_obj,
            code_by_ing_id=code_by_ing_id,
            prices_by_code=prices_by_code,
        )

    result = predict_single_what_if(
        cached_model,
        ingredient_shares=payload.ingredient_shares,
        process_params=payload.process_params,
        ingredients=ing_schemas,
        forbidden_pairs=forbidden_schemas,
        group_constraints=group_schemas,
        ratio_constraints=ratio_schemas,
        process_param_bounds=proc_bounds_schemas,
        baseline_shares=base_shares,
        baseline_process_params=base_proc,
        baseline_cost_per_ton_rub=base_cost,
        simplex_tol=float(project.mass_balance_epsilon),
    )

    return WhatIfPredictResponse(
        predictions={
            prop: WhatIfPropertyPredictionOut(
                y_hat=item.interval.y_hat,
                y_low=item.interval.y_low,
                y_high=item.interval.y_high,
                alpha=item.interval.alpha,
                status=item.status,
            )
            for prop, item in result.predictions.items()
        },
        cost_per_ton_rub=result.cost_per_ton_rub,
        savings_vs_baseline_rub=result.savings_vs_baseline_rub,
        savings_pct=result.savings_pct,
        ood_status=cast(OodStatus, result.ood_status.value),
        ood_distance=result.ood_distance,
        constraint_violations=result.constraint_violations,
        feature_contributions=result.feature_contributions,
        actual_engine=result.actual_engine,
        cache_hit=cache_hit,
    )


@router.get("/optimizations/{run_id}/candidates/{candidate_id}/batch-sheet")
async def export_candidate_batch_sheet(
    project_id: UUID,
    run_id: UUID,
    candidate_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    batch_mass_g: Annotated[float, Query(gt=0.0, le=1_000_000.0)] = 1000.0,
) -> Response:
    """Export printable single-candidate Lab Batch Sheet XLSX scaled to ``batch_mass_g``."""
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    run = await _get_optimization_run_or_404(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        run_id=run_id,
    )
    cand_obj = next((c for c in run.candidates if c.id == candidate_id), None)
    if cand_obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Optimization candidate not found in this run.",
        )

    ingredients_db = list(
        (
            await session.execute(
                select(Ingredient)
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    ing_specs = [
        PassportIngredientSpec(
            canonical_code=ing.canonical_code,
            canonical_name=ing.canonical_name,
            category=ing.category,
            price_rub_per_kg=float(ing.price_rub_per_kg),
            min_pct=float(ing.min_pct),
            max_pct=float(ing.max_pct),
            is_import_replaced=bool(ing.is_import_replaced),
        )
        for ing in ingredients_db
    ]
    targets_db = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(
                    TargetSpec.project_id == project_id,
                    TargetSpec.tenant_id == current_user.tenant_id,
                )
                .order_by(TargetSpec.is_cost_target.asc(), TargetSpec.property_name.asc())
            )
        ).scalars()
    )
    target_specs = [
        PassportTargetSpec(
            property_name=t.property_name,
            unit=t.unit,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            direction=t.direction,
            is_cost_target=bool(t.is_cost_target),
        )
        for t in targets_db
    ]

    candidate_out = _serialize_candidate(cand_obj)
    xlsx_bytes = build_batch_sheet_xlsx(
        project_name=project.name,
        vertical=project.vertical,
        iteration_number=int(run.iteration_number),
        candidate=candidate_out,
        ingredients=ing_specs,
        targets=target_specs,
        batch_mass_g=float(batch_mass_g),
    )
    safe_code = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in candidate_out.candidate_code
    )
    mass_int = int(round(batch_mass_g))
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": (
                f'attachment; filename="batch_sheet_{safe_code}_{mass_int}g.xlsx"'
            ),
        },
    )


@router.post("/doe/generate", response_model=DoeGenerateResponse)
async def generate_project_doe(
    project_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
    payload: DoeGenerateRequest | None = None,
    export_format: Annotated[Literal["json", "xlsx"], Query(alias="format")] = "json",
) -> DoeGenerateResponse | Response:
    """Generate a constrained Cold-Start Maximin Space-Filling DoE plan (JSON or ETL XLSX)."""
    req = payload or DoeGenerateRequest()
    project = await _ensure_project(
        session, tenant_id=current_user.tenant_id, project_id=project_id
    )
    tenant_id = current_user.tenant_id

    ingredients = list(
        (
            await session.execute(
                select(Ingredient)
                .where(Ingredient.project_id == project_id, Ingredient.tenant_id == tenant_id)
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    if not ingredients:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Каталог сырья проекта пуст — сначала загрузите прайс-лист и границы сырья "
                "(Project has no ingredients configured)."
            ),
        )
    code_by_ing_id = {ing.id: ing.canonical_code for ing in ingredients}

    forbidden_pairs_db = list(
        (
            await session.execute(
                select(ForbiddenIngredientPair).where(
                    ForbiddenIngredientPair.project_id == project_id,
                    ForbiddenIngredientPair.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    group_constraints_db = list(
        (
            await session.execute(
                select(IngredientGroupConstraint).where(
                    IngredientGroupConstraint.project_id == project_id,
                    IngredientGroupConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    ratio_constraints_db = list(
        (
            await session.execute(
                select(IngredientRatioConstraint).where(
                    IngredientRatioConstraint.project_id == project_id,
                    IngredientRatioConstraint.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    proc_defs_db = list(
        (
            await session.execute(
                select(ProcessParamDefinition)
                .where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == tenant_id,
                )
                .order_by(ProcessParamDefinition.name.asc())
            )
        ).scalars()
    )
    targets_db = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(TargetSpec.project_id == project_id, TargetSpec.tenant_id == tenant_id)
                .order_by(TargetSpec.is_cost_target.asc(), TargetSpec.property_name.asc())
            )
        ).scalars()
    )

    ing_schemas = [
        IngredientConstraintSchema(
            canonical_code=ing.canonical_code,
            price_rub_per_kg=float(ing.price_rub_per_kg),
            min_pct=float(ing.min_pct),
            max_pct=float(ing.max_pct),
            category=ing.category,
            is_import_replaced=bool(ing.is_import_replaced),
            properties={
                str(k): float(v)
                for k, v in (
                    ing.properties_json.items() if isinstance(ing.properties_json, dict) else ()
                )
            },
        )
        for ing in ingredients
    ]

    forbidden_schemas: list[ForbiddenPairSchema] = []
    seen_pairs: set[tuple[str, str]] = set()
    for fp in forbidden_pairs_db:
        code_a = code_by_ing_id.get(fp.ingredient_a_id)
        code_b = code_by_ing_id.get(fp.ingredient_b_id)
        if code_a and code_b and code_a != code_b:
            pair_key = (min(code_a, code_b), max(code_a, code_b))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                forbidden_schemas.append(
                    ForbiddenPairSchema(
                        ingredient_a_code=pair_key[0],
                        ingredient_b_code=pair_key[1],
                    )
                )

    group_schemas: list[GroupConstraintSchema] = []
    for gc in group_constraints_db:
        codes_in_group = (
            [code_by_ing_id[iid] for iid in gc.ingredient_ids if iid in code_by_ing_id]
            if gc.ingredient_ids
            else [ing.canonical_code for ing in ingredients if ing.category == gc.category]
        )
        deduped_codes = list(dict.fromkeys(codes_in_group))
        if deduped_codes:
            group_schemas.append(
                GroupConstraintSchema(
                    name=gc.name,
                    ingredient_codes=deduped_codes,
                    min_sum_pct=float(gc.min_sum_pct),
                    max_sum_pct=float(gc.max_sum_pct),
                )
            )

    ratio_schemas: list[RatioConstraintSchema] = []
    for rc in ratio_constraints_db:
        num_code = code_by_ing_id.get(rc.numerator_ingredient_id)
        den_code = code_by_ing_id.get(rc.denominator_ingredient_id)
        if num_code and den_code and num_code != den_code:
            ratio_schemas.append(
                RatioConstraintSchema(
                    name=rc.name,
                    numerator_code=num_code,
                    denominator_code=den_code,
                    min_ratio=float(rc.min_ratio) if rc.min_ratio is not None else None,
                    max_ratio=float(rc.max_ratio) if rc.max_ratio is not None else None,
                )
            )

    proc_bounds_schemas = [
        ProcessParamBoundsSchema(
            name=p.name,
            min_value=p.min_value,
            max_value=p.max_value,
            unit=p.unit,
        )
        for p in proc_defs_db
        if p.min_value is not None or p.max_value is not None
    ]

    try:
        doe_req = DoeRequest(
            ingredients=ing_schemas,
            forbidden_pairs=forbidden_schemas,
            group_constraints=group_schemas,
            ratio_constraints=ratio_schemas,
            process_param_bounds=proc_bounds_schemas,
            n_experiments=req.n_experiments,
            mass_balance_epsilon=float(project.mass_balance_epsilon),
            random_seed=req.random_seed,
        )
        doe_result = await asyncio.to_thread(generate_cold_start_doe, doe_req)
    except (ComputeBackendError, ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Не удалось сгенерировать план экспериментов DoE: {exc}",
        ) from exc

    if export_format == "xlsx":
        ing_specs = [
            PassportIngredientSpec(
                canonical_code=ing.canonical_code,
                canonical_name=ing.canonical_name,
                category=ing.category,
                price_rub_per_kg=float(ing.price_rub_per_kg),
                min_pct=float(ing.min_pct),
                max_pct=float(ing.max_pct),
                is_import_replaced=bool(ing.is_import_replaced),
            )
            for ing in ingredients
        ]
        target_specs = [
            PassportTargetSpec(
                property_name=t.property_name,
                unit=t.unit,
                min_limit=t.min_limit,
                max_limit=t.max_limit,
                direction=t.direction,
                is_cost_target=bool(t.is_cost_target),
            )
            for t in targets_db
        ]
        xlsx_bytes = build_doe_logbook_xlsx(
            project_name=project.name,
            doe_response=doe_result,
            ingredients=ing_specs,
            process_param_names=[p.name for p in proc_bounds_schemas],
            targets=target_specs,
        )
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="doe_plan_{doe_result.n_experiments}exp.xlsx"'
                ),
            },
        )

    return DoeGenerateResponse(
        n_experiments=doe_result.n_experiments,
        experiments=[
            DoeExperimentPointOut(
                run_order=exp.run_order,
                experiment_code=exp.experiment_code,
                ingredient_shares=dict(exp.ingredient_shares),
                mass_sum_pct=exp.mass_sum_pct,
                process_params=dict(exp.process_params),
                cost_per_ton_rub=exp.cost_per_ton_rub,
                min_dist_to_others=exp.min_dist_to_others,
            )
            for exp in doe_result.experiments
        ],
        min_pairwise_distance=doe_result.min_pairwise_distance,
        mean_nearest_neighbor_distance=doe_result.mean_nearest_neighbor_distance,
        space_filling_score=doe_result.space_filling_score,
        warnings=list(doe_result.warnings),
    )
