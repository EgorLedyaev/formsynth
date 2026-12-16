"""GPU/heavy ML Celery tasks routed exclusively to 'gpu_compute' via ComputeBackend."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID

from ml_core.compute.factory import get_compute_backend
from ml_core.formulation.optimizer import build_pareto_points
from ml_core.molecules.cheminformatics import parse_and_canonicalize
from ml_core.molecules.custom_qsar import (
    list_project_custom_qsar_models,
    predict_project_custom_qsar,
)
from ml_core.schemas.formulation import OptimizeRequest, RetrotestRequest
from ml_core.schemas.molecules import CustomQsarPrediction, MoleculeGenerateRequest
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.db.models import (
    BackgroundJob,
    MolecularCandidate,
    MolecularRun,
    OptimizationCandidate,
    OptimizationRun,
    RetrotestRun,
)
from app.db.session import create_engine_and_sessionmaker, get_database_url, get_tenant_session
from app.workers.celery_app import celery_app

T = TypeVar("T")


def _run_async_in_clean_loop(coro: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _execute_retrotest(
    *,
    tenant_id: UUID,
    project_id: UUID,
    job_id: UUID,
    run_id: UUID | None,
    retrotest_payload: dict[str, Any],
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url.strip() or get_database_url()
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
            job = (
                await session.execute(
                    select(BackgroundJob).where(
                        BackgroundJob.id == job_id,
                        BackgroundJob.tenant_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if job is not None:
                job.status = "RUNNING"
                job.progress_pct = 15

            if run_id is not None:
                run = (
                    await session.execute(
                        select(RetrotestRun).where(
                            RetrotestRun.id == run_id,
                            RetrotestRun.project_id == project_id,
                            RetrotestRun.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if run is not None:
                    run.status = "RUNNING"
                    run.error_message = None

        try:
            # Strict Pydantic validation with extra="forbid" guarantees zero PII leaves boundary
            request = RetrotestRequest.model_validate(retrotest_payload)
            backend = get_compute_backend(
                settings.compute_backend,
                colab_worker_url=settings.colab_worker_url or None,
                colab_worker_token=settings.colab_worker_token or None,
                colab_timeout_seconds=settings.colab_timeout_seconds,
            )
            response = backend.run_retrotest(request)
            result_dict: dict[str, Any] = response.model_dump(mode="json")

            async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
                job = (
                    await session.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "SUCCEEDED"
                    job.progress_pct = 100
                    job.result_json = {
                        "run_id": str(run_id) if run_id is not None else None,
                        "mode": result_dict["mode"],
                        "alpha": result_dict["alpha"],
                        "model_version": result_dict["model_version"],
                        "actual_engine": response.actual_engine,
                        "split_strategy_applied": response.split_strategy_applied,
                        "n_unique_formulations": response.n_unique_formulations,
                        "duplicate_formulation_rows": response.duplicate_formulation_rows,
                        "overlap_formulations_pct": response.overlap_formulations_pct,
                        "metrics": result_dict["metrics"],
                        "ood_summary": result_dict["ood_summary"],
                    }
                    job.error_message = None

                if run_id is not None:
                    run = (
                        await session.execute(
                            select(RetrotestRun).where(
                                RetrotestRun.id == run_id,
                                RetrotestRun.project_id == project_id,
                                RetrotestRun.tenant_id == tenant_id,
                            )
                        )
                    ).scalar_one_or_none()
                    if run is not None:
                        run.status = "SUCCEEDED"
                        run.model_version = response.model_version
                        run.metrics_json = result_dict["metrics"]
                        run.predictions_json = result_dict["predictions"]
                        run.ood_summary_json = result_dict["ood_summary"]
                        run.error_message = None

            return result_dict
        except Exception as exc:
            async with get_tenant_session(tenant_id, session_factory=session_factory) as err_sess:
                job = (
                    await err_sess.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "FAILED"
                    job.error_message = str(exc)

                if run_id is not None:
                    run = (
                        await err_sess.execute(
                            select(RetrotestRun).where(
                                RetrotestRun.id == run_id,
                                RetrotestRun.project_id == project_id,
                                RetrotestRun.tenant_id == tenant_id,
                            )
                        )
                    ).scalar_one_or_none()
                    if run is not None:
                        run.status = "FAILED"
                        run.error_message = str(exc)
            raise
    finally:
        await engine.dispose()


@celery_app.task(name="app.workers.ml_tasks.run_retrotest_task")
def run_retrotest_task(
    *,
    tenant_id: str,
    project_id: str,
    job_id: str,
    retrotest_payload: dict[str, Any],
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run blind retrotesting through the configured hybrid ComputeBackend."""
    return _run_async_in_clean_loop(
        _execute_retrotest(
            tenant_id=UUID(tenant_id),
            project_id=UUID(project_id),
            job_id=UUID(job_id),
            run_id=UUID(run_id) if run_id is not None else None,
            retrotest_payload=retrotest_payload,
        )
    )


async def _execute_optimization(
    *,
    tenant_id: UUID,
    project_id: UUID,
    job_id: UUID,
    run_id: UUID,
    optimize_payload: dict[str, Any],
    primary_property_name: str | None = None,
    baseline_property_value: float | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url.strip() or get_database_url()
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
            job = (
                await session.execute(
                    select(BackgroundJob).where(
                        BackgroundJob.id == job_id,
                        BackgroundJob.tenant_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if job is not None:
                job.status = "RUNNING"
                job.progress_pct = 15

            run = (
                await session.execute(
                    select(OptimizationRun).where(
                        OptimizationRun.id == run_id,
                        OptimizationRun.project_id == project_id,
                        OptimizationRun.tenant_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if run is not None:
                run.status = "RUNNING"
                run.error_message = None

        try:
            # Strict Pydantic validation with extra="forbid" guarantees zero PII leaves boundary
            request = OptimizeRequest.model_validate(optimize_payload)
            backend = get_compute_backend(
                settings.compute_backend,
                colab_worker_url=settings.colab_worker_url or None,
                colab_worker_token=settings.colab_worker_token or None,
                colab_timeout_seconds=settings.colab_timeout_seconds,
            )
            response = backend.run_optimize(request)
            result_dict: dict[str, Any] = response.model_dump(mode="json")

            resolved_primary = primary_property_name or request.primary_property_name
            if resolved_primary is None and response.candidates:
                non_cost = [t.property_name for t in request.targets if not t.is_cost_target]
                if non_cost:
                    resolved_primary = non_cost[0]
                elif response.candidates[0].predictions:
                    resolved_primary = next(iter(response.candidates[0].predictions.keys()))

            pareto_points_json: list[dict[str, Any]] = []
            if (
                resolved_primary is not None
                and response.candidates
                and all(resolved_primary in cand.predictions for cand in response.candidates)
            ):
                pareto_objs = build_pareto_points(
                    response.candidates,
                    primary_property_name=resolved_primary,
                    baseline_cost_per_ton_rub=request.baseline_cost_per_ton_rub,
                    baseline_property_value=baseline_property_value,
                )
                pareto_points_json = [pt.model_dump(mode="json") for pt in pareto_objs]

            async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
                await session.execute(
                    delete(OptimizationCandidate).where(
                        OptimizationCandidate.run_id == run_id,
                        OptimizationCandidate.tenant_id == tenant_id,
                    )
                )

                for cand in response.candidates:
                    session.add(
                        OptimizationCandidate(
                            tenant_id=tenant_id,
                            project_id=project_id,
                            run_id=run_id,
                            rank=cand.rank,
                            candidate_code=cand.candidate_id,
                            ingredient_shares_json=dict(cand.ingredient_shares),
                            mass_sum_pct=float(cand.mass_sum_pct),
                            process_params_json=dict(cand.process_params),
                            predictions_json={
                                prop: {
                                    **interval.model_dump(mode="json"),
                                    **(
                                        {
                                            "feature_contributions": dict(
                                                cand.feature_contributions[prop]
                                            )
                                        }
                                        if prop in cand.feature_contributions
                                        else {}
                                    ),
                                }
                                for prop, interval in cand.predictions.items()
                            },
                            compliance_json={
                                prop: str(status_val.value)
                                for prop, status_val in cand.compliance.items()
                            },
                            cost_per_ton_rub=float(cand.cost_per_ton_rub),
                            savings_rub_per_ton=cand.savings_rub_per_ton,
                            savings_pct=cand.savings_pct,
                            ood_status=str(cand.ood_status.value),
                            ood_distance=float(cand.ood_distance),
                        )
                    )

                run = (
                    await session.execute(
                        select(OptimizationRun).where(
                            OptimizationRun.id == run_id,
                            OptimizationRun.project_id == project_id,
                            OptimizationRun.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if run is not None:
                    run.status = "SUCCEEDED"
                    run.model_version = response.model_version
                    run.n_training_samples = response.n_training_samples
                    run.primary_property_name = resolved_primary
                    run.warnings_json = list(response.warnings)
                    run.pareto_points_json = pareto_points_json
                    run.error_message = None

                job = (
                    await session.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "SUCCEEDED"
                    job.progress_pct = 100
                    job.result_json = {
                        "run_id": str(run_id),
                        "model_version": response.model_version,
                        "actual_engine": response.actual_engine,
                        "n_training_samples": response.n_training_samples,
                        "candidate_count": len(response.candidates),
                        "primary_property_name": resolved_primary,
                        "warnings": list(response.warnings),
                    }
                    job.error_message = None

            return result_dict
        except Exception as exc:
            async with get_tenant_session(tenant_id, session_factory=session_factory) as err_sess:
                job = (
                    await err_sess.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "FAILED"
                    job.error_message = str(exc)

                run = (
                    await err_sess.execute(
                        select(OptimizationRun).where(
                            OptimizationRun.id == run_id,
                            OptimizationRun.project_id == project_id,
                            OptimizationRun.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if run is not None:
                    run.status = "FAILED"
                    run.error_message = str(exc)
            raise
    finally:
        await engine.dispose()


@celery_app.task(name="app.workers.ml_tasks.run_optimization_task")
def run_optimization_task(
    *,
    tenant_id: str,
    project_id: str,
    job_id: str,
    run_id: str,
    optimize_payload: dict[str, Any],
    primary_property_name: str | None = None,
    baseline_property_value: float | None = None,
) -> dict[str, Any]:
    """Run multi-objective Pareto formulation optimization through ComputeBackend."""
    return _run_async_in_clean_loop(
        _execute_optimization(
            tenant_id=UUID(tenant_id),
            project_id=UUID(project_id),
            job_id=UUID(job_id),
            run_id=UUID(run_id),
            optimize_payload=optimize_payload,
            primary_property_name=primary_property_name,
            baseline_property_value=baseline_property_value,
        )
    )


async def _execute_molecular_design(
    *,
    tenant_id: UUID,
    project_id: UUID,
    job_id: UUID,
    run_id: UUID,
    molecule_payload: dict[str, Any],
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url.strip() or get_database_url()
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
            job = (
                await session.execute(
                    select(BackgroundJob).where(
                        BackgroundJob.id == job_id,
                        BackgroundJob.tenant_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if job is not None:
                job.status = "RUNNING"
                job.progress_pct = 15

            run = (
                await session.execute(
                    select(MolecularRun).where(
                        MolecularRun.id == run_id,
                        MolecularRun.project_id == project_id,
                        MolecularRun.tenant_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if run is not None:
                run.status = "RUNNING"
                run.error_message = None

        try:
            # Strict Pydantic validation with extra="forbid" guarantees zero PII leaves boundary
            request = MoleculeGenerateRequest.model_validate(molecule_payload)
            backend = get_compute_backend(
                settings.compute_backend,
                colab_worker_url=settings.colab_worker_url or None,
                colab_worker_token=settings.colab_worker_token or None,
                colab_timeout_seconds=settings.colab_timeout_seconds,
            )
            response = backend.run_molecules_generate(request)

            storage_dir = Path(settings.storage_dir)
            custom_preds_by_idx: list[dict[str, CustomQsarPrediction]] = [
                {} for _ in response.candidates
            ]
            if response.candidates and list_project_custom_qsar_models(
                str(project_id), storage_dir=storage_dir
            ):
                parsed_mols = []
                valid_indices: list[int] = []
                for idx, cand in enumerate(response.candidates):
                    try:
                        mol, _, _ = parse_and_canonicalize(cand.canonical_smiles)
                        parsed_mols.append(mol)
                        valid_indices.append(idx)
                    except ValueError:
                        continue
                if parsed_mols:
                    preds_batch = predict_project_custom_qsar(
                        str(project_id),
                        parsed_mols,
                        storage_dir=storage_dir,
                    )
                    for idx, pred_map in zip(valid_indices, preds_batch, strict=True):
                        custom_preds_by_idx[idx] = pred_map
                        response.candidates[idx].custom_qsar_predictions.update(pred_map)
                        for prop_name, pred in pred_map.items():
                            response.candidates[idx].predicted_intervals[prop_name] = pred.interval
                            response.candidates[idx].predicted_properties[prop_name] = (
                                pred.interval.y_hat
                            )

            result_dict: dict[str, Any] = response.model_dump(mode="json")

            async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
                await session.execute(
                    delete(MolecularCandidate).where(
                        MolecularCandidate.run_id == run_id,
                        MolecularCandidate.tenant_id == tenant_id,
                    )
                )

                for cand_idx, cand in enumerate(response.candidates):
                    cand_custom = custom_preds_by_idx[cand_idx]
                    predicted_props_payload: dict[str, Any] = {
                        prop: interval.model_dump(mode="json")
                        for prop, interval in cand.predicted_intervals.items()
                    }
                    for prop_name, pred in cand_custom.items():
                        predicted_props_payload[prop_name] = pred.interval.model_dump(mode="json")
                    if cand_custom:
                        predicted_props_payload["_custom_qsar"] = {
                            prop_name: pred.model_dump(mode="json")
                            for prop_name, pred in cand_custom.items()
                        }
                    if (
                        cand.max_tanimoto_esol is not None
                        or cand.esol_ood_status is not None
                        or cand.precursor_cost_rub_per_kg is not None
                    ):
                        predicted_props_payload["_esol_ood"] = {
                            "max_tanimoto_esol": cand.max_tanimoto_esol,
                            "esol_ood_status": (
                                str(cand.esol_ood_status.value)
                                if cand.esol_ood_status is not None
                                else None
                            ),
                            "precursor_cost_rub_per_kg": cand.precursor_cost_rub_per_kg,
                        }

                    session.add(
                        MolecularCandidate(
                            tenant_id=tenant_id,
                            project_id=project_id,
                            run_id=run_id,
                            rank=cand.rank,
                            candidate_code=cand.candidate_code,
                            canonical_smiles=cand.canonical_smiles,
                            inchikey=cand.inchikey,
                            svg_markup=cand.svg_markup,
                            descriptors_json=(
                                cand.descriptors.model_dump(mode="json")
                                if cand.descriptors is not None
                                else None
                            ),
                            predicted_properties_json=predicted_props_payload,
                            pains_alerts_json=list(cand.pains_alerts),
                            brenk_alerts_json=list(cand.brenk_alerts),
                            tanimoto_to_seed=cand.tanimoto_similarity,
                            max_tanimoto_excluded=cand.max_tanimoto_excluded,
                            novelty_passed=bool(cand.novelty_passed),
                            is_solved=bool(cand.is_solved),
                            synthesis_steps=cand.synthesis_steps,
                            precursors_json=list(cand.precursors),
                            route_tree_json=(
                                cand.route_tree.model_dump(mode="json")
                                if cand.route_tree is not None
                                else None
                            ),
                            composite_score=float(cand.composite_score),
                        )
                    )

                run = (
                    await session.execute(
                        select(MolecularRun).where(
                            MolecularRun.id == run_id,
                            MolecularRun.project_id == project_id,
                            MolecularRun.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if run is not None:
                    run.status = "SUCCEEDED"
                    run.model_version = response.model_version
                    run.esol_cv_r2 = response.esol_cv_r2
                    run.warnings_json = list(response.warnings)
                    run.error_message = None

                solved_count = sum(1 for c in response.candidates if c.is_solved)
                job = (
                    await session.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "SUCCEEDED"
                    job.progress_pct = 100
                    job.result_json = {
                        "run_id": str(run_id),
                        "model_version": response.model_version,
                        "actual_engine": response.actual_engine,
                        "candidate_count": len(response.candidates),
                        "solved_count": solved_count,
                        "esol_cv_r2": response.esol_cv_r2,
                        "warnings": list(response.warnings),
                    }
                    job.error_message = None

            return result_dict
        except Exception as exc:
            async with get_tenant_session(tenant_id, session_factory=session_factory) as err_sess:
                job = (
                    await err_sess.execute(
                        select(BackgroundJob).where(
                            BackgroundJob.id == job_id,
                            BackgroundJob.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if job is not None:
                    job.status = "FAILED"
                    job.error_message = str(exc)

                run = (
                    await err_sess.execute(
                        select(MolecularRun).where(
                            MolecularRun.id == run_id,
                            MolecularRun.project_id == project_id,
                            MolecularRun.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if run is not None:
                    run.status = "FAILED"
                    run.error_message = str(exc)
            raise
    finally:
        await engine.dispose()


@celery_app.task(name="app.workers.ml_tasks.run_molecular_design_task")
def run_molecular_design_task(
    *,
    tenant_id: str,
    project_id: str,
    job_id: str,
    run_id: str,
    molecule_payload: dict[str, Any],
) -> dict[str, Any]:
    """Run de novo / analog molecular design & retrosynthesis through ComputeBackend."""
    return _run_async_in_clean_loop(
        _execute_molecular_design(
            tenant_id=UUID(tenant_id),
            project_id=UUID(project_id),
            job_id=UUID(job_id),
            run_id=UUID(run_id),
            molecule_payload=molecule_payload,
        )
    )
