"""GPU/heavy ML Celery tasks routed exclusively to 'gpu_compute' via ComputeBackend."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar
from uuid import UUID

from ml_core.compute.factory import get_compute_backend
from ml_core.schemas.formulation import RetrotestRequest
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import BackgroundJob, RetrotestRun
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
