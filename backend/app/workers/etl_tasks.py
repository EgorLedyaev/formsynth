"""CPU-bound ETL Celery tasks routed exclusively to the 'cpu_etl' queue."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar
from uuid import UUID

from sqlalchemy import select

from app.core.config import get_settings
from app.core.storage import get_storage_backend
from app.db.models import BackgroundJob, EtlUpload
from app.db.session import create_engine_and_sessionmaker, get_database_url, get_tenant_session
from app.etl.pipeline import run_etl_commit_pipeline
from app.workers.celery_app import celery_app

T = TypeVar("T")


def _run_async_in_clean_loop(coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely from both Celery workers and eager-mode FastAPI loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _execute_etl_commit(
    *,
    tenant_id: UUID,
    project_id: UUID,
    upload_id: UUID,
    job_id: UUID,
    commit_payload: dict[str, Any],
) -> dict[str, Any]:
    settings = get_settings()
    db_url = settings.database_url.strip() or get_database_url()
    storage = get_storage_backend(settings)
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        try:
            async with get_tenant_session(tenant_id, session_factory=session_factory) as session:
                result: dict[str, Any] = await run_etl_commit_pipeline(
                    session=session,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    upload_id=upload_id,
                    job_id=job_id,
                    commit_payload=commit_payload,
                    storage=storage,
                )
                return result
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

                upload = (
                    await err_sess.execute(
                        select(EtlUpload).where(
                            EtlUpload.id == upload_id,
                            EtlUpload.tenant_id == tenant_id,
                        )
                    )
                ).scalar_one_or_none()
                if upload is not None:
                    upload.status = "FAILED"
            raise
    finally:
        await engine.dispose()


@celery_app.task(name="app.workers.etl_tasks.process_etl_upload_task")
def process_etl_upload_task(
    *,
    tenant_id: str,
    project_id: str,
    upload_id: str,
    job_id: str,
    commit_payload: dict[str, Any],
) -> dict[str, Any]:
    """Process an uploaded Excel/CSV/PDF file and persist cleaned batches under tenant RLS."""
    return _run_async_in_clean_loop(
        _execute_etl_commit(
            tenant_id=UUID(tenant_id),
            project_id=UUID(project_id),
            upload_id=UUID(upload_id),
            job_id=UUID(job_id),
            commit_payload=commit_payload,
        )
    )
