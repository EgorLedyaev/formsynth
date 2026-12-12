"""BackgroundJob status endpoints for tracking cpu_etl and gpu_compute tasks."""

from __future__ import annotations

from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from app.api.deps import CurrentUserDep, TenantSessionDep
from app.api.schemas import BackgroundJobOut, JobQueueName, JobStatus
from app.db.models import BackgroundJob

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _to_job_out(job: BackgroundJob) -> BackgroundJobOut:
    return BackgroundJobOut(
        id=job.id,
        project_id=job.project_id,
        celery_task_id=job.celery_task_id,
        queue_name=cast(JobQueueName, job.queue_name),
        job_type=job.job_type,
        status=cast(JobStatus, job.status),
        progress_pct=job.progress_pct,
        result_json=job.result_json,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.get("", response_model=list[BackgroundJobOut])
async def list_jobs(
    current_user: CurrentUserDep,
    session: TenantSessionDep,
    project_id: Annotated[UUID | None, Query()] = None,
) -> list[BackgroundJobOut]:
    """List background jobs for the authenticated tenant, optionally filtered by project."""
    stmt = select(BackgroundJob).where(BackgroundJob.tenant_id == current_user.tenant_id)
    if project_id is not None:
        stmt = stmt.where(BackgroundJob.project_id == project_id)
    stmt = stmt.order_by(BackgroundJob.created_at.desc())
    rows = list((await session.execute(stmt)).scalars())
    return [_to_job_out(row) for row in rows]


@router.get("/{job_id}", response_model=BackgroundJobOut)
async def get_job(
    job_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> BackgroundJobOut:
    """Retrieve a single background job status by ID within the authenticated tenant."""
    job = (
        await session.execute(
            select(BackgroundJob).where(
                BackgroundJob.id == job_id,
                BackgroundJob.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Background job not found.",
        )
    return _to_job_out(job)
