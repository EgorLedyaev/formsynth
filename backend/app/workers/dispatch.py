"""Non-blocking Celery task dispatcher for async FastAPI route handlers."""

from __future__ import annotations

from typing import Any

from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings


async def dispatch_celery_task(
    task: Any,
    *,
    kwargs: dict[str, Any],
    queue: str,
) -> Any:
    """Dispatch a Celery task without blocking the FastAPI asyncio event loop.

    When ``celery_task_always_eager`` is enabled (local laptop / SQLite dev mode),
    ``task.apply_async`` runs synchronously on the calling thread. Offloading it via
    ``starlette.concurrency.run_in_threadpool`` keeps the asyncio event loop responsive
    for concurrent probes such as ``/health`` and job status polling.
    """
    settings = get_settings()
    if settings.celery_task_always_eager:
        return await run_in_threadpool(lambda: task.apply_async(kwargs=kwargs, queue=queue))
    return task.apply_async(kwargs=kwargs, queue=queue)
