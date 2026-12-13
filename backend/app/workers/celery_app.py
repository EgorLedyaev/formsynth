"""Celery app configured with dedicated cpu_etl and gpu_compute task queues."""

from __future__ import annotations

from celery import Celery

from app.core.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "formsynth",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
    include=[
        "app.workers.etl_tasks",
        "app.workers.ml_tasks",
    ],
)

celery_app.conf.update(
    task_always_eager=_settings.celery_task_always_eager,
    task_eager_propagates=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_default_queue="cpu_etl",
    task_routes={
        "app.workers.etl_tasks.*": {"queue": "cpu_etl"},
        "app.workers.ml_tasks.run_molecular_design_task": {"queue": "gpu_compute"},
        "app.workers.ml_tasks.*": {"queue": "gpu_compute"},
    },
    timezone="UTC",
    enable_utc=True,
)
