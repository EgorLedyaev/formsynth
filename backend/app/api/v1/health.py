"""Health check endpoint verifying database, Redis, and hybrid ComputeBackend config."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from redis.asyncio import Redis
from sqlalchemy import text

from app.api.deps import DbSessionDep
from app.api.schemas import HealthResponse
from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(session: DbSessionDep) -> HealthResponse:
    """Return service health for database, Redis broker, and active compute backend."""
    settings = get_settings()

    db_status = "ok"
    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {type(exc).__name__}"

    if settings.celery_task_always_eager:
        redis_status = "eager"
    else:
        redis_status = "ok"
        client: Redis | None = None
        try:
            client = Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            await client.ping()
        except Exception:
            redis_status = "unavailable"
        finally:
            if client is not None:
                await client.aclose()

    overall_status: Literal["ok", "degraded"] = (
        "ok" if db_status == "ok" and redis_status in {"ok", "eager"} else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        db=db_status,
        redis=redis_status,
        compute_backend=settings.compute_backend,
    )
