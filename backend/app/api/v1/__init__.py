"""API v1 router aggregating auth, projects, ETL, retrotest, optimizations, molecules, and jobs."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.demos import router as demos_router
from app.api.v1.etl import router as etl_router
from app.api.v1.ingredients import router as ingredients_router
from app.api.v1.jobs import router as jobs_router
from app.api.v1.molecules import router as molecules_router
from app.api.v1.optimizations import router as optimizations_router
from app.api.v1.projects import router as projects_router
from app.api.v1.retrotest import router as retrotest_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(auth_router)
api_v1_router.include_router(demos_router)
api_v1_router.include_router(projects_router)
api_v1_router.include_router(ingredients_router)
api_v1_router.include_router(etl_router)
api_v1_router.include_router(retrotest_router)
api_v1_router.include_router(optimizations_router)
api_v1_router.include_router(molecules_router)
api_v1_router.include_router(jobs_router)
