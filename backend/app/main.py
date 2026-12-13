"""FormSynth (ФормСинтез) FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import api_v1_router
from app.api.v1.health import router as health_router
from app.core.config import get_settings
from app.db.session import dispose_db


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and clean database engine disposal on shutdown."""
    yield
    await dispose_db()


def create_app() -> FastAPI:
    """Create and configure the FormSynth FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title="FormSynth API",
        description="Industrial R&D formulation and molecular design platform",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list
        or ["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(api_v1_router)
    return application


app = create_app()
