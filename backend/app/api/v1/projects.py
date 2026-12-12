"""Project CRUD endpoints scoped to the authenticated tenant via RLS."""

from __future__ import annotations

from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import ProjectCreate, ProjectOut, ProjectUpdate
from app.db.models import Project

router = APIRouter(prefix="/projects", tags=["projects"])


def _to_project_out(project: Project) -> ProjectOut:
    return ProjectOut(
        id=project.id,
        tenant_id=project.tenant_id,
        name=project.name,
        vertical=project.vertical,
        description=project.description,
        mass_balance_epsilon=float(project.mass_balance_epsilon),
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.get("", response_model=list[ProjectOut])
async def list_projects(
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[ProjectOut]:
    """List all projects belonging to the authenticated tenant."""
    rows = list(
        (
            await session.execute(
                select(Project)
                .where(Project.tenant_id == current_user.tenant_id)
                .order_by(Project.created_at.desc())
            )
        ).scalars()
    )
    return [_to_project_out(row) for row in rows]


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> ProjectOut:
    """Create a new formulation / molecular R&D project in the current tenant."""
    project = Project(
        tenant_id=current_user.tenant_id,
        name=payload.name.strip(),
        vertical=payload.vertical.strip(),
        description=payload.description,
        mass_balance_epsilon=Decimal(str(payload.mass_balance_epsilon)),
        created_by=current_user.id,
    )
    session.add(project)
    await session.flush()
    return _to_project_out(project)


@router.get("/{project_id}", response_model=ProjectOut)
async def get_project(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> ProjectOut:
    """Fetch a single project by ID within the authenticated tenant."""
    project = (
        await session.execute(
            select(Project).where(
                Project.id == project_id,
                Project.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return _to_project_out(project)


@router.patch("/{project_id}", response_model=ProjectOut)
async def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> ProjectOut:
    """Update mutable metadata of a project within the authenticated tenant."""
    project = (
        await session.execute(
            select(Project).where(
                Project.id == project_id,
                Project.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")

    if payload.name is not None:
        project.name = payload.name.strip()
    if payload.vertical is not None:
        project.vertical = payload.vertical.strip()
    if payload.description is not None:
        project.description = payload.description
    if payload.mass_balance_epsilon is not None:
        project.mass_balance_epsilon = Decimal(str(payload.mass_balance_epsilon))

    await session.flush()
    return _to_project_out(project)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Delete a project within the authenticated tenant."""
    project = (
        await session.execute(
            select(Project).where(
                Project.id == project_id,
                Project.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    await session.delete(project)
    await session.flush()
