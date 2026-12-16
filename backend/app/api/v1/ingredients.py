"""CRUD endpoints for project ingredients, CSV catalog import, constraints, and target specs."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    ForbiddenPairCreate,
    ForbiddenPairOut,
    GroupConstraintCreate,
    GroupConstraintOut,
    IngredientCreate,
    IngredientCsvImportOut,
    IngredientOut,
    IngredientUpdate,
    RatioConstraintCreate,
    RatioConstraintOut,
    TargetDirection,
    TargetSpecCreate,
    TargetSpecOut,
    TargetSpecUpdate,
)
from app.db.models import (
    ForbiddenIngredientPair,
    Ingredient,
    IngredientGroupConstraint,
    IngredientRatioConstraint,
    IngredientSynonym,
    Project,
    TargetSpec,
)
from app.etl.parsers import parse_ingredients_catalog_csv
from app.etl.synonyms import normalize_synonym_text

router = APIRouter(prefix="/projects/{project_id}", tags=["ingredients_constraints_targets"])
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


async def _ensure_project(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
) -> Project:
    project = (
        await session.execute(
            select(Project).where(Project.id == project_id, Project.tenant_id == tenant_id)
        )
    ).scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


def _to_ingredient_out(ing: Ingredient) -> IngredientOut:
    props = (
        {str(k): float(v) for k, v in ing.properties_json.items()}
        if isinstance(ing.properties_json, dict)
        else {}
    )
    return IngredientOut(
        id=ing.id,
        project_id=ing.project_id,
        canonical_code=ing.canonical_code,
        canonical_name=ing.canonical_name,
        category=ing.category,
        price_rub_per_kg=float(ing.price_rub_per_kg),
        min_pct=float(ing.min_pct),
        max_pct=float(ing.max_pct),
        is_import_replaced=ing.is_import_replaced,
        synonyms=[syn.synonym_text for syn in ing.synonyms],
        properties=props,
    )


def _to_target_out(spec: TargetSpec) -> TargetSpecOut:
    return TargetSpecOut(
        id=spec.id,
        project_id=spec.project_id,
        property_name=spec.property_name,
        unit=spec.unit,
        min_limit=spec.min_limit,
        max_limit=spec.max_limit,
        direction=cast(TargetDirection, spec.direction),
        is_cost_target=spec.is_cost_target,
    )


# --- Ingredients ---


@router.get("/ingredients", response_model=list[IngredientOut])
async def list_ingredients(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[IngredientOut]:
    """List all canonical ingredients with synonyms for a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    rows = list(
        (
            await session.execute(
                select(Ingredient)
                .options(selectinload(Ingredient.synonyms))
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )
    return [_to_ingredient_out(row) for row in rows]


@router.post("/ingredients", response_model=IngredientOut, status_code=status.HTTP_201_CREATED)
async def create_ingredient(
    project_id: UUID,
    payload: IngredientCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> IngredientOut:
    """Create a canonical ingredient and optional synonym mappings."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)

    code = payload.canonical_code.strip()
    existing = (
        await session.execute(
            select(Ingredient).where(
                Ingredient.project_id == project_id,
                Ingredient.tenant_id == current_user.tenant_id,
                Ingredient.canonical_code == code,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Ingredient with canonical_code '{code}' already exists in this project.",
        )

    ing = Ingredient(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        canonical_code=code,
        canonical_name=payload.canonical_name.strip(),
        category=payload.category.strip() if payload.category else None,
        price_rub_per_kg=Decimal(str(payload.price_rub_per_kg)),
        min_pct=Decimal(str(payload.min_pct)),
        max_pct=Decimal(str(payload.max_pct)),
        is_import_replaced=payload.is_import_replaced,
        properties_json=dict(payload.properties) if payload.properties else None,
    )
    session.add(ing)
    await session.flush()

    seen_norm: set[str] = set()
    for raw_syn in payload.synonyms:
        syn_text = raw_syn.strip()
        if not syn_text:
            continue
        norm = normalize_synonym_text(syn_text)
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        dup = (
            await session.execute(
                select(IngredientSynonym).where(
                    IngredientSynonym.tenant_id == current_user.tenant_id,
                    IngredientSynonym.project_id == project_id,
                    IngredientSynonym.normalized_text == norm,
                )
            )
        ).scalar_one_or_none()
        if dup is None:
            session.add(
                IngredientSynonym(
                    tenant_id=current_user.tenant_id,
                    project_id=project_id,
                    ingredient_id=ing.id,
                    synonym_text=syn_text,
                    normalized_text=norm,
                )
            )

    await session.flush()
    loaded = (
        await session.execute(
            select(Ingredient)
            .options(selectinload(Ingredient.synonyms))
            .where(Ingredient.id == ing.id, Ingredient.tenant_id == current_user.tenant_id)
        )
    ).scalar_one()
    return _to_ingredient_out(loaded)


@router.patch("/ingredients/{ingredient_id}", response_model=IngredientOut)
async def update_ingredient(
    project_id: UUID,
    ingredient_id: UUID,
    payload: IngredientUpdate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> IngredientOut:
    """Update pricing, bounds, metadata, or synonyms of an existing ingredient."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    ing = (
        await session.execute(
            select(Ingredient)
            .options(selectinload(Ingredient.synonyms))
            .where(
                Ingredient.id == ingredient_id,
                Ingredient.project_id == project_id,
                Ingredient.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if ing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingredient not found.")

    if payload.canonical_code is not None:
        new_code = payload.canonical_code.strip()
        if new_code != ing.canonical_code:
            duplicate = (
                await session.execute(
                    select(Ingredient).where(
                        Ingredient.project_id == project_id,
                        Ingredient.tenant_id == current_user.tenant_id,
                        Ingredient.canonical_code == new_code,
                        Ingredient.id != ingredient_id,
                    )
                )
            ).scalar_one_or_none()
            if duplicate is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        f"Ingredient with canonical_code '{new_code}' "
                        "already exists in this project."
                    ),
                )
        ing.canonical_code = new_code
    if payload.canonical_name is not None:
        ing.canonical_name = payload.canonical_name.strip()
    if payload.category is not None:
        ing.category = payload.category.strip() or None
    if payload.price_rub_per_kg is not None:
        ing.price_rub_per_kg = Decimal(str(payload.price_rub_per_kg))

    new_min = Decimal(str(payload.min_pct)) if payload.min_pct is not None else ing.min_pct
    new_max = Decimal(str(payload.max_pct)) if payload.max_pct is not None else ing.max_pct
    if new_min > new_max:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="min_pct must be <= max_pct.",
        )
    ing.min_pct = new_min
    ing.max_pct = new_max

    if payload.is_import_replaced is not None:
        ing.is_import_replaced = payload.is_import_replaced

    if payload.properties is not None:
        ing.properties_json = dict(payload.properties) if payload.properties else None

    if payload.synonyms is not None:
        await session.execute(
            delete(IngredientSynonym).where(
                IngredientSynonym.ingredient_id == ing.id,
                IngredientSynonym.tenant_id == current_user.tenant_id,
            )
        )
        await session.flush()
        seen_norm: set[str] = set()
        for raw_syn in payload.synonyms:
            syn_text = raw_syn.strip()
            if not syn_text:
                continue
            norm = normalize_synonym_text(syn_text)
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            existing_other = (
                await session.execute(
                    select(IngredientSynonym).where(
                        IngredientSynonym.tenant_id == current_user.tenant_id,
                        IngredientSynonym.project_id == project_id,
                        IngredientSynonym.normalized_text == norm,
                    )
                )
            ).scalar_one_or_none()
            if existing_other is None:
                session.add(
                    IngredientSynonym(
                        tenant_id=current_user.tenant_id,
                        project_id=project_id,
                        ingredient_id=ing.id,
                        synonym_text=syn_text,
                        normalized_text=norm,
                    )
                )

    await session.flush()
    await session.refresh(ing, attribute_names=["synonyms"])
    return _to_ingredient_out(ing)


@router.delete("/ingredients/{ingredient_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_ingredient(
    project_id: UUID,
    ingredient_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Delete an ingredient from a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    ing = (
        await session.execute(
            select(Ingredient).where(
                Ingredient.id == ingredient_id,
                Ingredient.project_id == project_id,
                Ingredient.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if ing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingredient not found.")
    await session.delete(ing)


@router.post("/ingredients/import-csv", response_model=IngredientCsvImportOut)
async def import_ingredients_csv(
    project_id: UUID,
    file: Annotated[UploadFile, File(...)],
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> IngredientCsvImportOut:
    """Import raw material catalog CSV including synonyms and bidirectional forbidden pairs."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded CSV file exceeds the 25 MB limit.",
        )
    try:
        catalog_rows = parse_ingredients_catalog_csv(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    existing_ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    by_code: dict[str, Ingredient] = {ing.canonical_code: ing for ing in existing_ings}

    existing_syn_norms: set[str] = set(
        (
            await session.execute(
                select(IngredientSynonym.normalized_text).where(
                    IngredientSynonym.project_id == project_id,
                    IngredientSynonym.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )

    imported_ingredients = 0
    imported_synonyms = 0

    for row in catalog_rows:
        ing = by_code.get(row.canonical_code)
        if ing is None:
            ing = Ingredient(
                tenant_id=current_user.tenant_id,
                project_id=project_id,
                canonical_code=row.canonical_code,
                canonical_name=row.canonical_name,
                category=row.category,
                price_rub_per_kg=Decimal(str(row.price_rub_per_kg)),
                min_pct=Decimal(str(row.min_pct)),
                max_pct=Decimal(str(row.max_pct)),
                is_import_replaced=row.is_import_replaced,
            )
            session.add(ing)
            await session.flush()
            by_code[row.canonical_code] = ing
            imported_ingredients += 1
        else:
            ing.canonical_name = row.canonical_name
            ing.category = row.category
            ing.price_rub_per_kg = Decimal(str(row.price_rub_per_kg))
            ing.min_pct = Decimal(str(row.min_pct))
            ing.max_pct = Decimal(str(row.max_pct))
            ing.is_import_replaced = row.is_import_replaced
            imported_ingredients += 1

        for syn_text in row.synonyms:
            norm = normalize_synonym_text(syn_text)
            if not norm or norm in existing_syn_norms:
                continue
            session.add(
                IngredientSynonym(
                    tenant_id=current_user.tenant_id,
                    project_id=project_id,
                    ingredient_id=ing.id,
                    synonym_text=syn_text,
                    normalized_text=norm,
                )
            )
            existing_syn_norms.add(norm)
            imported_synonyms += 1

    await session.flush()

    # Second pass: bidirectional forbidden pairs normalized to a_id < b_id
    existing_pairs: set[tuple[UUID, UUID]] = {
        (row[0], row[1])
        for row in (
            await session.execute(
                select(
                    ForbiddenIngredientPair.ingredient_a_id,
                    ForbiddenIngredientPair.ingredient_b_id,
                ).where(
                    ForbiddenIngredientPair.project_id == project_id,
                    ForbiddenIngredientPair.tenant_id == current_user.tenant_id,
                )
            )
        ).all()
    }

    imported_pairs = 0
    for row in catalog_rows:
        ing_a = by_code.get(row.canonical_code)
        if ing_a is None:
            continue
        for other_code in row.forbidden_with:
            ing_b = by_code.get(other_code)
            if ing_b is None or ing_a.id == ing_b.id:
                continue
            ordered = (ing_a.id, ing_b.id) if ing_a.id < ing_b.id else (ing_b.id, ing_a.id)
            if ordered in existing_pairs:
                continue
            session.add(
                ForbiddenIngredientPair(
                    tenant_id=current_user.tenant_id,
                    project_id=project_id,
                    ingredient_a_id=ordered[0],
                    ingredient_b_id=ordered[1],
                    reason=f"Imported from catalog CSV ({row.canonical_code} <-> {other_code})",
                )
            )
            existing_pairs.add(ordered)
            imported_pairs += 1

    await session.flush()

    all_ings = list(
        (
            await session.execute(
                select(Ingredient)
                .options(selectinload(Ingredient.synonyms))
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
                .order_by(Ingredient.canonical_code.asc())
            )
        ).scalars()
    )

    return IngredientCsvImportOut(
        imported_ingredients=imported_ingredients,
        imported_synonyms=imported_synonyms,
        imported_forbidden_pairs=imported_pairs,
        ingredients=[_to_ingredient_out(i) for i in all_ings],
    )


# --- Forbidden Pairs ---


@router.get("/constraints/forbidden-pairs", response_model=list[ForbiddenPairOut])
async def list_forbidden_pairs(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[ForbiddenPairOut]:
    """List incompatible ingredient pairs for a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    pairs = list(
        (
            await session.execute(
                select(ForbiddenIngredientPair).where(
                    ForbiddenIngredientPair.project_id == project_id,
                    ForbiddenIngredientPair.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    code_by_id = {ing.id: ing.canonical_code for ing in ings}
    return [
        ForbiddenPairOut(
            id=p.id,
            project_id=p.project_id,
            ingredient_a_id=p.ingredient_a_id,
            ingredient_b_id=p.ingredient_b_id,
            ingredient_a_code=code_by_id.get(p.ingredient_a_id, ""),
            ingredient_b_code=code_by_id.get(p.ingredient_b_id, ""),
            reason=p.reason,
        )
        for p in pairs
    ]


@router.post(
    "/constraints/forbidden-pairs",
    response_model=ForbiddenPairOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_forbidden_pair(
    project_id: UUID,
    payload: ForbiddenPairCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> ForbiddenPairOut:
    """Create a hard incompatibility constraint (normalized to a_id < b_id)."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    a_id, b_id = (
        (payload.ingredient_a_id, payload.ingredient_b_id)
        if payload.ingredient_a_id < payload.ingredient_b_id
        else (payload.ingredient_b_id, payload.ingredient_a_id)
    )

    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                    Ingredient.id.in_([a_id, b_id]),
                )
            )
        ).scalars()
    )
    if len(ings) != 2:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Both ingredients must exist within this project.",
        )

    existing = (
        await session.execute(
            select(ForbiddenIngredientPair).where(
                ForbiddenIngredientPair.project_id == project_id,
                ForbiddenIngredientPair.tenant_id == current_user.tenant_id,
                ForbiddenIngredientPair.ingredient_a_id == a_id,
                ForbiddenIngredientPair.ingredient_b_id == b_id,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This forbidden ingredient pair already exists.",
        )

    pair = ForbiddenIngredientPair(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        ingredient_a_id=a_id,
        ingredient_b_id=b_id,
        reason=payload.reason,
    )
    session.add(pair)
    await session.flush()

    code_by_id = {ing.id: ing.canonical_code for ing in ings}
    return ForbiddenPairOut(
        id=pair.id,
        project_id=pair.project_id,
        ingredient_a_id=pair.ingredient_a_id,
        ingredient_b_id=pair.ingredient_b_id,
        ingredient_a_code=code_by_id[a_id],
        ingredient_b_code=code_by_id[b_id],
        reason=pair.reason,
    )


@router.delete(
    "/constraints/forbidden-pairs/{pair_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_forbidden_pair(
    project_id: UUID,
    pair_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Remove a forbidden ingredient pair."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    pair = (
        await session.execute(
            select(ForbiddenIngredientPair).where(
                ForbiddenIngredientPair.id == pair_id,
                ForbiddenIngredientPair.project_id == project_id,
                ForbiddenIngredientPair.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if pair is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Forbidden pair not found.",
        )
    await session.delete(pair)


# --- Group Constraints ---


@router.get("/constraints/groups", response_model=list[GroupConstraintOut])
async def list_group_constraints(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[GroupConstraintOut]:
    """List aggregate group dosage constraints for a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    rows = list(
        (
            await session.execute(
                select(IngredientGroupConstraint).where(
                    IngredientGroupConstraint.project_id == project_id,
                    IngredientGroupConstraint.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    return [
        GroupConstraintOut(
            id=row.id,
            project_id=row.project_id,
            name=row.name,
            category=row.category,
            ingredient_ids=list(row.ingredient_ids or []),
            min_sum_pct=float(row.min_sum_pct),
            max_sum_pct=float(row.max_sum_pct),
        )
        for row in rows
    ]


@router.post(
    "/constraints/groups",
    response_model=GroupConstraintOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_group_constraint(
    project_id: UUID,
    payload: GroupConstraintCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> GroupConstraintOut:
    """Create a group sum dosage constraint across a category or explicit ingredient list."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    cleaned_category = (
        payload.category.strip() if payload.category and payload.category.strip() else None
    )
    unique_ing_ids = list(dict.fromkeys(payload.ingredient_ids))
    if not cleaned_category and not unique_ing_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Group constraint must specify either a non-empty category "
                "or at least one ingredient_id."
            ),
        )
    if unique_ing_ids:
        found_ids = set(
            (
                await session.execute(
                    select(Ingredient.id).where(
                        Ingredient.project_id == project_id,
                        Ingredient.tenant_id == current_user.tenant_id,
                        Ingredient.id.in_(unique_ing_ids),
                    )
                )
            ).scalars()
        )
        missing_ids = [str(iid) for iid in unique_ing_ids if iid not in found_ids]
        if missing_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "One or more ingredient_ids do not belong to this project: "
                    f"{', '.join(missing_ids)}."
                ),
            )

    group = IngredientGroupConstraint(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        name=payload.name.strip(),
        category=cleaned_category,
        ingredient_ids=unique_ing_ids,
        min_sum_pct=Decimal(str(payload.min_sum_pct)),
        max_sum_pct=Decimal(str(payload.max_sum_pct)),
    )
    session.add(group)
    await session.flush()
    return GroupConstraintOut(
        id=group.id,
        project_id=group.project_id,
        name=group.name,
        category=group.category,
        ingredient_ids=list(group.ingredient_ids or []),
        min_sum_pct=float(group.min_sum_pct),
        max_sum_pct=float(group.max_sum_pct),
    )


@router.delete(
    "/constraints/groups/{group_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_group_constraint(
    project_id: UUID,
    group_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Delete a group dosage constraint."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    group = (
        await session.execute(
            select(IngredientGroupConstraint).where(
                IngredientGroupConstraint.id == group_id,
                IngredientGroupConstraint.project_id == project_id,
                IngredientGroupConstraint.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if group is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Group constraint not found.",
        )
    await session.delete(group)


# --- Ratio Constraints (A / B in [min_ratio, max_ratio]) ---


@router.get("/ratio-constraints", response_model=list[RatioConstraintOut])
async def list_ratio_constraints(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[RatioConstraintOut]:
    """List linear ingredient ratio constraints (A / B) for a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    rows = list(
        (
            await session.execute(
                select(IngredientRatioConstraint).where(
                    IngredientRatioConstraint.project_id == project_id,
                    IngredientRatioConstraint.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                )
            )
        ).scalars()
    )
    code_by_id = {ing.id: ing.canonical_code for ing in ings}
    return [
        RatioConstraintOut(
            id=row.id,
            project_id=row.project_id,
            name=row.name,
            numerator_ingredient_id=row.numerator_ingredient_id,
            denominator_ingredient_id=row.denominator_ingredient_id,
            numerator_code=code_by_id.get(row.numerator_ingredient_id, ""),
            denominator_code=code_by_id.get(row.denominator_ingredient_id, ""),
            min_ratio=float(row.min_ratio) if row.min_ratio is not None else None,
            max_ratio=float(row.max_ratio) if row.max_ratio is not None else None,
        )
        for row in rows
    ]


@router.post(
    "/ratio-constraints",
    response_model=RatioConstraintOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_ratio_constraint(
    project_id: UUID,
    payload: RatioConstraintCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> RatioConstraintOut:
    """Create a linear ingredient ratio constraint (A / B in [min_ratio, max_ratio])."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    ings = list(
        (
            await session.execute(
                select(Ingredient).where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == current_user.tenant_id,
                    Ingredient.id.in_(
                        [payload.numerator_ingredient_id, payload.denominator_ingredient_id]
                    ),
                )
            )
        ).scalars()
    )
    if len(ings) != 2:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Both numerator and denominator ingredients must exist within this project.",
        )

    constraint = IngredientRatioConstraint(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        name=payload.name.strip(),
        numerator_ingredient_id=payload.numerator_ingredient_id,
        denominator_ingredient_id=payload.denominator_ingredient_id,
        min_ratio=payload.min_ratio,
        max_ratio=payload.max_ratio,
    )
    session.add(constraint)
    await session.flush()

    code_by_id = {ing.id: ing.canonical_code for ing in ings}
    return RatioConstraintOut(
        id=constraint.id,
        project_id=constraint.project_id,
        name=constraint.name,
        numerator_ingredient_id=constraint.numerator_ingredient_id,
        denominator_ingredient_id=constraint.denominator_ingredient_id,
        numerator_code=code_by_id[payload.numerator_ingredient_id],
        denominator_code=code_by_id[payload.denominator_ingredient_id],
        min_ratio=float(constraint.min_ratio) if constraint.min_ratio is not None else None,
        max_ratio=float(constraint.max_ratio) if constraint.max_ratio is not None else None,
    )


@router.delete(
    "/ratio-constraints/{constraint_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_ratio_constraint(
    project_id: UUID,
    constraint_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Delete an ingredient ratio constraint."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    constraint = (
        await session.execute(
            select(IngredientRatioConstraint).where(
                IngredientRatioConstraint.id == constraint_id,
                IngredientRatioConstraint.project_id == project_id,
                IngredientRatioConstraint.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if constraint is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ratio constraint not found.",
        )
    await session.delete(constraint)


# --- Target Specs ---


@router.get("/targets", response_model=list[TargetSpecOut])
async def list_targets(
    project_id: UUID,
    current_user: CurrentUserDep,
    session: TenantSessionDep,
) -> list[TargetSpecOut]:
    """List GOST/TU target property specifications for a project."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    rows = list(
        (
            await session.execute(
                select(TargetSpec)
                .where(
                    TargetSpec.project_id == project_id,
                    TargetSpec.tenant_id == current_user.tenant_id,
                )
                .order_by(TargetSpec.property_name.asc())
            )
        ).scalars()
    )
    return [_to_target_out(row) for row in rows]


@router.post("/targets", response_model=TargetSpecOut, status_code=status.HTTP_201_CREATED)
async def create_target(
    project_id: UUID,
    payload: TargetSpecCreate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> TargetSpecOut:
    """Create a GOST/TU target property specification."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    prop_name = payload.property_name.strip()
    existing = (
        await session.execute(
            select(TargetSpec).where(
                TargetSpec.project_id == project_id,
                TargetSpec.tenant_id == current_user.tenant_id,
                TargetSpec.property_name == prop_name,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Target spec for '{prop_name}' already exists.",
        )

    spec = TargetSpec(
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        property_name=prop_name,
        unit=payload.unit.strip() if payload.unit else None,
        min_limit=payload.min_limit,
        max_limit=payload.max_limit,
        direction=payload.direction,
        is_cost_target=payload.is_cost_target,
    )
    session.add(spec)
    await session.flush()
    return _to_target_out(spec)


@router.patch("/targets/{target_id}", response_model=TargetSpecOut)
async def update_target(
    project_id: UUID,
    target_id: UUID,
    payload: TargetSpecUpdate,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> TargetSpecOut:
    """Update limits, unit, or optimization direction of a target spec."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    spec = (
        await session.execute(
            select(TargetSpec).where(
                TargetSpec.id == target_id,
                TargetSpec.project_id == project_id,
                TargetSpec.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if spec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target spec not found.")

    updates = payload.model_dump(exclude_unset=True)
    if "property_name" in updates and updates["property_name"] is not None:
        new_prop_name = str(updates["property_name"]).strip()
        if new_prop_name != spec.property_name:
            duplicate_spec = (
                await session.execute(
                    select(TargetSpec).where(
                        TargetSpec.project_id == project_id,
                        TargetSpec.tenant_id == current_user.tenant_id,
                        TargetSpec.property_name == new_prop_name,
                        TargetSpec.id != target_id,
                    )
                )
            ).scalar_one_or_none()
            if duplicate_spec is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Target spec for '{new_prop_name}' already exists.",
                )
        spec.property_name = new_prop_name
    if "unit" in updates:
        raw_u = updates["unit"]
        spec.unit = str(raw_u).strip() if raw_u else None
    if "min_limit" in updates:
        spec.min_limit = updates["min_limit"]
    if "max_limit" in updates:
        spec.max_limit = updates["max_limit"]
    if "direction" in updates and updates["direction"] is not None:
        spec.direction = updates["direction"]
    if "is_cost_target" in updates and updates["is_cost_target"] is not None:
        spec.is_cost_target = bool(updates["is_cost_target"])

    if (
        spec.min_limit is not None
        and spec.max_limit is not None
        and spec.min_limit > spec.max_limit
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="min_limit must be <= max_limit.",
        )

    await session.flush()
    return _to_target_out(spec)


@router.delete("/targets/{target_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_target(
    project_id: UUID,
    target_id: UUID,
    current_user: WriteUserDep,
    session: TenantSessionDep,
) -> None:
    """Delete a target specification."""
    await _ensure_project(session, tenant_id=current_user.tenant_id, project_id=project_id)
    spec = (
        await session.execute(
            select(TargetSpec).where(
                TargetSpec.id == target_id,
                TargetSpec.project_id == project_id,
                TargetSpec.tenant_id == current_user.tenant_id,
            )
        )
    ).scalar_one_or_none()
    if spec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target spec not found.")
    await session.delete(spec)
