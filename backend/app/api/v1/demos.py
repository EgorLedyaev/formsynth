"""Stage 3.5 air-gapped Demo Templates catalog and one-click project bootstrap routes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUserDep, TenantSessionDep, WriteUserDep
from app.api.schemas import (
    CreateDemoProjectRequest,
    CreateDemoProjectResponse,
    DataProvenance,
    DemoTemplateOut,
    OptimizationRunAcceptedOut,
    OptimizationRunCreate,
    ProjectOut,
    RetrotestRunAcceptedOut,
    RetrotestRunCreate,
    TargetDirection,
)
from app.api.v1.optimizations import create_optimization_run
from app.api.v1.retrotest import create_retrotest_run
from app.db.models import (
    BatchIngredient,
    BatchProcessParam,
    BatchProperty,
    ExperimentBatch,
    ForbiddenIngredientPair,
    Ingredient,
    IngredientRatioConstraint,
    IngredientSynonym,
    ProcessParamDefinition,
    Project,
    SynonymAuditLog,
    TargetSpec,
)
from app.db.rls import set_tenant_context
from app.etl.cleaner import ParsedNumber, parse_date_value, parse_numeric_value
from app.etl.parsers import parse_csv, parse_excel, parse_ingredients_catalog_csv
from app.etl.synonyms import CatalogIngredientEntry, normalize_synonym_text, suggest_column_mapping
from app.etl.validators import (
    DEFAULT_MASS_BALANCE_EPSILON,
    TargetLimitCheck,
    calculate_batch_cost,
    check_ingredient_bounds,
    check_mass_balance,
    detect_outliers_for_property,
    evaluate_passed_spec,
)

router = APIRouter(tags=["demos"])

_MANIFEST_REL_PATH = Path("data") / "benchmarks" / "manifest.json"
_FOUR_DP = Decimal("0.0001")
_VALID_DIRECTIONS: frozenset[str] = frozenset({"maximize", "minimize", "target_range"})
_VALID_PROVENANCES: frozenset[str] = frozenset({"open_real_lab", "synthetic_demo"})
_VALID_MATCH_METHODS: frozenset[str] = frozenset({"exact", "normalized", "token_fuzzy", "manual"})


@dataclass(frozen=True, slots=True)
class _DemoTemplateSpec:
    """Internal strongly-typed view of one entry in data/benchmarks/manifest.json."""

    template_id: str
    title: str
    vertical: str
    vertical_label_ru: str
    description: str
    data_provenance: DataProvenance
    source_name: str
    source_url: str | None
    license: str
    n_batches_demo: int
    n_batches_full: int
    ingredient_count: int
    ingredient_codes: tuple[str, ...]
    process_param_columns: tuple[str, ...]
    target_names: tuple[str, ...]
    has_forbidden_pairs: bool
    highlights: tuple[str, ...]
    normalization_note: str
    tags: tuple[str, ...]
    demo_slice_rel: str
    prices_limits_rel: str
    targets_rel: str | None
    ratio_constraints_rel: str | None = None

    def to_out(self) -> DemoTemplateOut:
        return DemoTemplateOut(
            template_id=self.template_id,
            title=self.title,
            vertical=self.vertical,
            vertical_label_ru=self.vertical_label_ru,
            description=self.description,
            data_provenance=self.data_provenance,
            source_name=self.source_name,
            source_url=self.source_url,
            license=self.license,
            n_batches_demo=self.n_batches_demo,
            n_batches_full=self.n_batches_full,
            ingredient_count=self.ingredient_count,
            target_names=list(self.target_names),
            has_forbidden_pairs=self.has_forbidden_pairs,
            highlights=list(self.highlights),
            normalization_note=self.normalization_note,
            tags=list(self.tags),
        )


@dataclass(slots=True)
class _StagedIngredient:
    ingredient_id: UUID
    canonical_code: str
    raw_column_name: str
    raw_share_pct: Decimal
    effective_share_pct: Decimal
    out_of_bounds_flag: bool


@dataclass(slots=True)
class _StagedProcessParam:
    param_def_id: UUID
    parsed: ParsedNumber


@dataclass(slots=True)
class _StagedProperty:
    property_name: str
    target_spec_id: UUID | None
    parsed: ParsedNumber
    outlier_suspect: bool = False
    modified_z_score: float | None = None
    outlier_reason: str | None = None


@dataclass(slots=True)
class _StagedBatch:
    batch_code: str
    experiment_date: date | None
    technologist_note: str | None
    mass_sum_pct: Decimal | None
    mass_balance_error: bool
    cost_per_ton_rub: Decimal | None
    ingredients: list[_StagedIngredient] = field(default_factory=list)
    process_params: list[_StagedProcessParam] = field(default_factory=list)
    properties: list[_StagedProperty] = field(default_factory=list)


def _resolve_repo_root() -> Path:
    """Locate local repository root containing data/benchmarks/manifest.json (air-gapped)."""
    here = Path(__file__).resolve()
    candidates: list[Path] = [
        *here.parents,
        Path.cwd().resolve(),
        Path("/app"),
    ]
    seen: set[Path] = set()
    for base in candidates:
        if base in seen:
            continue
        seen.add(base)
        if (base / _MANIFEST_REL_PATH).is_file():
            return base
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Local demo benchmark manifest (data/benchmarks/manifest.json) not found on disk.",
    )


def _resolve_local_file(repo_root: Path, rel_path: str) -> Path:
    """Resolve a manifest-referenced file strictly inside repo_root (no traversal, no HTTP)."""
    resolved = (repo_root / rel_path).resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Invalid demo asset path outside repository root: {rel_path}",
        ) from exc
    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Local demo asset file not found: {rel_path}",
        )
    return resolved


def _load_demo_manifest() -> tuple[Path, list[_DemoTemplateSpec]]:
    """Read and parse local data/benchmarks/manifest.json strictly from disk."""
    repo_root = _resolve_repo_root()
    manifest_path = repo_root / _MANIFEST_REL_PATH
    raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_templates = raw_data.get("templates", [])
    if not isinstance(raw_templates, list):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Malformed local demo manifest: 'templates' must be a list.",
        )

    specs: list[_DemoTemplateSpec] = []
    for item in raw_templates:
        if not isinstance(item, dict):
            continue
        provenance_raw = str(item["data_provenance"])
        if provenance_raw not in _VALID_PROVENANCES:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Unsupported data_provenance in manifest: {provenance_raw}",
            )
        files_obj = item.get("files") or {}
        if not isinstance(files_obj, dict):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Malformed 'files' block for template '{item.get('template_id')}'.",
            )
        raw_source_url = item.get("source_url")
        raw_targets_rel = files_obj.get("targets")
        raw_ratio_rel = files_obj.get("ratio_constraints")
        specs.append(
            _DemoTemplateSpec(
                template_id=str(item["template_id"]),
                title=str(item["title"]),
                vertical=str(item["vertical"]),
                vertical_label_ru=str(item["vertical_label_ru"]),
                description=str(item["description"]),
                data_provenance=cast(DataProvenance, provenance_raw),
                source_name=str(item["source_name"]),
                source_url=str(raw_source_url) if raw_source_url is not None else None,
                license=str(item["license"]),
                n_batches_demo=int(item["n_batches_demo"]),
                n_batches_full=int(item["n_batches_full"]),
                ingredient_count=int(item["ingredient_count"]),
                ingredient_codes=tuple(str(c) for c in (item.get("ingredient_codes") or [])),
                process_param_columns=tuple(
                    str(c) for c in (item.get("process_param_columns") or [])
                ),
                target_names=tuple(str(t) for t in (item.get("target_names") or [])),
                has_forbidden_pairs=bool(item.get("has_forbidden_pairs", False)),
                highlights=tuple(str(h) for h in (item.get("highlights") or [])),
                normalization_note=str(item["normalization_note"]),
                tags=tuple(str(tag) for tag in (item.get("tags") or [])),
                demo_slice_rel=str(files_obj["demo_slice"]),
                prices_limits_rel=str(files_obj["prices_limits"]),
                targets_rel=str(raw_targets_rel) if raw_targets_rel is not None else None,
                ratio_constraints_rel=str(raw_ratio_rel) if raw_ratio_rel is not None else None,
            )
        )
    return repo_root, specs


def _extract_unit(column_name: str) -> str | None:
    if "," in column_name:
        tail = column_name.rsplit(",", maxsplit=1)[1].strip()
        if 0 < len(tail) <= 24:
            return tail
    return None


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


async def _import_catalog_from_csv(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    csv_bytes: bytes,
) -> tuple[dict[str, Ingredient], list[CatalogIngredientEntry]]:
    """Persist ingredients, synonyms, and canonical a < b forbidden pairs from prices_limits.csv."""
    catalog_rows = parse_ingredients_catalog_csv(csv_bytes)
    by_code: dict[str, Ingredient] = {}
    seen_syn_norms: set[str] = set()
    catalog_entries: list[CatalogIngredientEntry] = []

    for row in catalog_rows:
        ing = Ingredient(
            tenant_id=tenant_id,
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

        persisted_syns: list[str] = []
        for syn_text in row.synonyms:
            norm = normalize_synonym_text(syn_text)
            if not norm or norm in seen_syn_norms:
                continue
            session.add(
                IngredientSynonym(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    ingredient_id=ing.id,
                    synonym_text=syn_text,
                    normalized_text=norm,
                )
            )
            seen_syn_norms.add(norm)
            persisted_syns.append(syn_text)

        catalog_entries.append(
            CatalogIngredientEntry(
                ingredient_id=ing.id,
                canonical_code=ing.canonical_code,
                canonical_name=ing.canonical_name,
                synonyms=tuple(persisted_syns),
            )
        )

    await session.flush()

    seen_pairs: set[tuple[UUID, UUID]] = set()
    for row in catalog_rows:
        ing_a = by_code.get(row.canonical_code)
        if ing_a is None:
            continue
        for other_code in row.forbidden_with:
            ing_b = by_code.get(other_code)
            if ing_b is None or ing_a.id == ing_b.id:
                continue
            ordered = (ing_a.id, ing_b.id) if ing_a.id < ing_b.id else (ing_b.id, ing_a.id)
            if ordered in seen_pairs:
                continue
            session.add(
                ForbiddenIngredientPair(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    ingredient_a_id=ordered[0],
                    ingredient_b_id=ordered[1],
                    reason=(
                        f"Imported from demo catalog CSV ({row.canonical_code} <-> {other_code})"
                    ),
                )
            )
            seen_pairs.add(ordered)

    await session.flush()
    return by_code, catalog_entries


async def _import_ratio_constraints_from_json(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    repo_root: Path,
    ratio_constraints_rel: str,
    ingredients_by_code: dict[str, Ingredient],
) -> int:
    """Persist IngredientRatioConstraint rows from a local manifest-referenced JSON file."""
    ratio_path = _resolve_local_file(repo_root, ratio_constraints_rel)
    raw_items = json.loads(ratio_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Malformed ratio_constraints JSON: {ratio_constraints_rel}",
        )

    created = 0
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        num_code = str(item.get("numerator_code") or "").strip()
        den_code = str(item.get("denominator_code") or "").strip()
        num_ing = ingredients_by_code.get(num_code)
        den_ing = ingredients_by_code.get(den_code)
        if not name or num_ing is None or den_ing is None or num_ing.id == den_ing.id:
            continue
        min_ratio = float(item["min_ratio"]) if item.get("min_ratio") is not None else None
        max_ratio = float(item["max_ratio"]) if item.get("max_ratio") is not None else None
        if min_ratio is None and max_ratio is None:
            continue
        session.add(
            IngredientRatioConstraint(
                tenant_id=tenant_id,
                project_id=project_id,
                name=name,
                numerator_ingredient_id=num_ing.id,
                denominator_ingredient_id=den_ing.id,
                min_ratio=min_ratio,
                max_ratio=max_ratio,
            )
        )
        created += 1

    await session.flush()
    return created


async def _persist_staged_batches(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    staged_batches: list[_StagedBatch],
    target_specs: list[TargetSpec],
    auto_exclude_outliers: bool,
) -> int:
    """Persist staged batches, ingredients, process params, and properties under tenant RLS."""
    target_checks = [
        TargetLimitCheck(
            property_name=t.property_name,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            is_cost_target=t.is_cost_target,
        )
        for t in target_specs
    ]

    for staged in staged_batches:
        prop_val_map = {p.property_name: p.parsed.value for p in staged.properties}
        passed_spec = evaluate_passed_spec(staged.technologist_note, prop_val_map, target_checks)

        outlier_details: list[dict[str, Any]] = []
        for p in staged.properties:
            if p.outlier_suspect and p.parsed.value is not None:
                outlier_details.append(
                    {
                        "property_name": p.property_name,
                        "value": p.parsed.value,
                        "modified_z_score": p.modified_z_score or 0.0,
                        "reason": p.outlier_reason or "Statistical outlier",
                    }
                )

        batch_is_outlier = len(outlier_details) > 0
        batch_row = ExperimentBatch(
            tenant_id=tenant_id,
            project_id=project_id,
            upload_id=None,
            batch_code=staged.batch_code,
            experiment_date=staged.experiment_date,
            mass_sum_pct=staged.mass_sum_pct,
            mass_balance_error=staged.mass_balance_error,
            mass_normalized=False,
            outlier_suspect=batch_is_outlier,
            outlier_details_json={"items": outlier_details} if outlier_details else None,
            passed_spec=passed_spec,
            excluded_from_training=bool(auto_exclude_outliers and batch_is_outlier),
            cost_per_ton_rub=staged.cost_per_ton_rub,
            technologist_note=staged.technologist_note,
        )
        session.add(batch_row)
        await session.flush()

        for ing_item in staged.ingredients:
            session.add(
                BatchIngredient(
                    tenant_id=tenant_id,
                    batch_id=batch_row.id,
                    ingredient_id=ing_item.ingredient_id,
                    raw_share_pct=ing_item.raw_share_pct,
                    effective_share_pct=ing_item.effective_share_pct,
                    out_of_bounds_flag=ing_item.out_of_bounds_flag,
                    raw_column_name=ing_item.raw_column_name,
                )
            )

        for param_item in staged.process_params:
            session.add(
                BatchProcessParam(
                    tenant_id=tenant_id,
                    batch_id=batch_row.id,
                    param_def_id=param_item.param_def_id,
                    value=param_item.parsed.value,
                    raw_value=param_item.parsed.raw_value,
                    is_missing=param_item.parsed.is_missing,
                )
            )

        for prop_item in staged.properties:
            session.add(
                BatchProperty(
                    tenant_id=tenant_id,
                    batch_id=batch_row.id,
                    target_spec_id=prop_item.target_spec_id,
                    property_name=prop_item.property_name,
                    value=prop_item.parsed.value,
                    raw_value=prop_item.parsed.raw_value,
                    is_missing=prop_item.parsed.is_missing,
                    censored_flag=prop_item.parsed.censored_flag,
                    censored_limit=prop_item.parsed.censored_limit,
                    outlier_suspect=prop_item.outlier_suspect,
                    modified_z_score=prop_item.modified_z_score,
                )
            )

    await session.flush()
    return len(staged_batches)


async def _import_open_real_lab_template(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    repo_root: Path,
    template: _DemoTemplateSpec,
    ingredients_by_code: dict[str, Ingredient],
    epsilon: Decimal,
) -> tuple[int, int]:
    """Import targets.json and demo_slice.csv for an open_real_lab benchmark template."""
    if template.targets_rel is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Template '{template.template_id}' is missing targets.json configuration.",
        )

    targets_path = _resolve_local_file(repo_root, template.targets_rel)
    raw_targets = json.loads(targets_path.read_text(encoding="utf-8"))
    if not isinstance(raw_targets, list):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Malformed targets.json for template '{template.template_id}'.",
        )

    target_specs: list[TargetSpec] = []
    targets_by_norm: dict[str, TargetSpec] = {}
    for item in raw_targets:
        if not isinstance(item, dict):
            continue
        raw_dir = str(item.get("direction", "maximize"))
        direction: TargetDirection = (
            cast(TargetDirection, raw_dir) if raw_dir in _VALID_DIRECTIONS else "maximize"
        )
        prop_name = str(item["property_name"]).strip()
        raw_unit = item.get("unit")
        spec = TargetSpec(
            tenant_id=tenant_id,
            project_id=project_id,
            property_name=prop_name,
            unit=str(raw_unit).strip() if raw_unit is not None else None,
            min_limit=float(item["min_limit"]) if item.get("min_limit") is not None else None,
            max_limit=float(item["max_limit"]) if item.get("max_limit") is not None else None,
            direction=direction,
            is_cost_target=bool(item.get("is_cost_target", False)),
        )
        session.add(spec)
        target_specs.append(spec)
        targets_by_norm[normalize_synonym_text(prop_name)] = spec
    await session.flush()

    csv_path = _resolve_local_file(repo_root, template.demo_slice_rel)
    parsed = parse_csv(csv_path.read_bytes(), header_row_index=0)

    proc_defs: list[tuple[str, ProcessParamDefinition]] = []
    for proc_col in template.process_param_columns:
        if proc_col not in parsed.columns:
            continue
        pdef = ProcessParamDefinition(
            tenant_id=tenant_id,
            project_id=project_id,
            name=proc_col,
            unit=_extract_unit(proc_col),
        )
        session.add(pdef)
        proc_defs.append((proc_col, pdef))
    await session.flush()

    ingredient_cols: list[tuple[str, Ingredient]] = []
    for code in template.ingredient_codes:
        ing = ingredients_by_code.get(code)
        if ing is not None and code in parsed.columns:
            ingredient_cols.append((code, ing))

    target_cols: list[tuple[str, TargetSpec | None]] = [
        (tname, targets_by_norm.get(normalize_synonym_text(tname)))
        for tname in template.target_names
        if tname in parsed.columns
    ]

    prices_by_code = {
        code: float(ing.price_rub_per_kg) for code, ing in ingredients_by_code.items()
    }

    staged_batches: list[_StagedBatch] = []
    for row_idx, row in enumerate(parsed.rows):
        raw_code = row.get("batch_code")
        batch_code = (
            " ".join(str(raw_code).split()).strip()
            if raw_code is not None and str(raw_code).strip()
            else f"{template.template_id.upper()}-{row_idx + 1:04d}"
        )
        exp_date = parse_date_value(row.get("experiment_date"))

        staged_ings: list[_StagedIngredient] = []
        raw_shares_by_id: dict[UUID, Decimal] = {}
        shares_by_code: dict[str, float] = {}
        for col_name, ing in ingredient_cols:
            parsed_num = parse_numeric_value(row.get(col_name))
            share_dec = (
                Decimal("0.0000")
                if parsed_num.is_missing or parsed_num.value is None
                else Decimal(str(max(0.0, parsed_num.value))).quantize(
                    _FOUR_DP, rounding=ROUND_HALF_UP
                )
            )
            raw_shares_by_id[ing.id] = raw_shares_by_id.get(ing.id, Decimal("0")) + share_dec
            shares_by_code[ing.canonical_code] = shares_by_code.get(
                ing.canonical_code, 0.0
            ) + float(share_dec)
            staged_ings.append(
                _StagedIngredient(
                    ingredient_id=ing.id,
                    canonical_code=ing.canonical_code,
                    raw_column_name=col_name,
                    raw_share_pct=share_dec,
                    effective_share_pct=share_dec,
                    out_of_bounds_flag=check_ingredient_bounds(share_dec, ing.min_pct, ing.max_pct),
                )
            )

        if raw_shares_by_id:
            mass_sum_pct, mass_balance_error = check_mass_balance(raw_shares_by_id, epsilon=epsilon)
            cost_per_ton = calculate_batch_cost(shares_by_code, prices_by_code)
        else:
            mass_sum_pct = None
            mass_balance_error = False
            cost_per_ton = None

        staged_proc_params = [
            _StagedProcessParam(
                param_def_id=pdef.id,
                parsed=parse_numeric_value(row.get(col_name)),
            )
            for col_name, pdef in proc_defs
        ]

        staged_props = [
            _StagedProperty(
                property_name=col_name,
                target_spec_id=spec.id if spec is not None else None,
                parsed=parse_numeric_value(row.get(col_name)),
            )
            for col_name, spec in target_cols
        ]

        staged_batches.append(
            _StagedBatch(
                batch_code=batch_code,
                experiment_date=exp_date,
                technologist_note=None,
                mass_sum_pct=mass_sum_pct,
                mass_balance_error=mass_balance_error,
                cost_per_ton_rub=cost_per_ton,
                ingredients=staged_ings,
                process_params=staged_proc_params,
                properties=staged_props,
            )
        )

    imported_batches = await _persist_staged_batches(
        session,
        tenant_id=tenant_id,
        project_id=project_id,
        staged_batches=staged_batches,
        target_specs=target_specs,
        auto_exclude_outliers=False,
    )
    return imported_batches, len(target_specs)


async def _import_synthetic_xlsx_template(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    project_id: UUID,
    repo_root: Path,
    template: _DemoTemplateSpec,
    ingredients_by_code: dict[str, Ingredient],
    catalog_entries: list[CatalogIngredientEntry],
    epsilon: Decimal,
) -> tuple[int, int]:
    """Import dirty_compound_log.xlsx via full ETL pipeline and auto-exclude detected outliers."""
    xlsx_path = _resolve_local_file(repo_root, template.demo_slice_rel)
    parsed = parse_excel(xlsx_path.read_bytes())

    target_specs: list[TargetSpec] = []
    targets_by_norm: dict[str, TargetSpec] = {}
    for det in parsed.detected_targets:
        det_norm = normalize_synonym_text(det.property_name)
        if det_norm in targets_by_norm:
            continue
        spec = TargetSpec(
            tenant_id=tenant_id,
            project_id=project_id,
            property_name=det.property_name,
            unit=det.unit,
            min_limit=det.min_limit,
            max_limit=det.max_limit,
            direction=det.direction,
            is_cost_target=det.is_cost_target,
        )
        session.add(spec)
        target_specs.append(spec)
        targets_by_norm[det_norm] = spec
    await session.flush()

    suggested = suggest_column_mapping(
        parsed.columns,
        group_headers=parsed.group_headers,
        catalog=catalog_entries,
        detected_targets=parsed.detected_targets,
    )

    ingredients_by_id = {ing.id: ing for ing in ingredients_by_code.values()}
    prices_by_code = {
        code: float(ing.price_rub_per_kg) for code, ing in ingredients_by_code.items()
    }

    batch_code_col: str | None = None
    date_col: str | None = None
    note_col: str | None = None
    ingredient_mappings: list[tuple[str, Ingredient, str, float]] = []
    proc_defs_by_name: dict[str, ProcessParamDefinition] = {}
    process_param_mappings: list[tuple[str, ProcessParamDefinition]] = []
    property_mappings: list[tuple[str, TargetSpec | None]] = []

    for item in suggested:
        if item.role == "batch_code" and batch_code_col is None:
            batch_code_col = item.column_name
        elif item.role == "experiment_date" and date_col is None:
            date_col = item.column_name
        elif item.role == "note" and note_col is None:
            note_col = item.column_name
        elif item.role == "ingredient" and item.canonical_ingredient_id is not None:
            ing = ingredients_by_id.get(item.canonical_ingredient_id)
            if ing is None:
                continue
            method = (
                item.match_method
                if item.match_method is not None and item.match_method in _VALID_MATCH_METHODS
                else "manual"
            )
            conf = float(item.confidence) if item.confidence is not None else 1.0
            ingredient_mappings.append((item.column_name, ing, method, conf))
        elif item.role == "process_param":
            pdef = proc_defs_by_name.get(item.column_name)
            if pdef is None:
                pdef = ProcessParamDefinition(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    name=item.column_name,
                    unit=item.unit or _extract_unit(item.column_name),
                )
                session.add(pdef)
                proc_defs_by_name[item.column_name] = pdef
            process_param_mappings.append((item.column_name, pdef))
        elif item.role == "target_property":
            matched_spec = targets_by_norm.get(normalize_synonym_text(item.column_name))
            property_mappings.append((item.column_name, matched_spec))

    await session.flush()

    # Preserve SynonymAuditLog trail for the dirty log columns
    for col_name, ing, match_method, confidence in ingredient_mappings:
        session.add(
            SynonymAuditLog(
                tenant_id=tenant_id,
                project_id=project_id,
                upload_id=None,
                raw_name=col_name,
                canonical_ingredient_id=ing.id,
                match_method=match_method,
                confidence=confidence,
            )
        )

    staged_batches: list[_StagedBatch] = []
    for row_idx, row in enumerate(parsed.rows):
        raw_code = row.get(batch_code_col) if batch_code_col else None
        batch_code = (
            " ".join(str(raw_code).split()).strip()
            if raw_code is not None and str(raw_code).strip()
            else f"BATCH-{row_idx + 1:03d}"
        )
        exp_date = parse_date_value(row.get(date_col)) if date_col else None
        raw_note = row.get(note_col) if note_col else None
        note = " ".join(str(raw_note).split()).strip() if raw_note is not None else None
        if note == "":
            note = None

        staged_ings: list[_StagedIngredient] = []
        raw_shares_by_id: dict[UUID, Decimal] = {}
        shares_by_code: dict[str, float] = {}
        for col_name, ing, _, _ in ingredient_mappings:
            parsed_num = parse_numeric_value(row.get(col_name))
            share_dec = (
                Decimal("0.0000")
                if parsed_num.is_missing or parsed_num.value is None
                else Decimal(str(max(0.0, parsed_num.value))).quantize(
                    _FOUR_DP, rounding=ROUND_HALF_UP
                )
            )
            raw_shares_by_id[ing.id] = raw_shares_by_id.get(ing.id, Decimal("0")) + share_dec
            shares_by_code[ing.canonical_code] = shares_by_code.get(
                ing.canonical_code, 0.0
            ) + float(share_dec)
            staged_ings.append(
                _StagedIngredient(
                    ingredient_id=ing.id,
                    canonical_code=ing.canonical_code,
                    raw_column_name=col_name,
                    raw_share_pct=share_dec,
                    effective_share_pct=share_dec,
                    out_of_bounds_flag=check_ingredient_bounds(share_dec, ing.min_pct, ing.max_pct),
                )
            )

        if raw_shares_by_id:
            mass_sum_pct, mass_balance_error = check_mass_balance(raw_shares_by_id, epsilon=epsilon)
            cost_per_ton = calculate_batch_cost(shares_by_code, prices_by_code)
        else:
            mass_sum_pct = None
            mass_balance_error = False
            cost_per_ton = None

        staged_proc_params = [
            _StagedProcessParam(
                param_def_id=pdef.id,
                parsed=parse_numeric_value(row.get(col_name)),
            )
            for col_name, pdef in process_param_mappings
        ]

        staged_props = [
            _StagedProperty(
                property_name=col_name,
                target_spec_id=spec.id if spec is not None else None,
                parsed=parse_numeric_value(row.get(col_name)),
            )
            for col_name, spec in property_mappings
        ]

        staged_batches.append(
            _StagedBatch(
                batch_code=batch_code,
                experiment_date=exp_date,
                technologist_note=note,
                mass_sum_pct=mass_sum_pct,
                mass_balance_error=mass_balance_error,
                cost_per_ton_rub=cost_per_ton,
                ingredients=staged_ings,
                process_params=staged_proc_params,
                properties=staged_props,
            )
        )

    # Dataset-level MAD outlier detection per target property (flags PP-T-031 and PP-T-040)
    for prop_pos, (prop_col_name, _) in enumerate(property_mappings):
        indexed_vals: list[tuple[int, float | None]] = [
            (batch_idx, batch.properties[prop_pos].parsed.value)
            for batch_idx, batch in enumerate(staged_batches)
        ]
        outlier_map = detect_outliers_for_property(indexed_vals, property_name=prop_col_name)
        for batch_idx, out_res in outlier_map.items():
            prop_item = staged_batches[batch_idx].properties[prop_pos]
            prop_item.outlier_suspect = out_res.is_outlier
            prop_item.modified_z_score = out_res.modified_z_score
            prop_item.outlier_reason = out_res.reason

    imported_batches = await _persist_staged_batches(
        session,
        tenant_id=tenant_id,
        project_id=project_id,
        staged_batches=staged_batches,
        target_specs=target_specs,
        auto_exclude_outliers=True,
    )
    return imported_batches, len(target_specs)


@router.get("/demo-templates", response_model=list[DemoTemplateOut])
async def list_demo_templates(
    _current_user: CurrentUserDep,
    vertical: Annotated[str | None, Query()] = None,
    provenance: Annotated[DataProvenance | None, Query()] = None,
) -> list[DemoTemplateOut]:
    """Return the local catalog of air-gapped open_real_lab and synthetic_demo templates."""
    _, templates = _load_demo_manifest()
    filtered = [
        tpl
        for tpl in templates
        if (vertical is None or tpl.vertical == vertical)
        and (provenance is None or tpl.data_provenance == provenance)
    ]
    return [tpl.to_out() for tpl in filtered]


@router.post(
    "/projects/from-demo/{template_id}",
    response_model=CreateDemoProjectResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_project_from_demo(
    template_id: str,
    current_user: WriteUserDep,
    session: TenantSessionDep,
    payload: CreateDemoProjectRequest | None = None,
) -> CreateDemoProjectResponse:
    """Create a tenant-scoped project from a local benchmark template and optionally launch ML."""
    req = payload or CreateDemoProjectRequest()
    repo_root, templates = _load_demo_manifest()
    template = next((tpl for tpl in templates if tpl.template_id == template_id), None)
    if template is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Demo template '{template_id}' not found.",
        )

    resolved_name = (req.project_name or "").strip() or template.title
    epsilon = DEFAULT_MASS_BALANCE_EPSILON

    # 1. Create Project inside the authenticated tenant's RLS session
    project = Project(
        tenant_id=current_user.tenant_id,
        name=resolved_name,
        vertical=template.vertical,
        description=template.description,
        mass_balance_epsilon=epsilon,
        created_by=current_user.id,
    )
    session.add(project)
    await session.flush()
    project_id = project.id
    project_out = _to_project_out(project)

    # 2. Import raw-material catalog CSV (ingredients, synonyms, forbidden pairs)
    prices_path = _resolve_local_file(repo_root, template.prices_limits_rel)
    ingredients_by_code, catalog_entries = await _import_catalog_from_csv(
        session,
        tenant_id=current_user.tenant_id,
        project_id=project_id,
        csv_bytes=prices_path.read_bytes(),
    )

    # 2b. Import optional ingredient ratio constraints (e.g. Na2SiO3/NaOH in geopolymer concrete)
    if template.ratio_constraints_rel is not None:
        await _import_ratio_constraints_from_json(
            session,
            tenant_id=current_user.tenant_id,
            project_id=project_id,
            repo_root=repo_root,
            ratio_constraints_rel=template.ratio_constraints_rel,
            ingredients_by_code=ingredients_by_code,
        )

    # 3. Import target specs, process param defs, and experiment batches locally from disk
    if template.data_provenance == "open_real_lab":
        imported_batches, imported_targets = await _import_open_real_lab_template(
            session,
            tenant_id=current_user.tenant_id,
            project_id=project_id,
            repo_root=repo_root,
            template=template,
            ingredients_by_code=ingredients_by_code,
            epsilon=epsilon,
        )
    else:
        imported_batches, imported_targets = await _import_synthetic_xlsx_template(
            session,
            tenant_id=current_user.tenant_id,
            project_id=project_id,
            repo_root=repo_root,
            template=template,
            ingredients_by_code=ingredients_by_code,
            catalog_entries=catalog_entries,
            epsilon=epsilon,
        )

    # 4. Commit project & batches so Celery worker / eager mode sees them in a fresh session
    await session.commit()
    await set_tenant_context(session, current_user.tenant_id)

    # 5. Optionally launch blind retrotest (gpu_compute queue)
    retrotest_run: RetrotestRunAcceptedOut | None = None
    if req.run_retrotest:
        retrotest_run = await create_retrotest_run(
            project_id=project_id,
            payload=RetrotestRunCreate(
                mode=req.retrotest_mode,
                alpha=0.10,
                n_splits=5,
            ),
            current_user=current_user,
            session=session,
        )

    # 6. Optionally launch Pareto optimization (gpu_compute queue)
    optimization_run: OptimizationRunAcceptedOut | None = None
    if req.run_optimization:
        optimization_run = await create_optimization_run(
            project_id=project_id,
            payload=OptimizationRunCreate(
                n_candidates=req.n_candidates,
                alpha=0.10,
                retrotest_run_id=retrotest_run.run_id if retrotest_run is not None else None,
            ),
            current_user=current_user,
            session=session,
        )

    return CreateDemoProjectResponse(
        project=project_out,
        template_id=template.template_id,
        data_provenance=template.data_provenance,
        imported_ingredients=len(ingredients_by_code),
        imported_batches=imported_batches,
        imported_targets=imported_targets,
        retrotest_run=retrotest_run,
        optimization_run=optimization_run,
    )
