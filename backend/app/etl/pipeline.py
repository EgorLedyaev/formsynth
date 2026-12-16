"""Full async ETL persistence pipeline executing inside a tenant-scoped RLS session."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, cast
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.storage import StorageBackend
from app.db.models import (
    BackgroundJob,
    BatchIngredient,
    BatchProcessParam,
    BatchProperty,
    EtlUpload,
    ExperimentBatch,
    Ingredient,
    IngredientSynonym,
    ProcessParamDefinition,
    Project,
    SynonymAuditLog,
    TargetSpec,
)
from app.etl.cleaner import ParsedNumber, parse_date_value, parse_numeric_value
from app.etl.parsers import FileFormat, parse_file
from app.etl.synonyms import normalize_synonym_text
from app.etl.validators import (
    DEFAULT_MASS_BALANCE_EPSILON,
    TargetLimitCheck,
    calculate_batch_cost,
    check_ingredient_bounds,
    check_mass_balance,
    detect_outliers_for_property,
    evaluate_passed_spec,
    normalize_shares_to_100,
)

_FOUR_DP = Decimal("0.0001")
_MAX_RAW_SHARE_DECIMAL = Decimal("9999.9999")
_DEFAULT_AUTO_INGREDIENT_PRICE = Decimal("100.00")
_MINIMIZE_TARGET_KEYWORDS: tuple[str, ...] = (
    "fl_api",
    "filtration",
    "фильтрац",
    "loss",
    "потер",
    "shrink",
    "усадк",
    "defect",
    "дефект",
    "disintegr",
    "распадаем",
    "cost",
    "себестоим",
    "gwp",
    "co2",
    "углерод",
    "выброс",
    "wear",
    "износ",
)
_VALID_MATCH_METHODS: frozenset[str] = frozenset({"exact", "normalized", "token_fuzzy", "manual"})
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")
_CYRILLIC_SLUG_MAP: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
}


def _slugify_canonical_code(raw_name: str, existing_codes: set[str], max_len: int = 64) -> str:
    """Create a deterministic unique uppercase ASCII canonical_code up to max_len characters."""
    translit = "".join(_CYRILLIC_SLUG_MAP.get(ch, ch) for ch in raw_name.strip().lower())
    base = _NON_ALNUM_RE.sub("_", translit).strip("_").upper()
    if not base:
        base = "ING"
    base = base[:max_len]
    if base not in existing_codes:
        return base
    suffix_num = 2
    while True:
        suffix = f"_{suffix_num}"
        candidate = f"{base[: max_len - len(suffix)]}{suffix}"
        if candidate not in existing_codes:
            return candidate
        suffix_num += 1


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
    name: str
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
    mass_normalized: bool
    cost_per_ton_rub: Decimal | None
    ingredients: list[_StagedIngredient] = field(default_factory=list)
    process_params: list[_StagedProcessParam] = field(default_factory=list)
    properties: list[_StagedProperty] = field(default_factory=list)


def _infer_auto_target_direction(property_name: str) -> str:
    lowered = property_name.strip().lower()
    if any(kw in lowered for kw in _MINIMIZE_TARGET_KEYWORDS):
        return "minimize"
    return "maximize"


def _infer_unit_from_col(column_name: str, explicit_unit: Any) -> str | None:
    if explicit_unit is not None and str(explicit_unit).strip():
        return str(explicit_unit).strip()[:64]
    if "," in column_name:
        tail = column_name.rsplit(",", maxsplit=1)[1].strip()
        if 0 < len(tail) <= 24:
            return tail[:64]
    return None


async def run_etl_commit_pipeline(
    *,
    session: AsyncSession,
    tenant_id: UUID,
    project_id: UUID,
    upload_id: UUID,
    job_id: UUID,
    commit_payload: dict[str, Any],
    storage: StorageBackend,
) -> dict[str, Any]:
    """Parse, clean, validate, and persist an uploaded formulation log under tenant RLS."""
    project = (
        await session.execute(
            select(Project).where(Project.id == project_id, Project.tenant_id == tenant_id)
        )
    ).scalar_one_or_none()
    if project is None:
        raise ValueError(f"Project {project_id} not found for tenant {tenant_id}.")

    upload = (
        await session.execute(
            select(EtlUpload).where(
                EtlUpload.id == upload_id,
                EtlUpload.project_id == project_id,
                EtlUpload.tenant_id == tenant_id,
            )
        )
    ).scalar_one_or_none()
    if upload is None:
        raise ValueError(f"ETL upload {upload_id} not found.")

    job = (
        await session.execute(
            select(BackgroundJob).where(
                BackgroundJob.id == job_id,
                BackgroundJob.tenant_id == tenant_id,
            )
        )
    ).scalar_one_or_none()
    if job is None:
        raise ValueError(f"BackgroundJob {job_id} not found.")

    job.status = "RUNNING"
    job.progress_pct = 10
    upload.status = "PROCESSING"
    await session.flush()

    raw_bytes = storage.read_bytes(upload.storage_path)
    sheet_name_raw = commit_payload.get("sheet_name")
    sheet_name = str(sheet_name_raw) if sheet_name_raw else None
    header_row_index = int(commit_payload.get("header_row_index", 0))
    import_detected_targets = bool(commit_payload.get("import_detected_targets", True))
    gt_multiplier = float(commit_payload.get("gt_multiplier", 1.0))
    auto_create_missing_entities = bool(commit_payload.get("auto_create_missing_entities", True))
    raw_auto_normalize = commit_payload.get("auto_normalize_shares_to_100")

    raw_epsilon = commit_payload.get("mass_balance_epsilon")
    epsilon = (
        Decimal(str(raw_epsilon))
        if raw_epsilon is not None
        else (project.mass_balance_epsilon or DEFAULT_MASS_BALANCE_EPSILON)
    )

    file_format = cast(FileFormat, upload.file_format)
    parsed_table = parse_file(
        raw_bytes,
        file_format,
        sheet_name=sheet_name,
        header_row_index=header_row_index,
    )

    job.progress_pct = 25
    await session.flush()

    # 1. Optionally import detected ГОСТ/ТУ targets from secondary workbook sheet
    existing_targets = list(
        (
            await session.execute(
                select(TargetSpec).where(
                    TargetSpec.project_id == project_id,
                    TargetSpec.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    targets_by_norm: dict[str, TargetSpec] = {
        normalize_synonym_text(t.property_name): t for t in existing_targets
    }

    if import_detected_targets and parsed_table.detected_targets:
        for det in parsed_table.detected_targets:
            det_norm = normalize_synonym_text(det.property_name)
            existing = targets_by_norm.get(det_norm)
            if existing is None:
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
                existing_targets.append(spec)
                targets_by_norm[det_norm] = spec
            else:
                if existing.unit is None and det.unit is not None:
                    existing.unit = det.unit
                if existing.min_limit is None and det.min_limit is not None:
                    existing.min_limit = det.min_limit
                if existing.max_limit is None and det.max_limit is not None:
                    existing.max_limit = det.max_limit
        await session.flush()

    # 2. Load ingredient catalog (with synonyms) and existing process param definitions
    ingredients_list = list(
        (
            await session.execute(
                select(Ingredient)
                .options(selectinload(Ingredient.synonyms))
                .where(
                    Ingredient.project_id == project_id,
                    Ingredient.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    ingredients_by_id: dict[UUID, Ingredient] = {ing.id: ing for ing in ingredients_list}
    existing_codes: set[str] = {ing.canonical_code for ing in ingredients_list}
    ingredients_by_norm: dict[str, Ingredient] = {}
    existing_syn_norms: set[str] = set()
    for ing in ingredients_list:
        for key_text in (ing.canonical_code, ing.canonical_name):
            norm_key = normalize_synonym_text(key_text)
            if norm_key and norm_key not in ingredients_by_norm:
                ingredients_by_norm[norm_key] = ing
        for syn in ing.synonyms:
            if syn.normalized_text:
                existing_syn_norms.add(syn.normalized_text)
                if syn.normalized_text not in ingredients_by_norm:
                    ingredients_by_norm[syn.normalized_text] = ing

    prices_by_code: dict[str, float] = {
        ing.canonical_code: float(ing.price_rub_per_kg) for ing in ingredients_list
    }

    existing_proc_defs = list(
        (
            await session.execute(
                select(ProcessParamDefinition).where(
                    ProcessParamDefinition.project_id == project_id,
                    ProcessParamDefinition.tenant_id == tenant_id,
                )
            )
        ).scalars()
    )
    proc_defs_by_name: dict[str, ProcessParamDefinition] = {
        p.name: p for p in existing_proc_defs
    }

    # 3. Parse user-confirmed column mapping
    auto_normalize_shares_to_100 = (
        len(ingredients_list) == 0 if raw_auto_normalize is None else bool(raw_auto_normalize)
    )
    auto_created_ingredients: list[str] = []
    auto_created_targets: list[str] = []

    column_mapping: list[dict[str, Any]] = [
        dict(entry) for entry in commit_payload.get("column_mapping", [])
    ]
    batch_code_col: str | None = None
    date_col: str | None = None
    note_col: str | None = None
    ingredient_mappings: list[tuple[str, Ingredient, str, float]] = []
    process_param_mappings: list[tuple[str, ProcessParamDefinition]] = []
    property_mappings: list[tuple[str, TargetSpec | None]] = []

    for item in column_mapping:
        col_name = str(item.get("column_name", "")).strip()
        role = str(item.get("role", "ignore")).strip()
        if not col_name or role == "ignore":
            continue

        if role == "batch_code" and batch_code_col is None:
            batch_code_col = col_name
        elif role == "experiment_date" and date_col is None:
            date_col = col_name
        elif role == "note" and note_col is None:
            note_col = col_name
        elif role == "ingredient":
            raw_ing_id = item.get("canonical_ingredient_id")
            if raw_ing_id:
                ing_uuid = UUID(str(raw_ing_id))
                found_ing = ingredients_by_id.get(ing_uuid)
                if found_ing is None:
                    raise ValueError(
                        f"Mapped ingredient_id '{ing_uuid}' for column '{col_name}' "
                        "does not belong to this project."
                    )
                method_raw = str(item.get("match_method") or "manual").strip()
                match_method = method_raw if method_raw in _VALID_MATCH_METHODS else "manual"
                raw_conf = item.get("confidence")
                confidence = float(raw_conf) if raw_conf is not None else 1.0
                ingredient_mappings.append((col_name, found_ing, match_method, confidence))
            else:
                col_norm = normalize_synonym_text(col_name)
                matched_ing = ingredients_by_norm.get(col_norm) if col_norm else None
                if matched_ing is not None:
                    ing = matched_ing
                    match_method = "normalized"
                    confidence = 0.95
                else:
                    if not auto_create_missing_entities:
                        raise ValueError(
                            f"Ingredient column '{col_name}' has no matching catalog ingredient "
                            "and auto_create_missing_entities is disabled."
                        )
                    slug_code = _slugify_canonical_code(col_name, existing_codes, max_len=64)
                    ing = Ingredient(
                        tenant_id=tenant_id,
                        project_id=project_id,
                        canonical_code=slug_code,
                        canonical_name=col_name[:255],
                        category="Автосоздано (уточнить цену)",
                        price_rub_per_kg=_DEFAULT_AUTO_INGREDIENT_PRICE,
                        min_pct=Decimal("0.000"),
                        max_pct=Decimal("100.000"),
                        is_import_replaced=False,
                    )
                    session.add(ing)
                    await session.flush()

                    existing_codes.add(slug_code)
                    ingredients_by_id[ing.id] = ing
                    prices_by_code[ing.canonical_code] = float(_DEFAULT_AUTO_INGREDIENT_PRICE)
                    auto_created_ingredients.append(slug_code)
                    if col_norm:
                        ingredients_by_norm[col_norm] = ing
                    code_norm = normalize_synonym_text(slug_code)
                    if code_norm and code_norm not in ingredients_by_norm:
                        ingredients_by_norm[code_norm] = ing

                    if col_norm and col_norm not in existing_syn_norms:
                        session.add(
                            IngredientSynonym(
                                tenant_id=tenant_id,
                                project_id=project_id,
                                ingredient_id=ing.id,
                                synonym_text=col_name[:255],
                                normalized_text=col_norm[:255],
                            )
                        )
                        existing_syn_norms.add(col_norm)
                    match_method = "manual"
                    confidence = 1.0

                item["canonical_ingredient_id"] = str(ing.id)
                item["canonical_code"] = ing.canonical_code
                item["match_method"] = match_method
                item["confidence"] = confidence
                ingredient_mappings.append((col_name, ing, match_method, confidence))
        elif role == "process_param":
            unit_raw = item.get("unit")
            unit = str(unit_raw).strip() if unit_raw else None
            proc_def = proc_defs_by_name.get(col_name)
            if proc_def is None:
                proc_def = ProcessParamDefinition(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    name=col_name,
                    unit=unit,
                )
                session.add(proc_def)
                proc_defs_by_name[col_name] = proc_def
            process_param_mappings.append((col_name, proc_def))
        elif role == "target_property":
            col_norm = normalize_synonym_text(col_name)
            matched_spec = targets_by_norm.get(col_norm)
            if matched_spec is None and auto_create_missing_entities:
                inferred_dir = _infer_auto_target_direction(col_name)
                inferred_unit = _infer_unit_from_col(col_name, item.get("unit"))
                matched_spec = TargetSpec(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    property_name=col_name[:255],
                    unit=inferred_unit,
                    min_limit=None,
                    max_limit=None,
                    direction=inferred_dir,
                    is_cost_target=False,
                )
                session.add(matched_spec)
                await session.flush()
                existing_targets.append(matched_spec)
                targets_by_norm[col_norm] = matched_spec
                auto_created_targets.append(matched_spec.property_name)
            property_mappings.append((col_name, matched_spec))

    await session.flush()

    # 4. Make re-commits of the same upload idempotent
    await session.execute(
        delete(ExperimentBatch).where(
            ExperimentBatch.upload_id == upload_id,
            ExperimentBatch.tenant_id == tenant_id,
        )
    )
    await session.execute(
        delete(SynonymAuditLog).where(
            SynonymAuditLog.upload_id == upload_id,
            SynonymAuditLog.tenant_id == tenant_id,
        )
    )
    await session.flush()

    # 5. Record SynonymAuditLog for every mapped ingredient column (preserving raw column name!)
    for col_name, ing, match_method, confidence in ingredient_mappings:
        session.add(
            SynonymAuditLog(
                tenant_id=tenant_id,
                project_id=project_id,
                upload_id=upload_id,
                raw_name=col_name,
                canonical_ingredient_id=ing.id,
                match_method=match_method,
                confidence=confidence,
            )
        )

    # 6. First pass: parse rows, compute mass balance, optional 100% normalization, bounds, cost
    staged_batches: list[_StagedBatch] = []
    missing_counts: dict[str, int] = {}
    normalization_scale_factors: list[float] = []
    tracked_columns = (
        [col for col, _, _, _ in ingredient_mappings]
        + [col for col, _ in process_param_mappings]
        + [col for col, _ in property_mappings]
    )
    for col in tracked_columns:
        missing_counts[col] = 0

    for row_idx, row in enumerate(parsed_table.rows):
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
        raw_unclipped_by_pos: dict[int, Decimal] = {}
        raw_shares_by_id: dict[UUID, Decimal] = {}
        shares_by_code: dict[str, float] = {}

        for ing_pos, (col_name, ing, _, _) in enumerate(ingredient_mappings):
            parsed_num = parse_numeric_value(row.get(col_name), gt_multiplier=gt_multiplier)
            if parsed_num.is_missing or parsed_num.value is None:
                missing_counts[col_name] += 1
                unclipped_dec = Decimal("0.0000")
            else:
                unclipped_dec = Decimal(str(max(0.0, parsed_num.value))).quantize(
                    _FOUR_DP, rounding=ROUND_HALF_UP
                )

            raw_unclipped_by_pos[ing_pos] = unclipped_dec
            stored_raw_dec = min(unclipped_dec, _MAX_RAW_SHARE_DECIMAL)
            raw_shares_by_id[ing.id] = raw_shares_by_id.get(ing.id, Decimal("0")) + unclipped_dec
            shares_by_code[ing.canonical_code] = (
                shares_by_code.get(ing.canonical_code, 0.0) + float(unclipped_dec)
            )
            oob = check_ingredient_bounds(stored_raw_dec, ing.min_pct, ing.max_pct)
            staged_ings.append(
                _StagedIngredient(
                    ingredient_id=ing.id,
                    canonical_code=ing.canonical_code,
                    raw_column_name=col_name,
                    raw_share_pct=stored_raw_dec,
                    effective_share_pct=stored_raw_dec,
                    out_of_bounds_flag=oob,
                )
            )

        mass_normalized = False
        if raw_shares_by_id:
            raw_total = sum(raw_unclipped_by_pos.values(), Decimal("0"))
            if (
                auto_normalize_shares_to_100
                and raw_total > Decimal("0")
                and abs(raw_total - Decimal("100")) > _FOUR_DP
            ):
                norm_by_pos = normalize_shares_to_100(raw_unclipped_by_pos)
                normalization_scale_factors.append(float(Decimal("100") / raw_total))
                shares_by_code = {}
                eff_by_id: dict[UUID, Decimal] = {}
                for ing_pos, staged_ing in enumerate(staged_ings):
                    eff_val = norm_by_pos[ing_pos]
                    staged_ing.effective_share_pct = eff_val
                    cat_ing = ingredients_by_id[staged_ing.ingredient_id]
                    staged_ing.out_of_bounds_flag = check_ingredient_bounds(
                        eff_val, cat_ing.min_pct, cat_ing.max_pct
                    )
                    eff_by_id[staged_ing.ingredient_id] = (
                        eff_by_id.get(staged_ing.ingredient_id, Decimal("0")) + eff_val
                    )
                    shares_by_code[staged_ing.canonical_code] = (
                        shares_by_code.get(staged_ing.canonical_code, 0.0) + float(eff_val)
                    )
                mass_sum_pct, mass_balance_error = check_mass_balance(
                    eff_by_id, epsilon=epsilon
                )
                mass_normalized = True
                cost_per_ton = calculate_batch_cost(shares_by_code, prices_by_code)
            else:
                mass_sum_pct, mass_balance_error = check_mass_balance(
                    raw_shares_by_id, epsilon=epsilon
                )
                if mass_sum_pct > _MAX_RAW_SHARE_DECIMAL:
                    mass_sum_pct = _MAX_RAW_SHARE_DECIMAL
                cost_per_ton = calculate_batch_cost(shares_by_code, prices_by_code)
        else:
            mass_sum_pct = None
            mass_balance_error = False
            cost_per_ton = None

        staged_proc_params: list[_StagedProcessParam] = []
        for col_name, proc_def in process_param_mappings:
            parsed_p = parse_numeric_value(row.get(col_name), gt_multiplier=gt_multiplier)
            if parsed_p.is_missing:
                missing_counts[col_name] += 1
            staged_proc_params.append(
                _StagedProcessParam(
                    param_def_id=proc_def.id,
                    name=col_name,
                    parsed=parsed_p,
                )
            )

        staged_props: list[_StagedProperty] = []
        for col_name, target_spec in property_mappings:
            parsed_prop = parse_numeric_value(row.get(col_name), gt_multiplier=gt_multiplier)
            if parsed_prop.is_missing:
                missing_counts[col_name] += 1
            staged_props.append(
                _StagedProperty(
                    property_name=col_name,
                    target_spec_id=target_spec.id if target_spec is not None else None,
                    parsed=parsed_prop,
                )
            )

        staged_batches.append(
            _StagedBatch(
                batch_code=batch_code,
                experiment_date=exp_date,
                technologist_note=note,
                mass_sum_pct=mass_sum_pct,
                mass_balance_error=mass_balance_error,
                mass_normalized=mass_normalized,
                cost_per_ton_rub=cost_per_ton,
                ingredients=staged_ings,
                process_params=staged_proc_params,
                properties=staged_props,
            )
        )

    job.progress_pct = 55
    await session.flush()

    # 7. Second pass: dataset-level MAD outlier detection per target property
    for prop_pos, (prop_col_name, _) in enumerate(property_mappings):
        indexed_vals: list[tuple[int, float | None]] = [
            (batch_idx, batch.properties[prop_pos].parsed.value)
            for batch_idx, batch in enumerate(staged_batches)
        ]
        outlier_map = detect_outliers_for_property(
            indexed_vals,
            property_name=prop_col_name,
        )
        for batch_idx, out_res in outlier_map.items():
            prop_item = staged_batches[batch_idx].properties[prop_pos]
            prop_item.outlier_suspect = out_res.is_outlier
            prop_item.modified_z_score = out_res.modified_z_score
            prop_item.outlier_reason = out_res.reason

    # 8. Third pass: persist batches, ingredients, process params, properties
    target_checks = [
        TargetLimitCheck(
            property_name=t.property_name,
            min_limit=t.min_limit,
            max_limit=t.max_limit,
            is_cost_target=t.is_cost_target,
        )
        for t in existing_targets
    ]

    failed_spec_count = 0
    mass_balance_error_count = 0
    outlier_batch_count = 0
    censored_value_count = 0

    for staged in staged_batches:
        prop_val_map = {p.property_name: p.parsed.value for p in staged.properties}
        passed_spec = evaluate_passed_spec(staged.technologist_note, prop_val_map, target_checks)
        if passed_spec is False:
            failed_spec_count += 1
        if staged.mass_balance_error:
            mass_balance_error_count += 1

        outlier_details: list[dict[str, Any]] = []
        for p in staged.properties:
            if p.parsed.censored_flag is not None:
                censored_value_count += 1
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
        if batch_is_outlier:
            outlier_batch_count += 1

        batch_row = ExperimentBatch(
            tenant_id=tenant_id,
            project_id=project_id,
            upload_id=upload_id,
            batch_code=staged.batch_code,
            experiment_date=staged.experiment_date,
            mass_sum_pct=staged.mass_sum_pct,
            mass_balance_error=staged.mass_balance_error,
            mass_normalized=staged.mass_normalized,
            outlier_suspect=batch_is_outlier,
            outlier_details_json={"items": outlier_details} if outlier_details else None,
            passed_spec=passed_spec,
            excluded_from_training=False,  # Invariant #6: never auto-exclude failed/outlier rows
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

    total_batches = len(staged_batches)
    missing_ratio_by_column: dict[str, float] = {
        col: round(cnt / total_batches, 4) if total_batches > 0 else 0.0
        for col, cnt in missing_counts.items()
    }

    summary: dict[str, Any] = {
        "total_batches": total_batches,
        "failed_spec_batches": failed_spec_count,
        "mass_balance_error_count": mass_balance_error_count,
        "outlier_suspect_count": outlier_batch_count,
        "censored_value_count": censored_value_count,
        "excluded_from_training_count": 0,
        "missing_ratio_by_column": missing_ratio_by_column,
        "auto_created_ingredients": auto_created_ingredients,
        "auto_created_targets": auto_created_targets,
        "normalized_batch_count": len(normalization_scale_factors),
        "normalization_scale_factor_median": (
            round(float(statistics.median(normalization_scale_factors)), 6)
            if normalization_scale_factors
            else None
        ),
        "normalization_scale_factor_min": (
            round(float(min(normalization_scale_factors)), 6)
            if normalization_scale_factors
            else None
        ),
        "normalization_scale_factor_max": (
            round(float(max(normalization_scale_factors)), 6)
            if normalization_scale_factors
            else None
        ),
    }

    upload.selected_sheet = parsed_table.selected_sheet
    upload.header_row_index = parsed_table.header_row_index
    upload.column_mapping_json = {"items": column_mapping}
    upload.summary_json = summary
    upload.status = "COMPLETED"

    job.status = "SUCCEEDED"
    job.progress_pct = 100
    job.result_json = summary
    job.error_message = None

    await session.flush()
    return summary
