"""Three-tier ingredient synonym normalization and automatic column-role suggestion."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal
from uuid import UUID

from app.etl.cleaner import parse_numeric_value
from app.etl.parsers import DetectedTarget

ColumnRole = Literal[
    "batch_code",
    "experiment_date",
    "ingredient",
    "process_param",
    "target_property",
    "note",
    "ignore",
]
MatchMethod = Literal["exact", "normalized", "token_fuzzy", "manual"]

_FOLD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_UNDERSCORE_RE = re.compile(r"_+")
_SPACE_RE = re.compile(r"\s+")

_BATCH_CODE_KEYWORDS: tuple[str, ...] = (
    "код замес",
    "код парти",
    "номер замес",
    "batch",
    "замес",
    "партия",
    "образец",
    "sample_id",
    "sample id",
    "test_id",
    "run_id",
    "mix_id",
    "formulation_id",
    "recipe_id",
    "код",
)
_DATE_KEYWORDS: tuple[str, ...] = (
    "дата",
    "date",
    "test_date",
    "exp_date",
    "timestamp",
    "время испыт",
)
_NOTE_KEYWORDS: tuple[str, ...] = (
    "примечан",
    "комментар",
    "статус",
    "note",
    "comment",
    "status",
    "итог",
    "заключен",
)
_IGNORE_TEXT_KEYWORDS: tuple[str, ...] = (
    "operator",
    "shift",
    "formulation_family",
    "family",
    "viscometer",
    "equipment",
    "instrument",
    "machine",
    "laboratory",
    "analyst",
    "author",
    "source",
    "reference",
    "doi",
    "supplier",
    "manufacturer",
    "location",
    "country",
    "region",
    "оператор",
    "смена",
    "лаборатор",
    "оборудован",
    "прибор",
    "источник",
    "поставщик",
    "семейств",
)
_PROCESS_KEYWORDS: tuple[str, ...] = (
    "температур",
    "т экструз",
    "шнек",
    "об/мин",
    "rpm",
    "давлен",
    "скорост",
    "экструз",
    "время смеш",
    "aging_hours",
    "aging_temp",
    "test_temp",
    "curing_temp",
    "curing_time",
    "temperature",
    "pressure",
    "shear_rate",
    "выдержк",
    "старен",
    "возраст",
    "°c",
    "°с",
)
_PROPERTY_KEYWORDS: tuple[str, ...] = (
    "удар",
    "шарпи",
    "птр",
    "mfi",
    "модуль",
    "изгиб",
    "прочност",
    "разрыв",
    "удлинен",
    "вязкост",
    "плотност",
    "твердост",
    "кдж",
    "мпа",
    "г/10мин",
    "распадаем",
    "фильтрац",
    "pv_cp",
    "yp_",
    "av_cp",
    "gs_10",
    "fl_api",
    "filtration",
    "flowindex",
    "consistencyindex",
    "viscosity",
    "mw_ppg",
    "mbt_",
    "strength",
    "hardness",
    "elongation",
    "conductivity",
    "slump",
    "disintegr",
)
_PROPERTY_EXACT_TOKENS: frozenset[str] = frozenset(
    {"ph", "uts", "ys", "pv", "yp", "av", "ri", "cmc"}
)
_INGREDIENT_UNIT_MARKERS: tuple[str, ...] = (
    "_ppb",
    "_pct",
    "_wt",
    "wt%",
    "mol%",
    "vol%",
    "_phr",
    "water_volume",
)
_INGREDIENT_FALLBACK_KEYWORDS: tuple[str, ...] = (
    *_INGREDIENT_UNIT_MARKERS,
    "bentonite",
    "barite",
    "cmc_",
    "pac_",
    "xcd_",
    "kcl_",
    "nacl_",
    "koh_",
    "lubricant",
    "cement",
    "slag",
    "fly_ash",
    "silica",
    "sand",
    "aggregate",
    "polymer",
    "talc",
    "resin",
    "filler",
    "solvent",
    "surfactant",
    "binder",
    "additive",
    "вода",
    "цемент",
    "шлак",
    "зола",
    "смола",
    "тальк",
    "полимер",
    "эластомер",
)

_GROUP_INGREDIENT_KEYWORDS: tuple[str, ...] = (
    "рецептур",
    "состав",
    "сырь",
    "компонент",
    "% масс",
    "ингредиент",
)
_GROUP_PROCESS_KEYWORDS: tuple[str, ...] = ("режим", "экструз", "процесс", "параметр")
_GROUP_PROPERTY_KEYWORDS: tuple[str, ...] = (
    "свойств",
    "гост",
    "испытан",
    "показател",
    "цел",
)
_GROUP_NOTE_KEYWORDS: tuple[str, ...] = ("статус", "примечан", "комментар")


@dataclass(frozen=True, slots=True)
class CatalogIngredientEntry:
    """Lightweight in-memory view of a canonical ingredient and all known synonyms."""

    ingredient_id: UUID
    canonical_code: str
    canonical_name: str
    synonyms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SynonymMatch:
    """Result of matching a raw ingredient column/label against the project catalog."""

    ingredient_id: UUID
    canonical_code: str
    canonical_name: str
    match_method: MatchMethod
    confidence: float


@dataclass(frozen=True, slots=True)
class SuggestedColumnMapping:
    """Auto-suggested column mapping entry for interactive preview confirmation."""

    column_name: str
    role: ColumnRole
    canonical_ingredient_id: UUID | None
    canonical_code: str | None
    match_method: MatchMethod | None
    confidence: float | None
    unit: str | None


def normalize_synonym_text(text: str) -> str:
    """Fold case, ё->е, punctuation, hyphens, underscores, and parentheses to spaces."""
    folded = text.strip().lower().replace("ё", "е")
    folded = _FOLD_RE.sub(" ", folded)
    folded = _UNDERSCORE_RE.sub(" ", folded)
    return _SPACE_RE.sub(" ", folded).strip()


def _compact_alnum(text: str) -> str:
    return normalize_synonym_text(text).replace(" ", "")


def _tokenize(text: str) -> set[str]:
    norm = normalize_synonym_text(text)
    if not norm:
        return set()
    return {tok for tok in norm.split(" ") if tok}


def _extract_unit_from_header(column_name: str) -> str | None:
    """Extract measurement unit after the last comma (e.g. 'Удар Шарпи, кДж/м2' -> 'кДж/м2')."""
    if "," in column_name:
        tail = column_name.rsplit(",", maxsplit=1)[1].strip()
        if 0 < len(tail) <= 24:
            return tail
    return None


def match_ingredient_name(
    raw_name: str,
    catalog: Sequence[CatalogIngredientEntry],
    *,
    fuzzy_threshold: float = 0.55,
) -> SynonymMatch | None:
    """Resolve a raw ingredient name to a canonical ingredient via 3-tier matching.

    Tier 1 (``exact``, 1.0): case-insensitive stripped match on code, name, or synonym.
    Tier 2 (``normalized``, 0.95): punctuation/whitespace/hyphen/parentheses folded match.
    Tier 3 (``token_fuzzy``, 0.60..0.94): token overlap + substring containment + SequenceMatcher.
    """
    raw_stripped = raw_name.strip().lower()
    if not raw_stripped or not catalog:
        return None

    raw_norm = normalize_synonym_text(raw_name)
    raw_compact = _compact_alnum(raw_name)
    raw_tokens = _tokenize(raw_name)

    # Tier 1: exact (case-insensitive stripped)
    for entry in catalog:
        candidates = (entry.canonical_code, entry.canonical_name, *entry.synonyms)
        for cand in candidates:
            if cand.strip().lower() == raw_stripped:
                return SynonymMatch(
                    ingredient_id=entry.ingredient_id,
                    canonical_code=entry.canonical_code,
                    canonical_name=entry.canonical_name,
                    match_method="exact",
                    confidence=1.0,
                )

    # Tier 2: normalized (punctuation / hyphens / parentheses / spaces folded)
    for entry in catalog:
        candidates = (entry.canonical_code, entry.canonical_name, *entry.synonyms)
        for cand in candidates:
            if normalize_synonym_text(cand) == raw_norm or (
                raw_compact and _compact_alnum(cand) == raw_compact
            ):
                return SynonymMatch(
                    ingredient_id=entry.ingredient_id,
                    canonical_code=entry.canonical_code,
                    canonical_name=entry.canonical_name,
                    match_method="normalized",
                    confidence=0.95,
                )

    # Tier 3: token_fuzzy (token overlap + substring + SequenceMatcher)
    best_entry: CatalogIngredientEntry | None = None
    best_score = 0.0

    for entry in catalog:
        candidates = (entry.canonical_code, entry.canonical_name, *entry.synonyms)
        entry_best = 0.0
        for cand in candidates:
            cand_norm = normalize_synonym_text(cand)
            cand_tokens = _tokenize(cand)
            if not cand_norm or not cand_tokens or not raw_tokens:
                continue

            intersection = raw_tokens & cand_tokens
            union = raw_tokens | cand_tokens
            jaccard = len(intersection) / len(union) if union else 0.0

            # High precision bonus when all tokens of either string appear inside the other
            # (e.g. "Аналог POE (CN815)" vs "POE-CN815", "Аналог POE", canonical name)
            min_len = min(len(raw_tokens), len(cand_tokens))
            containment = len(intersection) / min_len if min_len > 0 else 0.0
            multi_token_contained = (
                len(intersection) >= 2 and (cand_norm in raw_norm or raw_norm in cand_norm)
            )
            full_token_subset = len(intersection) >= 2 and containment >= 0.99

            seq_ratio = SequenceMatcher(None, raw_norm, cand_norm).ratio()
            compact_ratio = SequenceMatcher(None, raw_compact, _compact_alnum(cand)).ratio()

            token_score = 0.55 * jaccard + 0.45 * containment if len(intersection) >= 2 else jaccard
            if multi_token_contained:
                token_score = max(token_score, 0.80 + 0.12 * jaccard)
            elif full_token_subset:
                token_score = max(token_score, 0.78 + 0.14 * jaccard)

            combined = max(seq_ratio, compact_ratio * 0.95, token_score)
            if combined > entry_best:
                entry_best = combined

        if entry_best > best_score:
            best_score = entry_best
            best_entry = entry

    if best_entry is not None and best_score >= fuzzy_threshold:
        clamped_confidence = round(min(0.94, max(0.60, best_score)), 4)
        return SynonymMatch(
            ingredient_id=best_entry.ingredient_id,
            canonical_code=best_entry.canonical_code,
            canonical_name=best_entry.canonical_name,
            match_method="token_fuzzy",
            confidence=clamped_confidence,
        )

    return None


def _is_mostly_text_column(
    column_name: str,
    sample_rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True if sampled non-empty values for ``column_name`` are predominantly non-numeric."""
    if not sample_rows:
        return False
    non_empty = 0
    numeric = 0
    for row in sample_rows:
        val = row.get(column_name)
        if val is None:
            continue
        if isinstance(val, str) and not val.strip():
            continue
        non_empty += 1
        if not parse_numeric_value(val).is_missing:
            numeric += 1
    if non_empty == 0:
        return False
    return (numeric / non_empty) < 0.30


def suggest_column_mapping(
    columns: Sequence[str],
    *,
    group_headers: dict[str, str | None],
    catalog: Sequence[CatalogIngredientEntry],
    detected_targets: Sequence[DetectedTarget] = (),
    sample_rows: Sequence[Mapping[str, Any]] = (),
) -> list[SuggestedColumnMapping]:
    """Infer column roles and canonical ingredient matches for an uploaded table."""
    target_by_norm: dict[str, DetectedTarget] = {
        normalize_synonym_text(t.property_name): t for t in detected_targets
    }

    suggestions: list[SuggestedColumnMapping] = []
    for col in columns:
        col_lower = col.strip().lower()
        col_norm = normalize_synonym_text(col)
        col_tokens = _tokenize(col)
        group_lower = (group_headers.get(col) or "").strip().lower()

        # 1. Explicit metadata columns: date, batch_code, note
        if any(kw in col_lower for kw in _DATE_KEYWORDS):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="experiment_date",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=None,
                )
            )
            continue

        if any(kw in col_lower for kw in _BATCH_CODE_KEYWORDS) or col_norm == "id":
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="batch_code",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=None,
                )
            )
            continue

        if any(kw in col_lower for kw in _NOTE_KEYWORDS) or any(
            kw in group_lower for kw in _GROUP_NOTE_KEYWORDS
        ):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="note",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=None,
                )
            )
            continue

        # 1b. Non-numeric utility / operator / family / equipment text columns -> auto-ignore
        if any(kw in col_lower for kw in _IGNORE_TEXT_KEYWORDS) or _is_mostly_text_column(
            col, sample_rows
        ):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="ignore",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=None,
                )
            )
            continue

        # 2. Target properties (by detected_targets match or group header)
        matched_target = target_by_norm.get(col_norm)
        if matched_target is not None or any(
            kw in group_lower for kw in _GROUP_PROPERTY_KEYWORDS
        ):
            unit = (
                matched_target.unit
                if matched_target is not None and matched_target.unit
                else _extract_unit_from_header(col)
            )
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="target_property",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=unit,
                )
            )
            continue

        # 3. Process parameters (by group header or keywords)
        if any(kw in group_lower for kw in _GROUP_PROCESS_KEYWORDS) or any(
            kw in col_lower for kw in _PROCESS_KEYWORDS
        ):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="process_param",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=_extract_unit_from_header(col),
                )
            )
            continue

        # 4. Ingredients (by group header or catalog synonym match)
        ing_match = match_ingredient_name(col, catalog)
        if any(kw in group_lower for kw in _GROUP_INGREDIENT_KEYWORDS) or ing_match is not None:
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="ingredient",
                    canonical_ingredient_id=ing_match.ingredient_id if ing_match else None,
                    canonical_code=ing_match.canonical_code if ing_match else None,
                    match_method=ing_match.match_method if ing_match else None,
                    confidence=ing_match.confidence if ing_match else None,
                    unit="%",
                )
            )
            continue

        # 4b. Explicit dosage-unit ingredient columns (e.g. CMC_HV_ppb, Water_Volume_mL)
        if any(marker in col_lower for marker in _INGREDIENT_UNIT_MARKERS):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="ingredient",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit="%",
                )
            )
            continue

        # 5. Fallback: target property keywords / exact tokens
        if any(kw in col_lower for kw in _PROPERTY_KEYWORDS) or bool(
            col_tokens & _PROPERTY_EXACT_TOKENS
        ):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="target_property",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit=_extract_unit_from_header(col),
                )
            )
            continue

        # 5b. Fallback: raw ingredient columns by dosage unit/material keywords (empty catalog)
        if any(kw in col_lower for kw in _INGREDIENT_FALLBACK_KEYWORDS):
            suggestions.append(
                SuggestedColumnMapping(
                    column_name=col,
                    role="ingredient",
                    canonical_ingredient_id=None,
                    canonical_code=None,
                    match_method=None,
                    confidence=None,
                    unit="%",
                )
            )
            continue

        # 6. Unknown column defaults to ignore
        suggestions.append(
            SuggestedColumnMapping(
                column_name=col,
                role="ignore",
                canonical_ingredient_id=None,
                canonical_code=None,
                match_method=None,
                confidence=None,
                unit=None,
            )
        )

    return suggestions
