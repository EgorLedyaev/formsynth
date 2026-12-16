"""Real parsers for Excel (.xlsx), CSV (.csv), and PDF (.pdf) industrial lab logs."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import openpyxl
import pdfplumber
from openpyxl.worksheet.worksheet import Worksheet

from app.etl.cleaner import parse_bool_value, parse_numeric_value

FileFormat = Literal["xlsx", "csv", "pdf"]
TargetDirection = Literal["maximize", "minimize", "target_range"]

_TARGET_SHEET_HEADER_TOKENS: frozenset[str] = frozenset(
    {
        "параметр",
        "свойство",
        "property",
        "property_name",
        "показатель",
    }
)
_TARGET_LIMIT_TOKENS: frozenset[str] = frozenset(
    {
        "мин_допуск",
        "макс_допуск",
        "цель_оптимизации",
        "min_limit",
        "max_limit",
        "direction",
        "допуск",
    }
)
_COST_KEYWORDS: tuple[str, ...] = ("себестоим", "cost", "цена", "руб", "₽")
_UTILITY_SHEET_KEYWORDS: tuple[str, ...] = (
    "data_dictionary",
    "data dictionary",
    "dictionary",
    "readme",
    "read_me",
    "metadata",
    "meta_data",
    "notes",
    "cover",
    "cover_page",
    "info",
    "bibliography",
    "references",
    "statistical_summary",
    "formulation_summary",
    "temperature_analysis",
    "family_by_temperature",
    "summary",
    "glossary",
    "описание",
    "справка",
    "инструкция",
    "легенда",
    "примечания",
)
_SUMMARY_ROW_MARKERS: tuple[str, ...] = (
    "statistical overview",
    "number of data",
    "minimum value",
    "maximum value",
    "10-th percentile",
    "25-th percentile",
    "50-th percentile",
    "75-th percentile",
    "90-th percentile",
    "standard deviation",
)
_SUBHEADER_FIRST_CELL_TOKENS: frozenset[str] = frozenset(
    {"symbol", "unit", "units", "ед.", "единица", "единицы", "размерность", "обозначение"}
)
_UNIT_TOKEN_RE = re.compile(
    r"^(?:-|—|–|°c|°f|°|%|wt%|mol%|vol%|g|kg|mg|ml|l|mm|cm|m|hz|ohm|s/cm|ms/cm|"
    r"mpa|gpa|kpa|pa|cp|ppb|ppm|mj/mol|ln\([^)]+\)|g/cm3|kg/m3|k|n/mm2|n/mm²)$",
    re.IGNORECASE,
)
_PDF_FOOTER_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|стр\.?\s*\d+(?:\s*(?:из|/)\s*\d+)?|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)
_PDF_FOOTNOTE_PREFIXES: tuple[str, ...] = (
    "*",
    "note:",
    "notes:",
    "source:",
    "table ",
    "примечание",
    "источник",
)


@dataclass(frozen=True, slots=True)
class DetectedTarget:
    """Target specification auto-detected from a secondary ГОСТ/ТУ workbook sheet."""

    property_name: str
    min_limit: float | None
    max_limit: float | None
    direction: TargetDirection
    unit: str | None
    is_cost_target: bool


@dataclass(slots=True)
class ParsedTable:
    """Normalized tabular representation returned by Excel, CSV, and PDF parsers."""

    file_format: FileFormat
    sheets: list[str]
    selected_sheet: str | None
    header_row_index: int
    columns: list[str]
    group_headers: dict[str, str | None] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    detected_targets: list[DetectedTarget] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CatalogIngredientRow:
    """Parsed row from an ingredient pricing/limits CSV catalog (e.g. raw_prices_limits.csv)."""

    canonical_code: str
    canonical_name: str
    synonyms: list[str]
    category: str | None
    price_rub_per_kg: float
    min_pct: float
    max_pct: float
    is_import_replaced: bool
    forbidden_with: list[str]


def _cell_is_non_empty(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return bool(val.strip())
    return True


def _cell_looks_numeric(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return True
    parsed = parse_numeric_value(val)
    return not parsed.is_missing


def _deduplicate_columns(raw_headers: list[Any]) -> list[str]:
    """Convert raw header cells into unique non-empty column names."""
    counts: dict[str, int] = {}
    result: list[str] = []
    for idx, cell in enumerate(raw_headers):
        base = " ".join(str(cell).split()).strip() if cell is not None else ""
        if not base:
            base = f"Column_{idx + 1}"
        count = counts.get(base, 0) + 1
        counts[base] = count
        if count == 1:
            result.append(base)
        else:
            result.append(f"{base} ({count})")
    return result


def _expand_worksheet_grid(
    ws: Worksheet,
) -> tuple[list[list[Any]], list[int]]:
    """Expand merged cells in an openpyxl worksheet into a dense 2D matrix.

    Also returns per-row count of horizontally merged cells (cells covered by a
    horizontal merge span with width > 1) to distinguish title/group banners from
    the true column header row.
    """
    max_row = ws.max_row or 0
    max_col = ws.max_column or 0
    if max_row == 0 or max_col == 0:
        return [], []

    grid: list[list[Any]] = [
        [ws.cell(r, c).value for c in range(1, max_col + 1)]
        for r in range(1, max_row + 1)
    ]
    horizontal_merge_counts: list[int] = [0] * max_row

    for cell_range in ws.merged_cells.ranges:
        min_col, min_row, rng_max_col, rng_max_row = cell_range.bounds
        top_left_val = ws.cell(min_row, min_col).value
        span_width = rng_max_col - min_col + 1
        for r in range(min_row, min(rng_max_row, max_row) + 1):
            if span_width > 1:
                horizontal_merge_counts[r - 1] += span_width
            for c in range(min_col, min(rng_max_col, max_col) + 1):
                grid[r - 1][c - 1] = top_left_val

    return grid, horizontal_merge_counts


def _is_utility_sheet_name(sheet_name: str) -> bool:
    """Return True if a workbook sheet name denotes documentation/dictionary/summary metadata."""
    norm = " ".join(sheet_name.strip().lower().replace("-", "_").split())
    norm_underscored = norm.replace(" ", "_")
    for kw in _UTILITY_SHEET_KEYWORDS:
        kw_u = kw.replace(" ", "_")
        if norm == kw or norm_underscored == kw_u or kw_u in norm_underscored:
            return True
    return False


def _is_summary_overview_row(row: list[Any]) -> bool:
    """Detect statistical-overview summary rows placed above a real table (e.g. FA-ACC)."""
    joined = " ".join(
        " ".join(str(v).split()).strip().lower() for v in row[:6] if _cell_is_non_empty(v)
    )
    return any(marker in joined for marker in _SUMMARY_ROW_MARKERS)


def _is_metadata_subheader_row(row: list[Any]) -> bool:
    """Detect symbol/unit metadata sub-header rows immediately under the header row."""
    non_empty = [" ".join(str(v).split()).strip() for v in row if _cell_is_non_empty(v)]
    if not non_empty:
        return False
    numeric_cnt = sum(1 for v in non_empty if _cell_looks_numeric(v))
    if numeric_cnt > 0:
        return False
    first_low = non_empty[0].lower()
    if first_low in _SUBHEADER_FIRST_CELL_TOKENS:
        return True
    unit_hits = sum(1 for v in non_empty if _UNIT_TOKEN_RE.match(v) is not None)
    return len(non_empty) >= 3 and (unit_hits / len(non_empty)) >= 0.60


def _skip_and_fuse_subheaders(
    grid: list[list[Any]],
    header_row_index: int,
    columns: list[str],
) -> tuple[list[str], int]:
    """Skip up to 2 symbol/unit sub-header rows beneath header_row_index, fusing units."""
    data_start = header_row_index + 1
    fused = list(columns)
    for _ in range(2):
        if data_start >= len(grid):
            break
        sub = grid[data_start]
        if not _is_metadata_subheader_row(sub):
            break
        first_cell = (
            " ".join(str(sub[0]).split()).strip().lower()
            if sub and _cell_is_non_empty(sub[0])
            else ""
        )
        is_unit_row = first_cell in {"unit", "units", "ед.", "единица", "единицы"} or (
            first_cell not in {"symbol", "обозначение"}
        )
        if is_unit_row:
            for idx, col_name in enumerate(fused):
                if idx >= len(sub) or not _cell_is_non_empty(sub[idx]):
                    continue
                unit_txt = " ".join(str(sub[idx]).split()).strip()
                if (
                    unit_txt not in {"-", "—", "–", "unit", "units"}
                    and len(unit_txt) <= 16
                    and unit_txt.lower() not in col_name.lower()
                ):
                    fused[idx] = f"{col_name} ({unit_txt})"
        data_start += 1
    return _deduplicate_columns(fused), data_start


def _detect_header_row_index(
    grid: list[list[Any]],
    horizontal_merge_counts: list[int] | None = None,
) -> int:
    """Automatically detect the 0-based index of the true column header row."""
    if not grid:
        return 0

    scan_limit = min(30, len(grid))
    best_idx = 0
    best_score = -1e9

    for idx in range(scan_limit):
        row = grid[idx]
        non_empty_vals = [v for v in row if _cell_is_non_empty(v)]
        if not non_empty_vals:
            continue
        if _is_summary_overview_row(row):
            continue

        distinct_strings = {
            " ".join(str(v).split()).strip()
            for v in non_empty_vals
            if isinstance(v, str) and not _cell_looks_numeric(v)
        }
        distinct_all = {" ".join(str(v).split()).strip() for v in non_empty_vals}
        numeric_count = sum(1 for v in non_empty_vals if _cell_looks_numeric(v))

        # Single merged banner / title row (only 1 distinct label across the sheet)
        if len(distinct_all) <= 1 and len(row) > 2:
            continue

        merge_penalty = 0.0
        if horizontal_merge_counts is not None and horizontal_merge_counts[idx] > 0:
            merge_penalty = float(horizontal_merge_counts[idx]) * 1.5

        # Look ahead past optional symbol/unit sub-headers to score real numeric data density.
        look_start = idx + 1
        while look_start < len(grid) and look_start <= idx + 2 and _is_metadata_subheader_row(
            grid[look_start]
        ):
            look_start += 1

        next_row_numeric_bonus = 0.0
        if look_start < len(grid):
            next_row = grid[look_start]
            if not _is_summary_overview_row(next_row):
                next_non_empty = [v for v in next_row if _cell_is_non_empty(v)]
                next_num = sum(1 for v in next_non_empty if _cell_looks_numeric(v))
                next_row_numeric_bonus = float(next_num) * 1.2

        # Prefer rows rich in distinct string labels, low numeric content, low merges,
        # immediately followed by numeric data rows.
        score = (
            float(len(distinct_strings)) * 3.0
            + float(len(distinct_all)) * 0.5
            - float(numeric_count) * 2.5
            - merge_penalty
            + next_row_numeric_bonus
        )

        if score > best_score:
            best_score = score
            best_idx = idx

    return best_idx


def _extract_group_headers(
    grid: list[list[Any]],
    header_row_index: int,
    columns: list[str],
    horizontal_merge_counts: list[int] | None = None,
) -> dict[str, str | None]:
    """Extract optional merged group headers from the row immediately above header_row_index."""
    if header_row_index <= 0 or header_row_index - 1 >= len(grid):
        return {col: None for col in columns}

    prev_row = grid[header_row_index - 1]
    prev_non_empty = [
        " ".join(str(v).split()).strip() for v in prev_row if _cell_is_non_empty(v)
    ]
    distinct_prev = set(prev_non_empty)

    # Ignore single-cell sheet title banners (only 1 label across whole sheet)
    if len(distinct_prev) <= 1:
        return {col: None for col in columns}

    has_merges = (
        horizontal_merge_counts is not None and horizontal_merge_counts[header_row_index - 1] > 0
    )
    if not has_merges and len(distinct_prev) >= len(columns):
        return {col: None for col in columns}

    group_headers: dict[str, str | None] = {}
    for idx, col_name in enumerate(columns):
        val = prev_row[idx] if idx < len(prev_row) else None
        cleaned = " ".join(str(val).split()).strip() if _cell_is_non_empty(val) else None
        group_headers[col_name] = cleaned
    return group_headers


def _is_target_spec_sheet(grid: list[list[Any]]) -> bool:
    """Return True if a sheet looks like a ГОСТ/ТУ target specification table."""
    for row in grid[:5]:
        tokens = {
            " ".join(str(v).split()).strip().lower()
            for v in row
            if isinstance(v, str) and v.strip()
        }
        has_param = bool(tokens & _TARGET_SHEET_HEADER_TOKENS)
        has_limit = any(
            any(key in tok for key in _TARGET_LIMIT_TOKENS) for tok in tokens
        )
        if has_param and has_limit:
            return True
    return False


def _normalize_direction(
    raw_direction: Any,
    min_limit: float | None,
    max_limit: float | None,
) -> TargetDirection:
    text = str(raw_direction or "").strip().lower()
    if text in {"maximize", "max", "максимизация", "максимизировать", "макс"}:
        return "maximize"
    if text in {"minimize", "min", "минимизация", "минимизировать", "мин"}:
        return "minimize"
    if text in {"target_range", "range", "диапазон", "целевой диапазон"}:
        return "target_range"
    if min_limit is not None and max_limit is not None:
        return "target_range"
    if max_limit is not None and min_limit is None:
        return "minimize"
    return "maximize"


def _parse_targets_from_grid(grid: list[list[Any]]) -> list[DetectedTarget]:
    """Parse DetectedTarget rows from a target-spec sheet grid."""
    header_idx: int | None = None
    for idx, row in enumerate(grid[:5]):
        tokens = {
            " ".join(str(v).split()).strip().lower()
            for v in row
            if isinstance(v, str) and v.strip()
        }
        if tokens & _TARGET_SHEET_HEADER_TOKENS:
            header_idx = idx
            break
    if header_idx is None:
        return []

    headers = [
        " ".join(str(v).split()).strip().lower() if v is not None else ""
        for v in grid[header_idx]
    ]

    def _find_col(candidates: tuple[str, ...]) -> int | None:
        for i, h in enumerate(headers):
            if any(c in h for c in candidates):
                return i
        return None

    name_col = _find_col(("параметр", "свойство", "property", "показатель"))
    min_col = _find_col(("мин", "min"))
    max_col = _find_col(("макс", "max"))
    dir_col = _find_col(("цель", "направлен", "direction"))
    unit_col = _find_col(("единиц", "unit", "ед."))

    if name_col is None:
        return []

    targets: list[DetectedTarget] = []
    for row in grid[header_idx + 1 :]:
        raw_name = row[name_col] if name_col < len(row) else None
        if not _cell_is_non_empty(raw_name):
            continue
        prop_name = " ".join(str(raw_name).split()).strip()
        min_parsed = (
            parse_numeric_value(row[min_col])
            if min_col is not None and min_col < len(row)
            else None
        )
        max_parsed = (
            parse_numeric_value(row[max_col])
            if max_col is not None and max_col < len(row)
            else None
        )
        min_val = min_parsed.value if min_parsed is not None and not min_parsed.is_missing else None
        max_val = max_parsed.value if max_parsed is not None and not max_parsed.is_missing else None
        raw_dir = row[dir_col] if dir_col is not None and dir_col < len(row) else None
        direction = _normalize_direction(raw_dir, min_val, max_val)
        raw_unit = row[unit_col] if unit_col is not None and unit_col < len(row) else None
        unit = " ".join(str(raw_unit).split()).strip() if _cell_is_non_empty(raw_unit) else None

        combined_lower = f"{prop_name} {unit or ''}".lower()
        is_cost = any(kw in combined_lower for kw in _COST_KEYWORDS)

        targets.append(
            DetectedTarget(
                property_name=prop_name,
                min_limit=min_val,
                max_limit=max_val,
                direction=direction,
                unit=unit,
                is_cost_target=is_cost,
            )
        )
    return targets


def _grid_to_rows(
    grid: list[list[Any]],
    data_start_index: int,
    columns: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_row in grid[data_start_index:]:
        if not any(_cell_is_non_empty(v) for v in raw_row):
            continue
        record: dict[str, Any] = {}
        for idx, col_name in enumerate(columns):
            val = raw_row[idx] if idx < len(raw_row) else None
            record[col_name] = val
        rows.append(record)
    return rows


def _count_numeric_data_rows(
    grid: list[list[Any]],
    merges: list[int] | None = None,
) -> int:
    """Count rows below the detected header containing at least 2 valid numeric cells."""
    if len(grid) <= 1:
        return 0
    hdr_idx = _detect_header_row_index(grid, merges)
    count = 0
    for row in grid[hdr_idx + 1 :]:
        num_cells = sum(1 for v in row if _cell_looks_numeric(v))
        if num_cells >= 2:
            count += 1
    return count


def parse_excel(
    data: bytes,
    *,
    sheet_name: str | None = None,
    header_row_index: int | None = None,
) -> ParsedTable:
    """Parse an .xlsx workbook with merged-cell handling, header detection, and target discovery."""
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        if not sheet_names:
            raise ValueError("Excel workbook contains no sheets.")

        expanded_sheets: dict[str, tuple[list[list[Any]], list[int]]] = {}
        detected_targets: list[DetectedTarget] = []

        for name in sheet_names:
            grid, merges = _expand_worksheet_grid(wb[name])
            expanded_sheets[name] = (grid, merges)
            if _is_target_spec_sheet(grid):
                detected_targets.extend(_parse_targets_from_grid(grid))

        if sheet_name is not None:
            if sheet_name not in expanded_sheets:
                raise ValueError(
                    f"Sheet '{sheet_name}' not found in workbook. Available: {sheet_names}"
                )
            selected = sheet_name
        else:
            # Prefer primary tabular data sheets: skip target-spec sheets and metadata/dictionary
            # sheets (Data_Dictionary, README, Cover_Page, Statistical_Summary, Bibliography, ...),
            # then pick the sheet with the most valid numeric data rows.
            primary_candidates = [
                name
                for name in sheet_names
                if not _is_target_spec_sheet(expanded_sheets[name][0])
                and not _is_utility_sheet_name(name)
            ]
            non_target_candidates = [
                name
                for name in sheet_names
                if not _is_target_spec_sheet(expanded_sheets[name][0])
            ]
            pool = (
                primary_candidates
                if primary_candidates
                else (non_target_candidates if non_target_candidates else sheet_names)
            )
            selected = max(
                pool,
                key=lambda n: (
                    _count_numeric_data_rows(expanded_sheets[n][0], expanded_sheets[n][1]),
                    len(expanded_sheets[n][0]),
                ),
            )

        sel_grid, sel_merges = expanded_sheets[selected]
        if not sel_grid:
            return ParsedTable(
                file_format="xlsx",
                sheets=sheet_names,
                selected_sheet=selected,
                header_row_index=0,
                columns=[],
                group_headers={},
                rows=[],
                detected_targets=detected_targets,
            )

        resolved_header = (
            header_row_index
            if header_row_index is not None
            else _detect_header_row_index(sel_grid, sel_merges)
        )
        if resolved_header < 0 or resolved_header >= len(sel_grid):
            raise ValueError(
                f"header_row_index={resolved_header} is out of bounds for sheet '{selected}' "
                f"({len(sel_grid)} rows)."
            )

        raw_columns = _deduplicate_columns(sel_grid[resolved_header])
        if header_row_index is None:
            columns, data_start = _skip_and_fuse_subheaders(sel_grid, resolved_header, raw_columns)
        else:
            columns, data_start = raw_columns, resolved_header + 1
        group_headers = _extract_group_headers(sel_grid, resolved_header, columns, sel_merges)
        rows = _grid_to_rows(sel_grid, data_start, columns)

        return ParsedTable(
            file_format="xlsx",
            sheets=sheet_names,
            selected_sheet=selected,
            header_row_index=resolved_header,
            columns=columns,
            group_headers=group_headers,
            rows=rows,
            detected_targets=detected_targets,
        )
    finally:
        wb.close()


def _decode_csv_bytes(data: bytes) -> str:
    """Decode CSV bytes trying UTF-8 with BOM, UTF-8, and Windows-1251."""
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("cp1251", errors="replace")


def _detect_csv_delimiter(text: str) -> str:
    """Detect CSV delimiter among ';', ',', and '\\t', resilient to lists/tuples inside cells."""
    sample_lines = [line for line in text.splitlines() if line.strip()][:10]
    if not sample_lines:
        return ","

    candidates = (";", ",", "\t")

    # Prefer any delimiter with consistent positive frequency across sampled lines
    # (prevents csv.Sniffer from picking ',' when cells contain Python lists '[1.0, 2.0, ...]').
    best_consistent: tuple[int, str] | None = None
    for delim in candidates:
        counts = [line.count(delim) for line in sample_lines]
        if (
            counts[0] >= 2
            and min(counts) == max(counts)
            and (best_consistent is None or counts[0] > best_consistent[0])
        ):
            best_consistent = (counts[0], delim)
    if best_consistent is not None:
        return best_consistent[1]

    sample = "\n".join(sample_lines)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(candidates))
        if dialect.delimiter in candidates:
            # Guard against Sniffer choosing ',' when header clearly uses ';' or '\t'
            header_counts = {d: sample_lines[0].count(d) for d in candidates}
            if header_counts[dialect.delimiter] >= max(header_counts.values()):
                return dialect.delimiter
    except csv.Error:
        pass

    # Fallback: pick delimiter with highest consistent count in header line
    first_line = sample_lines[0]
    best_delim = max(candidates, key=lambda d: first_line.count(d))
    return best_delim if first_line.count(best_delim) > 0 else ","


def parse_csv(
    data: bytes,
    *,
    header_row_index: int | None = None,
) -> ParsedTable:
    """Parse a CSV file with automatic encoding and delimiter detection."""
    text = _decode_csv_bytes(data)
    delimiter = _detect_csv_delimiter(text)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    raw_grid: list[list[Any]] = [list(row) for row in reader if any(cell.strip() for cell in row)]

    if not raw_grid:
        return ParsedTable(
            file_format="csv",
            sheets=[],
            selected_sheet=None,
            header_row_index=0,
            columns=[],
            group_headers={},
            rows=[],
            detected_targets=[],
        )

    max_width = max(len(r) for r in raw_grid)
    grid: list[list[Any]] = [r + [None] * (max_width - len(r)) for r in raw_grid]

    resolved_header = (
        header_row_index
        if header_row_index is not None
        else _detect_header_row_index(grid)
    )
    if resolved_header < 0 or resolved_header >= len(grid):
        raise ValueError(
            f"header_row_index={resolved_header} is out of bounds for CSV ({len(grid)} rows)."
        )

    raw_columns = _deduplicate_columns(grid[resolved_header])
    if header_row_index is None:
        columns, data_start = _skip_and_fuse_subheaders(grid, resolved_header, raw_columns)
    else:
        columns, data_start = raw_columns, resolved_header + 1
    group_headers = _extract_group_headers(grid, resolved_header, columns)
    rows = _grid_to_rows(grid, data_start, columns)

    return ParsedTable(
        file_format="csv",
        sheets=[],
        selected_sheet=None,
        header_row_index=resolved_header,
        columns=columns,
        group_headers=group_headers,
        rows=rows,
        detected_targets=[],
    )


def _is_pdf_noise_row(row: list[Any], table_width: int) -> bool:
    """Detect page footers, footnotes, or single-cell prose lines inside extracted PDF tables."""
    non_empty = [" ".join(str(v).split()).strip() for v in row if _cell_is_non_empty(v)]
    if not non_empty:
        return True
    if len(non_empty) == 1:
        text = non_empty[0]
        if _PDF_FOOTER_RE.match(text):
            return True
        low = text.lower()
        if any(low.startswith(pref) for pref in _PDF_FOOTNOTE_PREFIXES):
            return True
        if table_width >= 3 and not _cell_looks_numeric(text) and len(text) >= 12:
            return True
    first_low = non_empty[0].lower()
    if any(first_low.startswith(pref) for pref in _PDF_FOOTNOTE_PREFIXES):
        num_cnt = sum(1 for v in non_empty if _cell_looks_numeric(v))
        if num_cnt == 0:
            return True
    return False


def _is_repeated_pdf_header(row: list[Any], header_tokens: list[set[str]]) -> bool:
    """Return True if a row repeats the PDF header on a continuation page (>= 60% overlap)."""
    n_cols = len(header_tokens)
    if n_cols == 0:
        return False
    non_empty = [v for v in row[:n_cols] if _cell_is_non_empty(v)]
    if not non_empty:
        return False
    numeric_cnt = sum(1 for v in non_empty if _cell_looks_numeric(v))
    if numeric_cnt >= max(2, len(non_empty) // 2):
        return False
    matches = 0
    for idx, h_toks in enumerate(header_tokens):
        cell_val = row[idx] if idx < len(row) else None
        if not _cell_is_non_empty(cell_val):
            continue
        cell_toks = set(re.findall(r"[a-zа-яё0-9]+", str(cell_val).lower()))
        if h_toks and cell_toks and (h_toks == cell_toks or len(h_toks & cell_toks) >= 1):
            matches += 1
    return (matches / n_cols) >= 0.60


def parse_pdf(
    data: bytes,
    *,
    header_row_index: int | None = None,
) -> ParsedTable:
    """Extract structured laboratory protocol tables from a multi-page PDF using pdfplumber."""
    bordered_rows: list[list[Any]] = []
    text_rows: list[list[Any]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            page_bordered = page.extract_tables() or []
            for table in page_bordered:
                for raw_row in table:
                    cleaned_row = [
                        " ".join(cell.split()).strip() if isinstance(cell, str) else cell
                        for cell in raw_row
                    ]
                    if any(_cell_is_non_empty(v) for v in cleaned_row):
                        bordered_rows.append(cleaned_row)
            if not page_bordered:
                page_text = (
                    page.extract_tables(
                        table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "text",
                        }
                    )
                    or []
                )
                for table in page_text:
                    for raw_row in table:
                        cleaned_row = [
                            " ".join(cell.split()).strip() if isinstance(cell, str) else cell
                            for cell in raw_row
                        ]
                        if any(_cell_is_non_empty(v) for v in cleaned_row):
                            text_rows.append(cleaned_row)

    extracted_rows = bordered_rows if bordered_rows else text_rows
    if not extracted_rows:
        raise ValueError("No tabular data could be extracted from the PDF document.")

    max_width = max(len(r) for r in extracted_rows)
    grid: list[list[Any]] = [r + [None] * (max_width - len(r)) for r in extracted_rows]

    resolved_header = (
        header_row_index
        if header_row_index is not None
        else _detect_header_row_index(grid)
    )
    if resolved_header < 0 or resolved_header >= len(grid):
        raise ValueError(
            f"header_row_index={resolved_header} is out of bounds for PDF ({len(grid)} rows)."
        )

    columns = _deduplicate_columns(grid[resolved_header])
    header_tokens = [set(re.findall(r"[a-zа-яё0-9]+", c.lower())) for c in columns]

    data_grid: list[list[Any]] = []
    for row in grid[resolved_header + 1 :]:
        if _is_pdf_noise_row(row, len(columns)):
            continue
        if _is_repeated_pdf_header(row, header_tokens):
            continue
        data_grid.append(row)

    rows = _grid_to_rows([grid[resolved_header], *data_grid], 1, columns)

    return ParsedTable(
        file_format="pdf",
        sheets=[],
        selected_sheet=None,
        header_row_index=resolved_header,
        columns=columns,
        group_headers={col: None for col in columns},
        rows=rows,
        detected_targets=[],
    )


def parse_file(
    data: bytes,
    file_format: FileFormat,
    *,
    sheet_name: str | None = None,
    header_row_index: int | None = None,
) -> ParsedTable:
    """Dispatch parsing to Excel, CSV, or PDF parser based on file_format."""
    if file_format == "xlsx":
        return parse_excel(data, sheet_name=sheet_name, header_row_index=header_row_index)
    if file_format == "csv":
        return parse_csv(data, header_row_index=header_row_index)
    if file_format == "pdf":
        return parse_pdf(data, header_row_index=header_row_index)
    raise ValueError(f"Unsupported file format: {file_format}")


def parse_ingredients_catalog_csv(data: bytes) -> list[CatalogIngredientRow]:
    """Parse an ingredient pricing & limits catalog CSV (raw_prices_limits.csv)."""
    parsed = parse_csv(data, header_row_index=0)
    if not parsed.columns:
        raise ValueError("Ingredients CSV file is empty.")

    col_lookup = {col.strip().lower(): col for col in parsed.columns}

    def _get_col(row: dict[str, Any], *aliases: str) -> Any:
        for alias in aliases:
            actual = col_lookup.get(alias.lower())
            if actual is not None:
                return row.get(actual)
        return None

    items: list[CatalogIngredientRow] = []
    for row in parsed.rows:
        raw_code = _get_col(row, "canonical_id", "canonical_code", "code", "код")
        raw_name = _get_col(row, "canonical_name", "name", "наименование")
        if not _cell_is_non_empty(raw_code) or not _cell_is_non_empty(raw_name):
            continue

        code = str(raw_code).strip()
        name = str(raw_name).strip()

        raw_syns = _get_col(row, "synonyms", "синонимы")
        synonyms: list[str] = []
        if _cell_is_non_empty(raw_syns):
            synonyms = [
                part.strip()
                for part in str(raw_syns).replace("|", ";").split(";")
                if part.strip()
            ]

        raw_cat = _get_col(row, "category", "категория")
        category = str(raw_cat).strip() if _cell_is_non_empty(raw_cat) else None

        price_parsed = parse_numeric_value(_get_col(row, "price_rub_per_kg", "price", "цена"))
        min_parsed = parse_numeric_value(_get_col(row, "min_pct", "min"))
        max_parsed = parse_numeric_value(_get_col(row, "max_pct", "max"))

        price = price_parsed.value if price_parsed.value is not None else 0.0
        min_pct = min_parsed.value if min_parsed.value is not None else 0.0
        max_pct = max_parsed.value if max_parsed.value is not None else 100.0

        is_replaced = parse_bool_value(
            _get_col(row, "is_import_replaced", "import_replaced"),
            default=False,
        )

        raw_forbidden = _get_col(row, "forbidden_with", "incompatible_with")
        forbidden_with: list[str] = []
        if _cell_is_non_empty(raw_forbidden):
            raw_forb_str = str(raw_forbidden).replace(",", ";")
            forbidden_with = [part.strip() for part in raw_forb_str.split(";") if part.strip()]

        items.append(
            CatalogIngredientRow(
                canonical_code=code,
                canonical_name=name,
                synonyms=synonyms,
                category=category,
                price_rub_per_kg=price,
                min_pct=min_pct,
                max_pct=max_pct,
                is_import_replaced=is_replaced,
                forbidden_with=forbidden_with,
            )
        )

    return items
