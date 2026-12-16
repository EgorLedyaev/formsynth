"""Air-gapped Candidate Passport export (PDF via fpdf2 + 3-sheet XLSX via openpyxl).

Strictly follows docs/04_passport_template.md:
- 3-sheet XLSX with exact canonical sheet names (PASSPORT_XLSX_SHEETS) and LIVE Excel formulas
  (=SUM(...) for 100% simplex verification and live cross-sheet cost/savings formulas).
- Landscape A4 PDF with local Cyrillic TTF font discovery (100% offline/air-gapped),
  trust block (retrotest metrics + vector mini Actual-vs-Predicted charts), candidate table,
  native vector Pareto-front scatter chart, and technologist warnings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from ml_core.schemas.formulation import DoeResponse
from ml_core.schemas.passport import PASSPORT_XLSX_SHEETS
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.api.schemas import (
    OptimizationCandidateOut,
    OptimizationRunDetailOut,
    ParetoPointOut,
)
from app.api.v1.retrotest_export import (
    _CYRILLIC_TRANSLIT,
    _discover_local_unicode_font,
    _safe_excel_text,
)

# --- OpenPyXL Styles ---

_HEADER_FILL = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
_PASS_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
_RISK_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_OOD_HIGH_FILL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
_LAB_INPUT_FILL = PatternFill(start_color="FEFCE8", end_color="FEFCE8", fill_type="solid")

_HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1E3A5F")
_SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1E3A5F")
_BODY_FONT = Font(name="Calibri", size=10, color="111827")
_BOLD_BODY_FONT = Font(name="Calibri", size=10, bold=True, color="111827")
_THIN_SIDE = Side(style="thin", color="CBD5E1")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)

_VERTICAL_LABELS: dict[str, str] = {
    "petrochem_specialties": "Нефтегаз, нефтехимия и спецхимия",
    "agrochem": "Агрохимия",
    "cosmetics_household": "Косметика и бытовая химия",
    "coatings_construction": "ЛКМ, клеи и строительная химия",
    "pharma_biotech": "Фармацевтика и биотех",
}

_EXTRA_ASCII_MAP: dict[str, str] = {
    "₽": "RUB",
    "↔": "<->",
    "…": "...",
    "•": "-",
    "≥": ">=",
    "≤": "<=",
    "«": '"',
    "»": '"',
}


@dataclass(frozen=True, slots=True)
class PassportIngredientSpec:
    """Ingredient pricing and dosage bounds displayed in Sheet 3 and referenced by Sheet 1."""

    canonical_code: str
    canonical_name: str
    category: str | None
    price_rub_per_kg: float
    min_pct: float
    max_pct: float
    is_import_replaced: bool


@dataclass(frozen=True, slots=True)
class PassportTargetSpec:
    """Target GOST/TU specification metadata for Candidate Passport formatting."""

    property_name: str
    unit: str | None
    min_limit: float | None
    max_limit: float | None
    direction: str
    is_cost_target: bool


def _transliterate_ascii_extended(text: str) -> str:
    """Fallback transliteration when no local Unicode TTF font is present."""
    out: list[str] = []
    for ch in text:
        if ch in _EXTRA_ASCII_MAP:
            out.append(_EXTRA_ASCII_MAP[ch])
        elif ch in _CYRILLIC_TRANSLIT:
            out.append(_CYRILLIC_TRANSLIT[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _style_header_row(ws: Worksheet, row_idx: int, col_count: int) -> None:
    for col_idx in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER
    ws.row_dimensions[row_idx].height = 26


def _autofit_columns(ws: Worksheet, *, min_width: int = 11, max_width: int = 36) -> None:
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        best = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            text = str(val)
            # Avoid inflating width from long Excel formulas
            if text.startswith("="):
                best = max(best, 16)
            else:
                best = max(best, min(max_width, len(text) + 3))
        ws.column_dimensions[col_letter].width = best


def _resolve_ordered_columns(
    detail: OptimizationRunDetailOut,
    ingredients: Sequence[PassportIngredientSpec],
    targets: Sequence[PassportTargetSpec],
) -> tuple[list[str], list[str], list[str]]:
    """Return deterministic (ingredient_codes, process_param_names, target_property_names)."""
    ing_codes: list[str] = [ing.canonical_code for ing in ingredients]
    seen_ing = set(ing_codes)
    for cand in detail.candidates:
        for code in sorted(cand.ingredient_shares.keys()):
            if code not in seen_ing:
                ing_codes.append(code)
                seen_ing.add(code)

    proc_set: set[str] = set()
    for cand in detail.candidates:
        proc_set.update(cand.process_params.keys())
    proc_names = sorted(proc_set)

    target_names: list[str] = [t.property_name for t in targets if not t.is_cost_target]
    seen_targets = set(target_names)
    for cand in detail.candidates:
        for prop in cand.predictions:
            if prop not in seen_targets:
                target_names.append(prop)
                seen_targets.add(prop)

    return ing_codes, proc_names, target_names


def build_passport_xlsx(
    *,
    project_name: str,
    vertical: str,
    detail: OptimizationRunDetailOut,
    ingredients: Sequence[PassportIngredientSpec],
    targets: Sequence[PassportTargetSpec],
) -> bytes:
    """Build 3-sheet air-gapped Candidate Passport XLSX strictly matching docs/04_passport_template.

    Sheet 1 (`1_Паспорт_кандидатов`) uses LIVE Excel formulas:
    - `=SUM(...)` for the 100% simplex mass-balance verification column
    - `=(C4/100*'3_Метрики_модели'!$D$13 + ...)*1000` for raw-material cost (RUB/t)
    - Live savings formulas referencing `'3_Метрики_модели'!$B$2` when baseline cost is set.
    """
    sheet1_name, sheet2_name, sheet3_name = PASSPORT_XLSX_SHEETS
    wb = Workbook()

    ws_passport = wb.active
    assert ws_passport is not None
    ws_passport.title = sheet1_name
    ws_lab = wb.create_sheet(title=sheet2_name)
    ws_metrics = wb.create_sheet(title=sheet3_name)

    ing_codes, proc_names, target_names = _resolve_ordered_columns(detail, ingredients, targets)
    ing_spec_by_code = {ing.canonical_code: ing for ing in ingredients}

    # =========================================================================
    # Sheet 3: 3_Метрики_модели (built first to lock exact cell coordinates!)
    # =========================================================================
    ws_metrics.cell(
        row=1,
        column=1,
        value="ФормСинтез — Метрики модели, ограничения сырья и прайс-лист",
    ).font = _TITLE_FONT

    # Row 2 holds Baseline Cost in exact cell $B$2 referenced by Sheet 1 savings formulas
    baseline_lbl = ws_metrics.cell(row=2, column=1, value="Базовая себестоимость, ₽/т")
    baseline_lbl.fill = _SUBHEADER_FILL
    baseline_lbl.font = _SECTION_FONT
    baseline_lbl.border = _CELL_BORDER
    baseline_val = ws_metrics.cell(
        row=2,
        column=2,
        value=(
            float(detail.baseline_cost_per_ton_rub)
            if detail.baseline_cost_per_ton_rub is not None
            else None
        ),
    )
    baseline_val.font = _BOLD_BODY_FONT
    baseline_val.border = _CELL_BORDER
    if detail.baseline_cost_per_ton_rub is not None:
        baseline_val.number_format = "#,##0.00"
    baseline_cost_ref = f"'{sheet3_name}'!$B$2"

    vertical_display = _VERTICAL_LABELS.get(vertical, vertical)
    meta_rows: list[tuple[str, str | int | float]] = [
        ("Проект", _safe_excel_text(project_name)),
        ("Вертикаль", _safe_excel_text(vertical_display)),
        ("ID запуска оптимизации", str(detail.id)),
        ("Итерация оптимизации", detail.iteration_number),
        ("Версия модели", _safe_excel_text(detail.model_version or "—")),
        ("Вычислительный бэкенд", detail.compute_backend),
        ("Исторических замесов в обучении", detail.n_training_samples),
        ("Доверительный уровень MAPIE", f"{(1.0 - detail.alpha) * 100.0:.0f}%"),
        ("Дата расчета (UTC)", detail.created_at.strftime("%Y-%m-%d %H:%M:%S")),
    ]
    for offset, (label, val) in enumerate(meta_rows, start=3):
        c_lbl = ws_metrics.cell(row=offset, column=1, value=label)
        c_val = ws_metrics.cell(row=offset, column=2, value=val)
        c_lbl.fill = _SUBHEADER_FILL
        c_lbl.font = _SECTION_FONT
        c_val.font = _BODY_FONT
        c_lbl.border = _CELL_BORDER
        c_val.border = _CELL_BORDER

    # Ingredient price list & bounds table (exact price cells in column D!)
    ing_section_row = len(meta_rows) + 4
    ws_metrics.cell(
        row=ing_section_row,
        column=1,
        value="Прайс-лист сырья и границы дозирования (используются формулами вкладки 1)",
    ).font = _SECTION_FONT

    ing_header_row = ing_section_row + 1
    ing_headers = [
        "Код (canonical_code)",
        "Наименование",
        "Категория",
        "Цена, ₽/кг",
        "Мин. доля, %",
        "Макс. доля, %",
        "Импортозамещаемый",
    ]
    for col_idx, header in enumerate(ing_headers, start=1):
        ws_metrics.cell(row=ing_header_row, column=col_idx, value=header)
    _style_header_row(ws_metrics, ing_header_row, len(ing_headers))

    price_cell_by_code: dict[str, str] = {}
    cur_m_row = ing_header_row + 1
    for code in ing_codes:
        spec = ing_spec_by_code.get(code)
        row_vals: list[str | float] = [
            _safe_excel_text(code),
            _safe_excel_text(spec.canonical_name if spec is not None else code),
            _safe_excel_text((spec.category or "—") if spec is not None else "—"),
            float(spec.price_rub_per_kg) if spec is not None else 0.0,
            float(spec.min_pct) if spec is not None else 0.0,
            float(spec.max_pct) if spec is not None else 100.0,
            "Да" if (spec is not None and spec.is_import_replaced) else "Нет",
        ]
        fmts = [None, None, None, "#,##0.00", "0.00", "0.00", None]
        for col_idx, (val, fmt) in enumerate(zip(row_vals, fmts, strict=True), start=1):
            cell = ws_metrics.cell(row=cur_m_row, column=col_idx, value=val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            if fmt is not None:
                cell.number_format = fmt
        price_cell_by_code[code] = f"'{sheet3_name}'!$D${cur_m_row}"
        cur_m_row += 1

    # Retrotest trust metrics table
    ret_section_row = cur_m_row + 2
    ws_metrics.cell(
        row=ret_section_row,
        column=1,
        value="Итоги слепого ретро-теста (Блок доверия)",
    ).font = _SECTION_FONT

    ret_header_row = ret_section_row + 1
    ret_headers = [
        "Свойство",
        "R² (модель)",
        "R² (Ridge)",
        "MAE (модель)",
        "MAE (Ridge)",
        "RMSE",
        "PICP 90%",
        "Оценено замесов",
    ]
    for col_idx, header in enumerate(ret_headers, start=1):
        ws_metrics.cell(row=ret_header_row, column=col_idx, value=header)
    _style_header_row(ws_metrics, ret_header_row, len(ret_headers))

    cur_r_row = ret_header_row + 1
    if detail.retrotest_metrics:
        for m in detail.retrotest_metrics:
            r_vals: list[str | int | float] = [
                _safe_excel_text(m.property_name),
                m.r2,
                m.baseline_r2,
                m.mae,
                m.baseline_mae,
                m.rmse,
                m.picp,
                m.n_evaluated,
            ]
            r_fmts = [None, "0.000", "0.000", "0.000", "0.000", "0.000", "0.0%", "0"]
            for col_idx, (val, fmt) in enumerate(zip(r_vals, r_fmts, strict=True), start=1):
                cell = ws_metrics.cell(row=cur_r_row, column=col_idx, value=val)
                cell.font = _BODY_FONT
                cell.border = _CELL_BORDER
                if fmt is not None:
                    cell.number_format = fmt
            cur_r_row += 1
    else:
        empty_cell = ws_metrics.cell(
            row=cur_r_row,
            column=1,
            value="Слепой ретро-тест не привязан к данному запуску оптимизации.",
        )
        empty_cell.font = _BODY_FONT

    _autofit_columns(ws_metrics)

    # =========================================================================
    # Sheet 1: 1_Паспорт_кандидатов (with LIVE Excel formulas!)
    # =========================================================================
    ws_passport.cell(
        row=1,
        column=1,
        value=f"ФормСинтез — Паспорт кандидатов (Итерация {detail.iteration_number})",
    ).font = _TITLE_FONT
    ws_passport.cell(
        row=2,
        column=1,
        value=(
            f"Проект: {project_name} | Вертикаль: {vertical_display} | "
            f"ID запуска: {detail.id} | Модель: {detail.model_version or '—'}"
        ),
    ).font = _BODY_FONT

    header_row = 3
    headers_s1: list[str] = ["Rank", "Candidate ID"]
    ing_col_indices: list[tuple[int, str]] = []
    for code in ing_codes:
        col_idx = len(headers_s1) + 1
        ing_col_indices.append((col_idx, code))
        headers_s1.append(f"{code} (% масс.)")

    sum_col_idx = len(headers_s1) + 1
    headers_s1.append("Сумма долей, %")

    proc_col_indices: list[tuple[int, str]] = []
    for pname in proc_names:
        proc_col_indices.append((len(headers_s1) + 1, pname))
        headers_s1.append(pname)

    target_col_groups: list[tuple[int, str]] = []
    for tname in target_names:
        start_c = len(headers_s1) + 1
        target_col_groups.append((start_c, tname))
        headers_s1.extend(
            [
                f"{tname} (Прогноз)",
                f"{tname} [Нижн.]",
                f"{tname} [Верхн.]",
                f"{tname} (ГОСТ)",
            ]
        )

    cost_col_idx = len(headers_s1) + 1
    headers_s1.append("Себестоимость, ₽/т")
    sav_rub_col_idx = len(headers_s1) + 1
    headers_s1.append("Экономия, ₽/т")
    sav_pct_col_idx = len(headers_s1) + 1
    headers_s1.append("Экономия, %")
    ood_col_idx = len(headers_s1) + 1
    headers_s1.append("OOD статус")

    for col_idx, header in enumerate(headers_s1, start=1):
        ws_passport.cell(row=header_row, column=col_idx, value=_safe_excel_text(header))
    _style_header_row(ws_passport, header_row, len(headers_s1))

    cost_col_letter = get_column_letter(cost_col_idx)
    first_ing_letter = get_column_letter(ing_col_indices[0][0]) if ing_col_indices else None
    last_ing_letter = get_column_letter(ing_col_indices[-1][0]) if ing_col_indices else None

    for row_offset, cand in enumerate(detail.candidates, start=header_row + 1):
        c_rank = ws_passport.cell(row=row_offset, column=1, value=cand.rank)
        c_rank.font = _BOLD_BODY_FONT
        c_rank.alignment = Alignment(horizontal="center")
        c_rank.border = _CELL_BORDER

        c_code = ws_passport.cell(
            row=row_offset, column=2, value=_safe_excel_text(cand.candidate_code)
        )
        c_code.font = _BOLD_BODY_FONT
        c_code.border = _CELL_BORDER

        # Ingredient mass shares
        for col_idx, code in ing_col_indices:
            share_val = round(float(cand.ingredient_shares.get(code, 0.0)), 4)
            cell = ws_passport.cell(row=row_offset, column=col_idx, value=share_val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            cell.number_format = "0.00"

        # LIVE EXCEL FORMULA: 100% simplex verification =SUM(...)
        if first_ing_letter is not None and last_ing_letter is not None:
            sum_formula = f"=SUM({first_ing_letter}{row_offset}:{last_ing_letter}{row_offset})"
        else:
            sum_formula = f"=SUM({cand.mass_sum_pct:.4f})"
        c_sum = ws_passport.cell(row=row_offset, column=sum_col_idx, value=sum_formula)
        c_sum.font = _BOLD_BODY_FONT
        c_sum.border = _CELL_BORDER
        c_sum.number_format = "0.00"

        # Process parameters
        for col_idx, pname in proc_col_indices:
            pval = cand.process_params.get(pname)
            cell = ws_passport.cell(
                row=row_offset,
                column=col_idx,
                value=round(float(pval), 2) if pval is not None else None,
            )
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            cell.number_format = "0.0"

        # Target predictions (y_hat, y_low, y_high) + GOST compliance
        for start_c, tname in target_col_groups:
            interval = cand.predictions.get(tname)
            comp_status = cand.compliance.get(tname, "PASS")
            vals: list[float | str | None] = [
                round(interval.y_hat, 3) if interval is not None else None,
                round(interval.y_low, 3) if interval is not None else None,
                round(interval.y_high, 3) if interval is not None else None,
                comp_status,
            ]
            for offset_c, cell_val in enumerate(vals):
                cell = ws_passport.cell(row=row_offset, column=start_c + offset_c, value=cell_val)
                cell.font = _BOLD_BODY_FONT if offset_c == 3 else _BODY_FONT
                cell.border = _CELL_BORDER
                if offset_c < 3 and cell_val is not None:
                    cell.number_format = "0.00"
                elif offset_c == 3:
                    cell.alignment = Alignment(horizontal="center")
                    cell.fill = _PASS_FILL if comp_status == "PASS" else _RISK_FILL

        # LIVE EXCEL FORMULA: Raw material cost per ton (RUB/t) referencing Sheet 3 prices
        cost_terms = [
            f"{get_column_letter(col_idx)}{row_offset}/100*{price_cell_by_code[code]}"
            for col_idx, code in ing_col_indices
            if code in price_cell_by_code
        ]
        if cost_terms:
            cost_formula = f"=({'+'.join(cost_terms)})*1000"
        else:
            cost_formula = f"={cand.cost_per_ton_rub:.2f}"
        c_cost = ws_passport.cell(row=row_offset, column=cost_col_idx, value=cost_formula)
        c_cost.font = _BOLD_BODY_FONT
        c_cost.border = _CELL_BORDER
        c_cost.number_format = "#,##0.00"

        # LIVE EXCEL FORMULAS: Savings (RUB/t and %) referencing Sheet 3 baseline cell $B$2
        if detail.baseline_cost_per_ton_rub is not None:
            sav_rub_val: str | None = f"={baseline_cost_ref}-{cost_col_letter}{row_offset}"
            sav_pct_val: str | None = (
                f"=IF({baseline_cost_ref}>0,"
                f"({baseline_cost_ref}-{cost_col_letter}{row_offset})/{baseline_cost_ref}*100,0)"
            )
        else:
            sav_rub_val = None
            sav_pct_val = None

        c_sav_rub = ws_passport.cell(row=row_offset, column=sav_rub_col_idx, value=sav_rub_val)
        c_sav_rub.font = _BODY_FONT
        c_sav_rub.border = _CELL_BORDER
        if sav_rub_val is not None:
            c_sav_rub.number_format = "#,##0.00"

        c_sav_pct = ws_passport.cell(row=row_offset, column=sav_pct_col_idx, value=sav_pct_val)
        c_sav_pct.font = _BODY_FONT
        c_sav_pct.border = _CELL_BORDER
        if sav_pct_val is not None:
            c_sav_pct.number_format = "0.00"

        c_ood = ws_passport.cell(row=row_offset, column=ood_col_idx, value=cand.ood_status)
        c_ood.font = _BOLD_BODY_FONT
        c_ood.alignment = Alignment(horizontal="center")
        c_ood.border = _CELL_BORDER
        if cand.ood_status == "IN_DOMAIN":
            c_ood.fill = _PASS_FILL
        elif cand.ood_status == "BORDERLINE":
            c_ood.fill = _RISK_FILL
        else:
            c_ood.fill = _OOD_HIGH_FILL

    ws_passport.freeze_panes = "C4"
    _autofit_columns(ws_passport)

    # =========================================================================
    # Sheet 2: 2_Бланк_лаборатории (Active Learning roundtrip template!)
    # =========================================================================
    lab_headers: list[str] = ["Candidate ID", "Rank", "Дата_испытания"]
    lab_headers.extend(f"Факт_{tname}" for tname in target_names)
    lab_headers.extend(f"Факт_{pname}" for pname in proc_names)
    lab_headers.append("Примечание")

    for col_idx, header in enumerate(lab_headers, start=1):
        ws_lab.cell(row=1, column=col_idx, value=_safe_excel_text(header))
    _style_header_row(ws_lab, 1, len(lab_headers))

    for row_idx, cand in enumerate(detail.candidates, start=2):
        col = 1
        c_cid = ws_lab.cell(row=row_idx, column=col, value=_safe_excel_text(cand.candidate_code))
        c_cid.font = _BOLD_BODY_FONT
        c_cid.border = _CELL_BORDER
        col += 1

        c_rk = ws_lab.cell(row=row_idx, column=col, value=cand.rank)
        c_rk.font = _BODY_FONT
        c_rk.alignment = Alignment(horizontal="center")
        c_rk.border = _CELL_BORDER
        col += 1

        c_dt = ws_lab.cell(row=row_idx, column=col, value=None)
        c_dt.font = _BODY_FONT
        c_dt.border = _CELL_BORDER
        c_dt.fill = _LAB_INPUT_FILL
        c_dt.number_format = "YYYY-MM-DD"
        col += 1

        # Empty target property measurement cells for lab technicians
        for _tname in target_names:
            c_prop = ws_lab.cell(row=row_idx, column=col, value=None)
            c_prop.font = _BODY_FONT
            c_prop.border = _CELL_BORDER
            c_prop.fill = _LAB_INPUT_FILL
            col += 1

        # Pre-filled editable process parameters from recommended recipe
        for pname in proc_names:
            pval = cand.process_params.get(pname)
            c_proc = ws_lab.cell(
                row=row_idx,
                column=col,
                value=round(float(pval), 2) if pval is not None else None,
            )
            c_proc.font = _BODY_FONT
            c_proc.border = _CELL_BORDER
            c_proc.number_format = "0.0"
            col += 1

        c_note = ws_lab.cell(row=row_idx, column=col, value=None)
        c_note.font = _BODY_FONT
        c_note.border = _CELL_BORDER
        c_note.fill = _LAB_INPUT_FILL

    ws_lab.freeze_panes = "C2"
    _autofit_columns(ws_lab)

    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)] + "…"


def _draw_mini_actual_vs_pred_charts(
    pdf: FPDF,
    *,
    font_family: str,
    use_unicode_ttf: bool,
    retrotest_points: dict[str, list[tuple[float, float]]],
    start_x: float,
    start_y: float,
    total_width: float,
    chart_height: float,
) -> float:
    """Draw up to 3 side-by-side vector Actual-vs-Predicted scatter charts in fpdf2."""
    props = [p for p, pts in retrotest_points.items() if len(pts) >= 2][:3]
    if not props:
        return start_y

    def txt(value: str) -> str:
        return value if use_unicode_ttf else _transliterate_ascii_extended(value)

    gap = 6.0
    n_charts = len(props)
    box_w = (total_width - gap * (n_charts - 1)) / n_charts

    for idx, prop_name in enumerate(props):
        pts = retrotest_points[prop_name]
        bx = start_x + idx * (box_w + gap)
        by = start_y

        # Outer card frame
        pdf.set_draw_color(203, 213, 225)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_line_width(0.25)
        pdf.rect(bx, by, box_w, chart_height, style="DF")

        # Title
        pdf.set_font(font_family, "B", 7.5)
        pdf.set_text_color(30, 58, 95)
        pdf.text(bx + 2.5, by + 4.5, txt(_truncate(f"Факт vs Прогноз: {prop_name}", 36)))

        pad_l, pad_r, pad_t, pad_b = 11.0, 3.5, 7.0, 6.5
        px = bx + pad_l
        py = by + pad_t
        pw = box_w - pad_l - pad_r
        ph = chart_height - pad_t - pad_b

        pdf.set_fill_color(255, 255, 255)
        pdf.set_draw_color(148, 163, 184)
        pdf.rect(px, py, pw, ph, style="DF")

        all_vals = [v for pair in pts for v in pair if math.isfinite(v)]
        if not all_vals:
            continue
        vmin = min(all_vals)
        vmax = max(all_vals)
        span = vmax - vmin
        if span <= 1e-9:
            vmin -= 1.0
            vmax += 1.0
            span = 2.0
        else:
            vmin -= 0.08 * span
            vmax += 0.08 * span
            span = vmax - vmin

        # Diagonal ideal line y = x
        pdf.set_draw_color(148, 163, 184)
        pdf.set_line_width(0.25)
        pdf.line(px, py + ph, px + pw, py)

        # Scatter points
        pdf.set_fill_color(37, 99, 235)
        pdf.set_draw_color(30, 58, 95)
        r = 0.85
        for y_true, y_hat in pts:
            if not (math.isfinite(y_true) and math.isfinite(y_hat)):
                continue
            cx = px + ((y_true - vmin) / span) * pw
            cy = py + ph - ((y_hat - vmin) / span) * ph
            cx = max(px + r, min(px + pw - r, cx))
            cy = max(py + r, min(py + ph - r, cy))
            pdf.ellipse(cx - r, cy - r, 2 * r, 2 * r, style="F")

        # Min/max tick labels
        pdf.set_font(font_family, "", 6.2)
        pdf.set_text_color(71, 85, 105)
        pdf.text(bx + 1.2, py + ph, txt(f"{vmin:.1f}"))
        pdf.text(bx + 1.2, py + 2.5, txt(f"{vmax:.1f}"))
        pdf.text(px, by + chart_height - 1.8, txt(f"Факт: {vmin:.1f}..{vmax:.1f}"))

    return start_y + chart_height + 4.0


def _draw_vector_pareto_chart(
    pdf: FPDF,
    *,
    font_family: str,
    use_unicode_ttf: bool,
    pareto_points: Sequence[ParetoPointOut],
    primary_property_name: str,
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    """Render a publication-grade 2D Pareto chart purely via native fpdf2 vector primitives."""

    def txt(value: str) -> str:
        return value if use_unicode_ttf else _transliterate_ascii_extended(value)

    # Outer container
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, width, height, style="DF")

    pad_l, pad_r, pad_t, pad_b = 24.0, 52.0, 9.0, 14.0
    px = x + pad_l
    py = y + pad_t
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    # Plot title
    pdf.set_font(font_family, "B", 9.5)
    pdf.set_text_color(30, 58, 95)
    pdf.text(
        px,
        y + 5.8,
        txt(f"Парето-фронт: {primary_property_name} против Себестоимости (₽/т)"),
    )

    # White plot canvas
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(100, 116, 139)
    pdf.set_line_width(0.35)
    pdf.rect(px, py, pw, ph, style="DF")

    if not pareto_points:
        pdf.set_font(font_family, "", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.text(px + 10.0, py + ph / 2.0, txt("Нет данных для построения Парето-фронта."))
        return

    xs = [pt.cost_per_ton_rub for pt in pareto_points]
    ys = [pt.primary_property_value for pt in pareto_points]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_span = x_max - x_min
    if x_span <= 1e-6:
        x_min -= 5000.0
        x_max += 5000.0
    else:
        x_min -= 0.12 * x_span
        x_max += 0.12 * x_span
    x_span = max(x_max - x_min, 1.0)

    y_span = y_max - y_min
    if y_span <= 1e-6:
        y_min -= 1.0
        y_max += 1.0
    else:
        y_min -= 0.14 * y_span
        y_max += 0.14 * y_span
    y_span = max(y_max - y_min, 1e-6)

    # Light gridlines + numeric tick labels (4 intervals -> 5 ticks)
    n_ticks = 4
    pdf.set_font(font_family, "", 7.2)
    for step in range(n_ticks + 1):
        frac = step / n_ticks

        # Vertical gridline (cost X)
        gx = px + frac * pw
        x_val = x_min + frac * x_span
        if 0 < step < n_ticks:
            pdf.set_draw_color(226, 232, 240)
            pdf.set_line_width(0.2)
            pdf.line(gx, py, gx, py + ph)
        pdf.set_text_color(71, 85, 105)
        pdf.text(gx - 6.0, py + ph + 4.5, txt(f"{x_val:,.0f}".replace(",", " ")))

        # Horizontal gridline (property Y)
        gy = py + ph - frac * ph
        y_val = y_min + frac * y_span
        if 0 < step < n_ticks:
            pdf.set_draw_color(226, 232, 240)
            pdf.set_line_width(0.2)
            pdf.line(px, gy, px + pw, gy)
        pdf.set_text_color(71, 85, 105)
        pdf.text(x + 2.5, gy + 1.2, txt(f"{y_val:.2f}"))

    # Axis titles
    pdf.set_font(font_family, "B", 8)
    pdf.set_text_color(30, 58, 95)
    pdf.text(px + pw / 2.0 - 20.0, y + height - 2.8, txt("Себестоимость сырья, ₽/т (ниже = лучше)"))
    pdf.text(x + 2.0, py - 1.5, txt(_truncate(primary_property_name, 22)))

    def _map_xy(cost_val: float, prop_val: float) -> tuple[float, float]:
        cx = px + ((cost_val - x_min) / x_span) * pw
        cy = py + ph - ((prop_val - y_min) / y_span) * ph
        return (
            max(px + 2.0, min(px + pw - 2.0, cx)),
            max(py + 2.0, min(py + ph - 2.0, cy)),
        )

    # Connect candidate Pareto points sorted by cost with a subtle polyline
    cand_pts = sorted(
        [pt for pt in pareto_points if not pt.is_baseline],
        key=lambda p: p.cost_per_ton_rub,
    )
    if len(cand_pts) >= 2:
        pdf.set_draw_color(147, 197, 253)
        pdf.set_line_width(0.35)
        for p1, p2 in zip(cand_pts, cand_pts[1:], strict=False):
            x1, y1 = _map_xy(p1.cost_per_ton_rub, p1.primary_property_value)
            x2, y2 = _map_xy(p2.cost_per_ton_rub, p2.primary_property_value)
            pdf.line(x1, y1, x2, y2)

    # Draw markers & labels
    ood_colors: dict[str, tuple[int, int, int]] = {
        "IN_DOMAIN": (22, 163, 74),  # emerald-600
        "BORDERLINE": (217, 119, 6),  # amber-600
        "OOD_HIGH_RISK": (220, 38, 38),  # red-600
    }

    rank_counter = 0
    for pt in pareto_points:
        cx, cy = _map_xy(pt.cost_per_ton_rub, pt.primary_property_value)
        if pt.is_baseline:
            # Distinct dark slate square marker for Baseline
            half = 2.1
            pdf.set_fill_color(30, 41, 59)
            pdf.set_draw_color(15, 23, 42)
            pdf.set_line_width(0.4)
            pdf.rect(cx - half, cy - half, half * 2, half * 2, style="DF")
            pdf.set_font(font_family, "B", 7.2)
            pdf.set_text_color(15, 23, 42)
            label_x = cx - 10.0 if cx > px + pw - 18.0 else cx + 2.8
            pdf.text(label_x, cy - 1.0, txt("База"))
        else:
            rank_counter += 1
            r_c, g_c, b_c = ood_colors.get(pt.ood_status, (37, 99, 235))
            radius = 1.8
            pdf.set_fill_color(r_c, g_c, b_c)
            pdf.set_draw_color(255, 255, 255)
            pdf.set_line_width(0.3)
            pdf.ellipse(cx - radius, cy - radius, radius * 2, radius * 2, style="DF")

            pdf.set_font(font_family, "B", 6.8)
            pdf.set_text_color(30, 41, 59)
            short_lbl = f"#{rank_counter}"
            lx = cx - 6.0 if cx > px + pw - 10.0 else cx + 2.2
            ly = cy + 3.0 if cy < py + 5.0 else cy - 1.2
            pdf.text(lx, ly, txt(short_lbl))

    # Legend box on the right margin
    leg_x = px + pw + 3.5
    leg_y = py + 2.0
    leg_w = pad_r - 6.5
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_line_width(0.25)
    pdf.rect(leg_x, leg_y, leg_w, 34.0, style="DF")

    pdf.set_font(font_family, "B", 7.5)
    pdf.set_text_color(30, 58, 95)
    pdf.text(leg_x + 2.5, leg_y + 5.0, txt("Легенда"))

    legend_items: list[tuple[str, tuple[int, int, int], bool]] = [
        ("Базовая рецептура", (30, 41, 59), True),
        ("IN_DOMAIN", (22, 163, 74), False),
        ("BORDERLINE", (217, 119, 6), False),
        ("OOD_HIGH_RISK", (220, 38, 38), False),
    ]
    pdf.set_font(font_family, "", 7.0)
    for idx, (label, (r_c, g_c, b_c), is_square) in enumerate(legend_items):
        iy = leg_y + 10.5 + idx * 6.0
        pdf.set_fill_color(r_c, g_c, b_c)
        pdf.set_draw_color(r_c, g_c, b_c)
        if is_square:
            pdf.rect(leg_x + 3.0, iy - 2.3, 2.8, 2.8, style="F")
        else:
            pdf.ellipse(leg_x + 3.0, iy - 2.3, 2.8, 2.8, style="F")
        pdf.set_text_color(31, 41, 55)
        pdf.text(leg_x + 7.5, iy, txt(label))


def build_passport_pdf(
    *,
    project_name: str,
    vertical: str,
    detail: OptimizationRunDetailOut,
    ingredients: Sequence[PassportIngredientSpec],
    targets: Sequence[PassportTargetSpec],
    retrotest_points: dict[str, list[tuple[float, float]]] | None = None,
) -> bytes:
    """Generate an air-gapped landscape A4 Candidate Passport PDF with Cyrillic TTF & vector art."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=10)
    pdf.set_margins(left=10, top=10, right=10)

    font_pair: tuple[Path, Path | None] | None = _discover_local_unicode_font()
    use_unicode_ttf = font_pair is not None
    if font_pair is not None:
        reg_path, bold_path = font_pair
        font_family = "FormSynthPassport"
        pdf.add_font(font_family, "", str(reg_path))
        pdf.add_font(font_family, "B", str(bold_path or reg_path))
    else:
        font_family = "Helvetica"

    def txt(value: str) -> str:
        return value if use_unicode_ttf else _transliterate_ascii_extended(value)

    ing_codes, proc_names, target_names = _resolve_ordered_columns(detail, ingredients, targets)
    vertical_display = _VERTICAL_LABELS.get(vertical, vertical)
    usable_w = 277.0  # 297 - 20mm margins

    pdf.add_page()

    # =========================================================================
    # Block 1: Титульная шапка
    # =========================================================================
    pdf.set_fill_color(30, 58, 95)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 14)
    pdf.cell(
        usable_w,
        10,
        txt(f"  ФормСинтез — Паспорт кандидатов (Итерация №{detail.iteration_number})"),
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    pdf.set_font(font_family, "", 9)
    pdf.set_text_color(31, 41, 55)
    baseline_str = (
        f"{detail.baseline_cost_per_ton_rub:,.0f} ₽/т".replace(",", " ")
        if detail.baseline_cost_per_ton_rub is not None
        else "не задана"
    )
    header_lines = [
        f"Проект: {project_name}   |   Вертикаль: {vertical_display}",
        (
            f"ID запуска: {detail.id}   |   Дата (UTC): "
            f"{detail.created_at.strftime('%Y-%m-%d %H:%M')}   |   "
            f"Бэкенд: {detail.compute_backend}"
        ),
        (
            f"Версия модели: {detail.model_version or '-'}   |   "
            f"Исторических замесов в обучении: {detail.n_training_samples}   |   "
            f"Базовая себестоимость: {baseline_str}   |   "
            f"MAPIE: {(1.0 - detail.alpha) * 100.0:.0f}%"
        ),
    ]
    for line in header_lines:
        pdf.cell(usable_w, 5.2, txt(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2.5)

    # =========================================================================
    # Block 2: Блок доверия (итоги слепого ретро-теста)
    # =========================================================================
    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt("1. Блок доверия — итоги слепого ретро-теста (Модель vs Ridge)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    if detail.retrotest_metrics:
        m_widths = [82.0, 26.0, 26.0, 28.0, 28.0, 28.0, 34.0, 25.0]
        m_headers = [
            "Целевое свойство",
            "R2 мод.",
            "R2 Ridge",
            "MAE мод.",
            "MAE Ridge",
            "RMSE",
            "PICP 90%",
            "N",
        ]
        pdf.set_fill_color(30, 58, 95)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 8.5)
        for w, h in zip(m_widths, m_headers, strict=True):
            pdf.cell(w, 6.2, txt(h), border=1, align="C", fill=True)
        pdf.ln()

        pdf.set_text_color(17, 24, 39)
        pdf.set_font(font_family, "", 8.5)
        for m in detail.retrotest_metrics:
            vals = [
                _truncate(m.property_name, 40),
                f"{m.r2:.3f}",
                f"{m.baseline_r2:.3f}",
                f"{m.mae:.3f}",
                f"{m.baseline_mae:.3f}",
                f"{m.rmse:.3f}",
                f"{m.picp * 100.0:.1f}%",
                str(m.n_evaluated),
            ]
            aligns = ["L", "R", "R", "R", "R", "R", "R", "R"]
            for w, v, al in zip(m_widths, vals, aligns, strict=True):
                pdf.cell(w, 5.8, txt(v), border=1, align=al)
            pdf.ln()

        # Vector mini-charts "Факт против Прогноза" if retrotest predictions are present
        if retrotest_points:
            mini_chart_h = 34.0
            if pdf.get_y() + 2.5 + mini_chart_h > pdf.h - pdf.b_margin:
                pdf.add_page()
            next_y = _draw_mini_actual_vs_pred_charts(
                pdf,
                font_family=font_family,
                use_unicode_ttf=use_unicode_ttf,
                retrotest_points=retrotest_points,
                start_x=10.0,
                start_y=pdf.get_y() + 2.5,
                total_width=usable_w,
                chart_height=mini_chart_h,
            )
            pdf.set_y(next_y)
        else:
            pdf.ln(3)
    else:
        pdf.set_font(font_family, "", 8.5)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(
            usable_w,
            5.5,
            txt("Слепой ретро-тест не привязан. Рекомендуется выполнить ретро-тест перед замесом."),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(2)

    # =========================================================================
    # Block 3: Сводная таблица топ-кандидатов
    # =========================================================================
    if pdf.get_y() > 145:
        pdf.add_page()

    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt(
            f"2. Рекомендованные рецептуры (топ-{len(detail.candidates)}): "
            "состав (% масс., сумма = 100,00%), режимы и экономика"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Table 3A: Composition, process params, cost & savings
    fixed_left = [10.0, 25.0]  # Rank, Candidate ID
    fixed_right = [16.0, 24.0, 28.0]  # Сумма %, Себест., Экономия
    n_dyn = max(1, len(ing_codes) + len(proc_names))
    dyn_w = (usable_w - sum(fixed_left) - sum(fixed_right)) / n_dyn
    t3a_widths = fixed_left + [dyn_w] * (len(ing_codes) + len(proc_names)) + fixed_right
    t3a_headers = (
        ["#", "Candidate ID"]
        + [_truncate(c, 11) for c in ing_codes]
        + [_truncate(p, 11) for p in proc_names]
        + ["Сумма %", "Себест. ₽/т", "Экономия"]
    )

    def _draw_t3a_header() -> None:
        pdf.set_fill_color(30, 58, 95)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 7.2)
        for w, h in zip(t3a_widths, t3a_headers, strict=True):
            pdf.cell(w, 6.2, txt(h), border=1, align="C", fill=True)
        pdf.ln()
        pdf.set_text_color(17, 24, 39)
        pdf.set_font(font_family, "", 7.3)

    _draw_t3a_header()
    for cand in detail.candidates:
        if pdf.get_y() > 188:
            pdf.add_page()
            _draw_t3a_header()
        sav_txt = (
            f"{cand.savings_rub_per_ton:+,.0f} ({cand.savings_pct:+.1f}%)".replace(",", " ")
            if cand.savings_rub_per_ton is not None and cand.savings_pct is not None
            else "—"
        )
        row_cells = (
            [str(cand.rank), cand.candidate_code]
            + [f"{cand.ingredient_shares.get(c, 0.0):.2f}" for c in ing_codes]
            + [
                f"{cand.process_params[p]:.1f}" if p in cand.process_params else "—"
                for p in proc_names
            ]
            + [
                f"{cand.mass_sum_pct:.2f}%",
                f"{cand.cost_per_ton_rub:,.0f}".replace(",", " "),
                sav_txt,
            ]
        )
        row_aligns = (
            ["C", "L"] + ["R"] * (len(ing_codes) + len(proc_names)) + ["R", "R", "R"]
        )
        for w, val, al in zip(t3a_widths, row_cells, row_aligns, strict=True):
            pdf.cell(w, 5.6, txt(val), border=1, align=al)
        pdf.ln()

    pdf.ln(3)

    # Table 3B: MAPIE predictions, GOST compliance (PASS/RISK) & OOD status
    if pdf.get_y() > 155:
        pdf.add_page()

    conf_pct = int(round((1.0 - detail.alpha) * 100.0))
    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt(
            f"3. Прогнозы свойств (MAPIE {conf_pct}% интервал), соответствие ГОСТ/ТУ и OOD-контроль"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    n_props = max(1, len(target_names))
    t3b_fixed_l = [10.0, 26.0]
    t3b_fixed_r = [30.0, 18.0]  # OOD status, OOD dist
    prop_col_w = (usable_w - sum(t3b_fixed_l) - sum(t3b_fixed_r)) / n_props
    t3b_widths = t3b_fixed_l + [prop_col_w] * len(target_names) + t3b_fixed_r
    t3b_headers = (
        ["#", "Candidate ID"]
        + [_truncate(t, 28) for t in target_names]
        + ["OOD статус", "OOD dist"]
    )

    def _draw_t3b_header() -> None:
        pdf.set_fill_color(30, 58, 95)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 7.4)
        for w, h in zip(t3b_widths, t3b_headers, strict=True):
            pdf.cell(w, 6.2, txt(h), border=1, align="C", fill=True)
        pdf.ln()
        pdf.set_text_color(17, 24, 39)
        pdf.set_font(font_family, "", 7.3)

    _draw_t3b_header()
    for cand in detail.candidates:
        if pdf.get_y() > 188:
            pdf.add_page()
            _draw_t3b_header()
        prop_cells: list[str] = []
        for tname in target_names:
            iv = cand.predictions.get(tname)
            st = cand.compliance.get(tname, "PASS")
            if iv is not None:
                prop_cells.append(f"{iv.y_hat:.2f} [{iv.y_low:.2f}; {iv.y_high:.2f}] ({st})")
            else:
                prop_cells.append("—")

        cells_3b = (
            [str(cand.rank), cand.candidate_code]
            + prop_cells
            + [cand.ood_status, f"{cand.ood_distance:.3f}"]
        )
        aligns_3b = ["C", "L"] + ["C"] * len(target_names) + ["C", "R"]
        for w, val, al in zip(t3b_widths, cells_3b, aligns_3b, strict=True):
            pdf.cell(w, 5.6, txt(val), border=1, align=al)
        pdf.ln()

    # =========================================================================
    # Block 4: Векторный график Парето-фронта
    # =========================================================================
    if pdf.get_y() > 110:
        pdf.add_page()
    else:
        pdf.ln(4)

    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt("4. График Парето-фронта (ключевое свойство против себестоимости)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    chart_y = pdf.get_y() + 1.0
    chart_h = 74.0
    primary_prop = (
        detail.primary_property_name
        or (target_names[0] if target_names else "Ключевое свойство")
    )
    _draw_vector_pareto_chart(
        pdf,
        font_family=font_family,
        use_unicode_ttf=use_unicode_ttf,
        pareto_points=detail.pareto_points,
        primary_property_name=primary_prop,
        x=10.0,
        y=chart_y,
        width=usable_w,
        height=chart_h,
    )
    pdf.set_y(chart_y + chart_h + 4.0)

    # =========================================================================
    # Block 5: Предупреждения технологу
    # =========================================================================
    if pdf.get_y() > 175:
        pdf.add_page()

    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt("5. Предупреждения технологу и рекомендации по контролю замеса"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_font(font_family, "", 8.5)
    pdf.set_text_color(31, 41, 55)
    if detail.warnings:
        for warn in detail.warnings:
            pdf.multi_cell(
                usable_w,
                5.0,
                txt(f"• {warn}"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
    else:
        pdf.cell(
            usable_w,
            5.5,
            txt(
                "Критических предупреждений не выявлено. "
                "Рекомендуется стандартный входной контроль сырья."
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    return bytes(pdf.output())


def build_batch_sheet_xlsx(
    *,
    project_name: str,
    vertical: str,
    iteration_number: int,
    candidate: OptimizationCandidateOut,
    ingredients: Sequence[PassportIngredientSpec],
    targets: Sequence[PassportTargetSpec],
    batch_mass_g: float = 1000.0,
) -> bytes:
    """Build a printable single-candidate Lab Batch Sheet XLSX with live gram/kg formulas."""
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Карта_варки"

    ing_by_code = {ing.canonical_code: ing for ing in ingredients}
    target_by_name = {t.property_name: t for t in targets}

    ws.cell(
        row=1,
        column=1,
        value=_safe_excel_text(
            f"ФормСинтез — Карта лабораторной варки ({candidate.candidate_code})"
        ),
    ).font = _TITLE_FONT

    meta_items: list[tuple[str, str | int | float, str | None]] = [
        ("Проект", _safe_excel_text(project_name), None),
        ("Отрасль", _safe_excel_text(_VERTICAL_LABELS.get(vertical, vertical)), None),
        ("Кандидат / Итерация", f"{candidate.candidate_code} (итерация #{iteration_number})", None),
        ("Целевая масса навески, г", round(float(batch_mass_g), 2), "#,##0.00"),
        ("Себестоимость рецептуры, ₽/т", round(float(candidate.cost_per_ton_rub), 2), "#,##0.00"),
    ]
    for row_idx, (label, value, fmt) in enumerate(meta_items, start=2):
        c_lbl = ws.cell(row=row_idx, column=1, value=label)
        c_val = ws.cell(row=row_idx, column=2, value=value)
        c_lbl.fill = _SUBHEADER_FILL
        c_lbl.font = _SECTION_FONT
        c_val.font = _BOLD_BODY_FONT if row_idx == 5 else _BODY_FONT
        c_lbl.border = _CELL_BORDER
        c_val.border = _CELL_BORDER
        if fmt is not None:
            c_val.number_format = fmt
    # Exact cell $B$5 holds batch_mass_g for live Excel formulas
    mass_cell_ref = "$B$5"

    # Section 1: Weigh-out recipe table
    comp_title_row = 8
    ws.cell(
        row=comp_title_row,
        column=1,
        value="1. Ведомость взвешивания компонентов",
    ).font = _SECTION_FONT

    comp_hdr_row = comp_title_row + 1
    comp_headers = [
        "Код сырья",
        "Наименование компонента",
        "Доля, %",
        "Навеска, г",
        "Навеска, кг",
        "Факт навески, г",
        "Партия / примечание",
    ]
    for col_idx, text_h in enumerate(comp_headers, start=1):
        ws.cell(row=comp_hdr_row, column=col_idx, value=text_h)
    _style_header_row(ws, comp_hdr_row, len(comp_headers))

    sorted_shares = sorted(
        (
            (code, float(val))
            for code, val in candidate.ingredient_shares.items()
            if float(val) > 1e-6
        ),
        key=lambda item: -item[1],
    )
    first_data_row = comp_hdr_row + 1
    cur_row = first_data_row
    for code, share_pct in sorted_shares:
        spec = ing_by_code.get(code)
        ws.cell(row=cur_row, column=1, value=_safe_excel_text(code)).font = _BOLD_BODY_FONT
        ws.cell(
            row=cur_row,
            column=2,
            value=_safe_excel_text(spec.canonical_name if spec is not None else code),
        ).font = _BODY_FONT

        c_pct = ws.cell(row=cur_row, column=3, value=round(share_pct, 4))
        c_pct.number_format = "0.00"
        c_pct.font = _BODY_FONT

        c_g = ws.cell(row=cur_row, column=4, value=f"=C{cur_row}/100*{mass_cell_ref}")
        c_g.number_format = "#,##0.00"
        c_g.font = _BOLD_BODY_FONT

        c_kg = ws.cell(row=cur_row, column=5, value=f"=D{cur_row}/1000")
        c_kg.number_format = "0.0000"
        c_kg.font = _BODY_FONT

        c_act = ws.cell(row=cur_row, column=6, value=None)
        c_act.fill = _LAB_INPUT_FILL
        c_act.number_format = "#,##0.00"
        c_note = ws.cell(row=cur_row, column=7, value=None)
        c_note.fill = _LAB_INPUT_FILL

        for col_idx in range(1, len(comp_headers) + 1):
            ws.cell(row=cur_row, column=col_idx).border = _CELL_BORDER
        cur_row += 1

    last_data_row = max(first_data_row, cur_row - 1)
    ws.cell(row=cur_row, column=1, value="ИТОГО").font = _BOLD_BODY_FONT
    ws.cell(row=cur_row, column=2, value="Контроль баланса масс").font = _BOLD_BODY_FONT
    c_sum_pct = ws.cell(row=cur_row, column=3, value=f"=SUM(C{first_data_row}:C{last_data_row})")
    c_sum_pct.number_format = "0.00"
    c_sum_pct.font = _BOLD_BODY_FONT
    c_sum_g = ws.cell(row=cur_row, column=4, value=f"=SUM(D{first_data_row}:D{last_data_row})")
    c_sum_g.number_format = "#,##0.00"
    c_sum_g.font = _BOLD_BODY_FONT
    c_sum_kg = ws.cell(row=cur_row, column=5, value=f"=SUM(E{first_data_row}:E{last_data_row})")
    c_sum_kg.number_format = "0.0000"
    c_sum_kg.font = _BOLD_BODY_FONT
    c_sum_act = ws.cell(row=cur_row, column=6, value=f"=SUM(F{first_data_row}:F{last_data_row})")
    c_sum_act.number_format = "#,##0.00"
    c_sum_act.font = _BOLD_BODY_FONT
    for col_idx in range(1, len(comp_headers) + 1):
        cell = ws.cell(row=cur_row, column=col_idx)
        cell.fill = _SUBHEADER_FILL
        cell.border = _CELL_BORDER

    # Section 2: Process parameters (if present)
    cur_row += 2
    if candidate.process_params:
        ws.cell(
            row=cur_row,
            column=1,
            value="2. Рекомендуемые технологические параметры",
        ).font = _SECTION_FONT
        cur_row += 1
        p_headers = ["Параметр режима", "Задание", "Факт при варке", "Примечание"]
        for col_idx, text_h in enumerate(p_headers, start=1):
            ws.cell(row=cur_row, column=col_idx, value=text_h)
        _style_header_row(ws, cur_row, len(p_headers))
        cur_row += 1
        for p_name, p_val in sorted(candidate.process_params.items()):
            ws.cell(row=cur_row, column=1, value=_safe_excel_text(p_name)).font = _BODY_FONT
            c_pv = ws.cell(row=cur_row, column=2, value=round(float(p_val), 2))
            c_pv.number_format = "0.00"
            c_pv.font = _BOLD_BODY_FONT
            c_pa = ws.cell(row=cur_row, column=3, value=None)
            c_pa.fill = _LAB_INPUT_FILL
            c_pn = ws.cell(row=cur_row, column=4, value=None)
            c_pn.fill = _LAB_INPUT_FILL
            for col_idx in range(1, len(p_headers) + 1):
                ws.cell(row=cur_row, column=col_idx).border = _CELL_BORDER
            cur_row += 1
        cur_row += 1

    # Section 3: Target tolerances and lab verification
    sec_num = 3 if candidate.process_params else 2
    ws.cell(
        row=cur_row,
        column=1,
        value=f"{sec_num}. Целевые допуски ГОСТ/ТУ и контроль качества",
    ).font = _SECTION_FONT
    cur_row += 1
    t_headers = [
        "Показатель",
        "Допуск ГОСТ/ТУ",
        "Прогноз",
        "Интервал 90%",
        "Статус модели",
        "Факт испытания",
    ]
    for col_idx, text_h in enumerate(t_headers, start=1):
        ws.cell(row=cur_row, column=col_idx, value=text_h)
    _style_header_row(ws, cur_row, len(t_headers))
    cur_row += 1

    for prop_name, iv in candidate.predictions.items():
        tspec = target_by_name.get(prop_name)
        unit_str = f" {tspec.unit}" if (tspec and tspec.unit) else ""
        if tspec and tspec.min_limit is not None and tspec.max_limit is not None:
            lim_str = f"{tspec.min_limit:g} – {tspec.max_limit:g}{unit_str}"
        elif tspec and tspec.min_limit is not None:
            lim_str = f">= {tspec.min_limit:g}{unit_str}"
        elif tspec and tspec.max_limit is not None:
            lim_str = f"<= {tspec.max_limit:g}{unit_str}"
        else:
            lim_str = "—"
        comp_st = candidate.compliance.get(prop_name, "PASS")
        ws.cell(row=cur_row, column=1, value=_safe_excel_text(prop_name)).font = _BODY_FONT
        ws.cell(row=cur_row, column=2, value=_safe_excel_text(lim_str)).font = _BODY_FONT
        c_hat = ws.cell(row=cur_row, column=3, value=round(float(iv.y_hat), 3))
        c_hat.number_format = "0.00"
        c_hat.font = _BOLD_BODY_FONT
        ws.cell(
            row=cur_row,
            column=4,
            value=f"[{iv.y_low:.2f}; {iv.y_high:.2f}]",
        ).font = _BODY_FONT
        c_st = ws.cell(
            row=cur_row,
            column=5,
            value="В допуске" if comp_st == "PASS" else "Риск отклонения",
        )
        c_st.fill = _PASS_FILL if comp_st == "PASS" else _RISK_FILL
        c_st.font = _BODY_FONT
        c_fact = ws.cell(row=cur_row, column=6, value=None)
        c_fact.fill = _LAB_INPUT_FILL
        for col_idx in range(1, len(t_headers) + 1):
            ws.cell(row=cur_row, column=col_idx).border = _CELL_BORDER
        cur_row += 1

    ws.page_setup.orientation = ws.ORIENTATION_PORTRAIT
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    _autofit_columns(ws, min_width=13, max_width=38)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_doe_logbook_xlsx(
    *,
    project_name: str,
    doe_response: DoeResponse,
    ingredients: Sequence[PassportIngredientSpec],
    process_param_names: Sequence[str],
    targets: Sequence[PassportTargetSpec],
) -> bytes:
    """Build an ETL-compatible Cold-Start DoE laboratory logbook XLSX.

    Sheet 1 (`Журнал_варок`) places clean machine-readable headers on row 1 (index 0) so the
    completed workbook can be uploaded directly back into ``POST /etl/upload`` without manual
    reformatting. Optional Sheet 2 (`Допуски_ГОСТ_ТУ`) carries GOST/TU limits and is
    auto-recognized as a target specification sheet by ``parse_excel``.
    """
    wb = Workbook()
    wb.properties.title = _safe_excel_text(f"ФормСинтез — План DoE ({project_name})")

    ws_log = wb.active
    assert ws_log is not None
    ws_log.title = "Журнал_варок"

    ing_codes: list[str] = [ing.canonical_code for ing in ingredients]
    seen_codes = set(ing_codes)
    for exp in doe_response.experiments:
        for code in sorted(exp.ingredient_shares.keys()):
            if code not in seen_codes:
                ing_codes.append(code)
                seen_codes.add(code)

    ordered_proc_names: list[str] = list(dict.fromkeys(process_param_names))
    seen_proc = set(ordered_proc_names)
    for exp in doe_response.experiments:
        for pname in sorted(exp.process_params.keys()):
            if pname not in seen_proc:
                ordered_proc_names.append(pname)
                seen_proc.add(pname)

    non_cost_targets: list[PassportTargetSpec] = [t for t in targets if not t.is_cost_target]

    headers: list[str] = ["Код замеса", "Дата"]
    headers.extend(ing_codes)
    headers.extend(ordered_proc_names)
    headers.extend(t.property_name for t in non_cost_targets)
    headers.append("Примечание")

    for col_idx, header in enumerate(headers, start=1):
        ws_log.cell(row=1, column=col_idx, value=_safe_excel_text(header))
    _style_header_row(ws_log, 1, len(headers))

    for row_idx, exp in enumerate(doe_response.experiments, start=2):
        col = 1
        c_code = ws_log.cell(row=row_idx, column=col, value=_safe_excel_text(exp.experiment_code))
        c_code.font = _BOLD_BODY_FONT
        c_code.border = _CELL_BORDER
        col += 1

        c_date = ws_log.cell(row=row_idx, column=col, value=None)
        c_date.font = _BODY_FONT
        c_date.border = _CELL_BORDER
        c_date.fill = _LAB_INPUT_FILL
        c_date.number_format = "YYYY-MM-DD"
        col += 1

        for code in ing_codes:
            share_val = round(float(exp.ingredient_shares.get(code, 0.0)), 4)
            c_ing = ws_log.cell(row=row_idx, column=col, value=share_val)
            c_ing.font = _BODY_FONT
            c_ing.border = _CELL_BORDER
            c_ing.number_format = "0.0000"
            col += 1

        for pname in ordered_proc_names:
            pval = exp.process_params.get(pname)
            c_proc = ws_log.cell(
                row=row_idx,
                column=col,
                value=round(float(pval), 4) if pval is not None else None,
            )
            c_proc.font = _BODY_FONT
            c_proc.border = _CELL_BORDER
            c_proc.number_format = "0.00"
            col += 1

        for _target in non_cost_targets:
            c_tgt = ws_log.cell(row=row_idx, column=col, value=None)
            c_tgt.font = _BODY_FONT
            c_tgt.border = _CELL_BORDER
            c_tgt.fill = _LAB_INPUT_FILL
            col += 1

        c_note = ws_log.cell(row=row_idx, column=col, value=None)
        c_note.font = _BODY_FONT
        c_note.border = _CELL_BORDER
        c_note.fill = _LAB_INPUT_FILL

    ws_log.freeze_panes = "C2"
    _autofit_columns(ws_log, min_width=12, max_width=34)

    if targets:
        ws_specs = wb.create_sheet(title="Допуски_ГОСТ_ТУ")
        spec_headers = [
            "Параметр",
            "Единица",
            "Мин_допуск",
            "Макс_допуск",
            "Цель_оптимизации",
        ]
        for col_idx, header in enumerate(spec_headers, start=1):
            ws_specs.cell(row=1, column=col_idx, value=header)
        _style_header_row(ws_specs, 1, len(spec_headers))

        for row_idx, tspec in enumerate(targets, start=2):
            row_values: list[str | float | None] = [
                _safe_excel_text(tspec.property_name),
                _safe_excel_text(tspec.unit) if tspec.unit else None,
                float(tspec.min_limit) if tspec.min_limit is not None else None,
                float(tspec.max_limit) if tspec.max_limit is not None else None,
                tspec.direction,
            ]
            for col_idx, val in enumerate(row_values, start=1):
                cell = ws_specs.cell(row=row_idx, column=col_idx, value=val)
                cell.font = _BODY_FONT
                cell.border = _CELL_BORDER
                if col_idx in (3, 4) and val is not None:
                    cell.number_format = "0.00"
        _autofit_columns(ws_specs, min_width=14, max_width=36)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
