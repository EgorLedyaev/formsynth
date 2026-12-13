"""Air-gapped Molecular Design report export (Cyrillic fpdf2 PDF + 2-sheet openpyxl XLSX)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.api.schemas import (
    MolecularCandidateOut,
    MolecularDesignRunDetailOut,
    RetrosynthesisNode,
)
from app.api.v1.passport_export import (
    _VERTICAL_LABELS,
    _transliterate_ascii_extended,
)
from app.api.v1.retrotest_export import _discover_local_unicode_font, _safe_excel_text

MOLECULAR_XLSX_SHEETS: tuple[str, str] = (
    "1_Кандидаты_молекулы",
    "2_Маршруты_синтеза",
)

_HEADER_FILL = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
_PASS_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
_RISK_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_ALERT_FILL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

_HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1E3A5F")
_SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1E3A5F")
_BODY_FONT = Font(name="Calibri", size=10, color="111827")
_BOLD_BODY_FONT = Font(name="Calibri", size=10, bold=True, color="111827")
_THIN_SIDE = Side(style="thin", color="CBD5E1")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)] + "…"


def _style_header_row(ws: Worksheet, row_idx: int, col_count: int) -> None:
    for col_idx in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER
    ws.row_dimensions[row_idx].height = 26


def _autofit_columns(ws: Worksheet, *, min_width: int = 11, max_width: int = 44) -> None:
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        best = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            text = str(val)
            best = max(best, min(max_width, len(text) + 3))
        ws.column_dimensions[col_letter].width = best


def _summarize_route_tree(node: RetrosynthesisNode | None) -> str:
    """Flatten a RetrosynthesisNode tree into a concise human-readable summary."""
    if node is None:
        return "Маршрут не построен"
    if node.in_stock and not node.children:
        label = node.building_block_name or node.smiles
        return f"В наличии на складе: {label}"

    steps: list[str] = []

    def _walk(cur: RetrosynthesisNode) -> None:
        if cur.children:
            rxn = cur.reaction_name or "Дисконнекция"
            child_labels = [
                f"{ch.building_block_name} ({ch.smiles})" if ch.building_block_name else ch.smiles
                for ch in cur.children
            ]
            steps.append(f"[Шаг {cur.depth + 1}: {rxn}] -> " + " + ".join(child_labels))
            for ch in cur.children:
                _walk(ch)

    _walk(node)
    return " | ".join(steps) if steps else "Прямое наличие / 0 шагов"


def _format_logs_cell(cand: MolecularCandidateOut) -> str:
    iv = cand.predicted_properties.get("logS")
    if iv is None:
        return "—"
    return f"{iv.y_hat:.2f} [{iv.y_low:.2f}; {iv.y_high:.2f}]"


def build_molecular_report_xlsx(
    *,
    project_name: str,
    vertical: str,
    detail: MolecularDesignRunDetailOut,
) -> bytes:
    """Build a 2-sheet air-gapped XLSX workbook for Molecular Design Engine results."""
    sheet1_name, sheet2_name = MOLECULAR_XLSX_SHEETS
    wb = Workbook()

    ws_cands = wb.active
    assert ws_cands is not None
    ws_cands.title = sheet1_name
    ws_routes = wb.create_sheet(title=sheet2_name)

    vertical_display = _VERTICAL_LABELS.get(vertical, vertical)
    esol_r2_str = f"{detail.esol_cv_r2:.3f}" if detail.esol_cv_r2 is not None else "—"

    # =========================================================================
    # Sheet 1: 1_Кандидаты_молекулы
    # =========================================================================
    ws_cands.cell(
        row=1,
        column=1,
        value="ФормСинтез — Отчёт молекулярного дизайна (Core 2)",
    ).font = _TITLE_FONT
    ws_cands.cell(
        row=2,
        column=1,
        value=(
            f"Проект: {project_name} | Вертикаль: {vertical_display} | "
            f"ID запуска: {detail.id} | Модель: {detail.model_version or '—'} | "
            f"Бэкенд: {detail.compute_backend} | ESOL CV R²: {esol_r2_str} | "
            f"Дата (UTC): {detail.created_at.strftime('%Y-%m-%d %H:%M')}"
        ),
    ).font = _BODY_FONT
    ws_cands.cell(
        row=3,
        column=1,
        value=(
            f"Исходные SMILES: {', '.join(detail.seed_smiles)} | "
            f"Кандидатов: {detail.candidate_count} (ретросинтез решён: {detail.solved_count}) | "
            f"Окно Tanimoto: [{detail.min_tanimoto:.2f}; {detail.max_tanimoto:.2f}] | "
            f"Макс. SA: {detail.max_sa_score:.1f} | "
            f"PAINS: {'Да' if detail.apply_pains_filter else 'Нет'} | "
            f"Brenk: {'Да' if detail.apply_brenk_filter else 'Нет'}"
        ),
    ).font = _BODY_FONT

    header_row = 5
    headers_s1 = [
        "Rank",
        "Код кандидата",
        "Canonical SMILES",
        "InChIKey",
        "MW (Da)",
        "LogP",
        "TPSA (Å²)",
        "HBD",
        "HBA",
        "RotBonds",
        "QED",
        "SA Score",
        "logS (Прогноз)",
        "logS [Нижн.]",
        "logS [Верхн.]",
        "PAINS алерты",
        "Brenk алерты",
        "Tanimoto к базе",
        "Макс. Tanimoto (искл.)",
        "Новизна",
        "Ретросинтез решён",
        "Шагов синтеза",
        "Композитный балл",
    ]
    for col_idx, header in enumerate(headers_s1, start=1):
        ws_cands.cell(row=header_row, column=col_idx, value=header)
    _style_header_row(ws_cands, header_row, len(headers_s1))

    for row_idx, cand in enumerate(detail.candidates, start=header_row + 1):
        desc = cand.descriptors
        logs_iv = cand.predicted_properties.get("logS")
        pains_str = ", ".join(cand.pains_alerts) if cand.pains_alerts else "Нет (0)"
        brenk_str = ", ".join(cand.brenk_alerts) if cand.brenk_alerts else "Нет (0)"

        row_values: list[str | int | float | None] = [
            cand.rank,
            _safe_excel_text(cand.candidate_code),
            _safe_excel_text(cand.canonical_smiles),
            _safe_excel_text(cand.inchikey),
            round(desc.mw, 2) if desc is not None else None,
            round(desc.logp, 3) if desc is not None else None,
            round(desc.tpsa, 2) if desc is not None else None,
            desc.hbd if desc is not None else None,
            desc.hba if desc is not None else None,
            desc.rotatable_bonds if desc is not None else None,
            round(desc.qed, 3) if desc is not None else None,
            round(desc.sa_score, 2) if desc is not None else None,
            round(logs_iv.y_hat, 3) if logs_iv is not None else None,
            round(logs_iv.y_low, 3) if logs_iv is not None else None,
            round(logs_iv.y_high, 3) if logs_iv is not None else None,
            _safe_excel_text(pains_str),
            _safe_excel_text(brenk_str),
            round(cand.tanimoto_to_seed, 4) if cand.tanimoto_to_seed is not None else None,
            (
                round(cand.max_tanimoto_excluded, 4)
                if cand.max_tanimoto_excluded is not None
                else None
            ),
            "Да" if cand.novelty_passed else "Нет",
            "Да" if cand.is_solved else "Нет",
            cand.synthesis_steps,
            round(cand.composite_score, 4),
        ]
        fmts: list[str | None] = [
            "0",
            None,
            None,
            None,
            "0.00",
            "0.00",
            "0.00",
            "0",
            "0",
            "0",
            "0.000",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            None,
            None,
            "0.000",
            "0.000",
            None,
            None,
            "0",
            "0.000",
        ]
        for col_idx, (val, fmt) in enumerate(zip(row_values, fmts, strict=True), start=1):
            cell = ws_cands.cell(row=row_idx, column=col_idx, value=val)
            cell.font = _BOLD_BODY_FONT if col_idx in (1, 2) else _BODY_FONT
            cell.border = _CELL_BORDER
            if fmt is not None and val is not None:
                cell.number_format = fmt
            if col_idx == 1:
                cell.alignment = Alignment(horizontal="center")
            elif col_idx == 16:
                cell.fill = _ALERT_FILL if cand.pains_alerts else _PASS_FILL
            elif col_idx == 20:
                cell.alignment = Alignment(horizontal="center")
                cell.fill = _PASS_FILL if cand.novelty_passed else _RISK_FILL
            elif col_idx == 21:
                cell.alignment = Alignment(horizontal="center")
                cell.fill = _PASS_FILL if cand.is_solved else _RISK_FILL

    ws_cands.freeze_panes = "C6"
    _autofit_columns(ws_cands)

    # =========================================================================
    # Sheet 2: 2_Маршруты_синтеза
    # =========================================================================
    ws_routes.cell(
        row=1,
        column=1,
        value="ФормСинтез — Маршруты ретросинтеза и коммерческие прекурсоры",
    ).font = _TITLE_FONT
    ws_routes.cell(
        row=2,
        column=1,
        value=f"Проект: {project_name} | ID запуска: {detail.id}",
    ).font = _BODY_FONT

    r_header_row = 4
    headers_s2 = [
        "Rank",
        "Код кандидата",
        "Canonical SMILES",
        "Ретросинтез решён",
        "Шагов синтеза",
        "Кол-во прекурсоров",
        "Прекурсоры (SMILES)",
        "Сводка дерева реакций",
    ]
    for col_idx, header in enumerate(headers_s2, start=1):
        ws_routes.cell(row=r_header_row, column=col_idx, value=header)
    _style_header_row(ws_routes, r_header_row, len(headers_s2))

    for row_idx, cand in enumerate(detail.candidates, start=r_header_row + 1):
        precursors_txt = "; ".join(cand.precursors) if cand.precursors else "—"
        tree_summary = _summarize_route_tree(cand.route_tree)
        r_vals: list[str | int | None] = [
            cand.rank,
            _safe_excel_text(cand.candidate_code),
            _safe_excel_text(cand.canonical_smiles),
            "Да" if cand.is_solved else "Нет",
            cand.synthesis_steps,
            len(cand.precursors),
            _safe_excel_text(precursors_txt),
            _safe_excel_text(tree_summary),
        ]
        for col_idx, val in enumerate(r_vals, start=1):
            cell = ws_routes.cell(row=row_idx, column=col_idx, value=val)
            cell.font = _BOLD_BODY_FONT if col_idx in (1, 2) else _BODY_FONT
            cell.border = _CELL_BORDER
            if col_idx in (1, 4, 5, 6):
                cell.alignment = Alignment(horizontal="center")
            if col_idx == 4:
                cell.fill = _PASS_FILL if cand.is_solved else _RISK_FILL

    ws_routes.freeze_panes = "C5"
    _autofit_columns(ws_routes, max_width=56)

    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def build_molecular_report_pdf(
    *,
    project_name: str,
    vertical: str,
    detail: MolecularDesignRunDetailOut,
) -> bytes:
    """Generate an air-gapped landscape A4 Molecular Design PDF with embedded Cyrillic TTF."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=10)
    pdf.set_margins(left=10, top=10, right=10)

    font_pair: tuple[Path, Path | None] | None = _discover_local_unicode_font()
    use_unicode_ttf = font_pair is not None
    if font_pair is not None:
        reg_path, bold_path = font_pair
        font_family = "FormSynthMolecule"
        pdf.add_font(font_family, "", str(reg_path))
        pdf.add_font(font_family, "B", str(bold_path or reg_path))
    else:
        font_family = "Helvetica"

    def txt(value: str) -> str:
        return value if use_unicode_ttf else _transliterate_ascii_extended(value)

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
        txt("  ФормСинтез — Отчёт молекулярного дизайна и ретросинтеза (Core 2)"),
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    pdf.set_font(font_family, "", 8.8)
    pdf.set_text_color(31, 41, 55)
    esol_r2_str = f"{detail.esol_cv_r2:.3f}" if detail.esol_cv_r2 is not None else "—"
    seeds_str = _truncate(", ".join(detail.seed_smiles), 115)
    header_lines = [
        f"Проект: {project_name}   |   Вертикаль: {vertical_display}",
        (
            f"ID запуска: {detail.id}   |   Дата (UTC): "
            f"{detail.created_at.strftime('%Y-%m-%d %H:%M')}   |   "
            f"Бэкенд: {detail.compute_backend}   |   Модель: {detail.model_version or '-'}"
        ),
        (
            f"ESOL CV R2: {esol_r2_str}   |   Кандидатов: {detail.candidate_count} "
            f"(ретросинтез решён: {detail.solved_count})   |   "
            f"Tanimoto: [{detail.min_tanimoto:.2f}; {detail.max_tanimoto:.2f}]   |   "
            f"Макс. SA: {detail.max_sa_score:.1f}   |   "
            f"PAINS: {'Да' if detail.apply_pains_filter else 'Нет'}"
        ),
        f"Исходные молекулы (seed SMILES): {seeds_str}",
    ]
    for line in header_lines:
        pdf.cell(usable_w, 5.0, txt(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2.5)

    # =========================================================================
    # Block 2: Ранжированная таблица молекул-кандидатов
    # =========================================================================
    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt(
            f"1. Ранжированные кандидаты ({len(detail.candidates)}): "
            "структура SMILES, дескрипторы, MAPIE logS, PAINS/новизна и ретросинтез"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    col_widths = [8.0, 20.0, 58.0, 14.0, 13.0, 12.0, 12.0, 38.0, 22.0, 16.0, 20.0, 44.0]
    col_headers = [
        "#",
        "Код",
        "Canonical SMILES",
        "MW",
        "LogP",
        "SA",
        "QED",
        "MAPIE logS [low; high]",
        "PAINS / Нов.",
        "Tanim.",
        "Синтез",
        "Прекурсоры",
    ]

    def _draw_table_header() -> None:
        pdf.set_fill_color(30, 58, 95)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 7.1)
        for w, h in zip(col_widths, col_headers, strict=True):
            pdf.cell(w, 6.2, txt(h), border=1, align="C", fill=True)
        pdf.ln()
        pdf.set_text_color(17, 24, 39)
        pdf.set_font(font_family, "", 6.9)

    _draw_table_header()
    for cand in detail.candidates:
        if pdf.get_y() > 186:
            pdf.add_page()
            _draw_table_header()
        desc = cand.descriptors
        mw_txt = f"{desc.mw:.1f}" if desc is not None else "—"
        logp_txt = f"{desc.logp:.2f}" if desc is not None else "—"
        sa_txt = f"{desc.sa_score:.2f}" if desc is not None else "—"
        qed_txt = f"{desc.qed:.2f}" if desc is not None else "—"
        logs_txt = _format_logs_cell(cand)
        pains_nov_txt = f"P:{len(cand.pains_alerts)} / {'OK' if cand.novelty_passed else 'DUP'}"
        tan_txt = f"{cand.tanimoto_to_seed:.2f}" if cand.tanimoto_to_seed is not None else "—"
        if cand.is_solved:
            steps_lbl = f"{cand.synthesis_steps} ш." if cand.synthesis_steps is not None else "OK"
            retro_txt = f"Решён ({steps_lbl})"
        else:
            retro_txt = "Не решён"
        prec_txt = _truncate("; ".join(cand.precursors) if cand.precursors else "—", 32)

        vals = [
            str(cand.rank),
            _truncate(cand.candidate_code, 14),
            _truncate(cand.canonical_smiles, 42),
            mw_txt,
            logp_txt,
            sa_txt,
            qed_txt,
            logs_txt,
            pains_nov_txt,
            tan_txt,
            retro_txt,
            prec_txt,
        ]
        aligns = ["C", "L", "L", "R", "R", "R", "R", "C", "C", "R", "C", "L"]
        for w, v, al in zip(col_widths, vals, aligns, strict=True):
            pdf.cell(w, 5.6, txt(v), border=1, align=al)
        pdf.ln()

    pdf.ln(3)

    # =========================================================================
    # Block 3: Предупреждения и рекомендации по синтезу
    # =========================================================================
    if pdf.get_y() > 170:
        pdf.add_page()

    pdf.set_font(font_family, "B", 10.5)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        usable_w,
        6.5,
        txt("2. Сводка маршрутов синтеза и предупреждения химику-синтетику"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_font(font_family, "", 8.0)
    pdf.set_text_color(31, 41, 55)
    for cand in detail.candidates[:5]:
        route_line = (
            f"• {cand.candidate_code} ({_truncate(cand.canonical_smiles, 45)}): "
            f"{_summarize_route_tree(cand.route_tree)}"
        )
        pdf.multi_cell(
            usable_w,
            4.8,
            txt(_truncate(route_line, 210)),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    if detail.warnings:
        pdf.ln(1.5)
        pdf.set_font(font_family, "B", 8.5)
        pdf.set_text_color(180, 83, 9)
        pdf.cell(
            usable_w,
            5.2,
            txt("Предупреждения расчёта:"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font(font_family, "", 8.2)
        pdf.set_text_color(31, 41, 55)
        for warn in detail.warnings:
            pdf.multi_cell(
                usable_w,
                4.8,
                txt(f"• {warn}"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

    return bytes(pdf.output())
