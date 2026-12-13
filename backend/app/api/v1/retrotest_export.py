"""Air-gapped XLSX (openpyxl) and PDF (fpdf2) report generators for blind retrotesting."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.api.schemas import RetrotestRunDetailOut

_HEADER_FILL = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1E3A5F")
_SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1E3A5F")
_BODY_FONT = Font(name="Calibri", size=10, color="111827")
_THIN_SIDE = Side(style="thin", color="CBD5E1")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)

_FONT_CANDIDATES: tuple[tuple[Path, Path | None], ...] = (
    (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
    (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")),
    (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ),
    (
        Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ),
    (
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ),
    (
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
    ),
)

_CYRILLIC_TRANSLIT: dict[str, str] = {
    "А": "A",
    "Б": "B",
    "В": "V",
    "Г": "G",
    "Д": "D",
    "Е": "E",
    "Ё": "E",
    "Ж": "Zh",
    "З": "Z",
    "И": "I",
    "Й": "Y",
    "К": "K",
    "Л": "L",
    "М": "M",
    "Н": "N",
    "О": "O",
    "П": "P",
    "Р": "R",
    "С": "S",
    "Т": "T",
    "У": "U",
    "Ф": "F",
    "Х": "Kh",
    "Ц": "Ts",
    "Ч": "Ch",
    "Ш": "Sh",
    "Щ": "Shch",
    "Ъ": "",
    "Ы": "Y",
    "Ь": "",
    "Э": "E",
    "Ю": "Yu",
    "Я": "Ya",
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
    "№": "#",
    "—": "-",
    "–": "-",
    "…": "...",
    "₽": "RUB",
    "•": "*",
    "≥": ">=",
    "≤": "<=",
    "×": "x",
    "°": " deg",
    "²": "2",
    "³": "3",
    "±": "+/-",
}

_EXCEL_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def _safe_excel_text(value: str) -> str:
    """Neutralize spreadsheet formula injection on user-controlled text cells."""
    if value and value[0] in _EXCEL_FORMULA_PREFIXES:
        return f"'{value}"
    return value


def _transliterate_ascii(text: str) -> str:
    """Fallback transliteration to safe Latin-1 ASCII when no local TTF font exists."""
    out_chars: list[str] = []
    for ch in text:
        if ch in _CYRILLIC_TRANSLIT:
            out_chars.append(_CYRILLIC_TRANSLIT[ch])
        elif ord(ch) < 128:
            out_chars.append(ch)
        else:
            out_chars.append("?")
    return "".join(out_chars)


def _discover_local_unicode_font() -> tuple[Path, Path | None] | None:
    """Locate a Cyrillic-capable TrueType font from local OS paths (100% air-gapped)."""
    for regular_path, bold_path in _FONT_CANDIDATES:
        if regular_path.is_file():
            resolved_bold = bold_path if (bold_path is not None and bold_path.is_file()) else None
            return regular_path, resolved_bold
    return None


def _style_header_row(ws: Worksheet, row_idx: int, col_count: int) -> None:
    for col_idx in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER
    ws.row_dimensions[row_idx].height = 24


def _autofit_columns(ws: Worksheet, *, min_width: int = 12, max_width: int = 40) -> None:
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        best = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                best = max(best, min(max_width, len(str(val)) + 3))
        ws.column_dimensions[col_letter].width = best


def build_retrotest_xlsx(project_name: str, detail: RetrotestRunDetailOut) -> bytes:
    """Generate a 3-sheet air-gapped XLSX retrotest report using openpyxl."""
    wb = Workbook()

    # --- Sheet 1: Метрики_ретротеста ---
    ws_metrics = wb.active
    assert ws_metrics is not None
    ws_metrics.title = "Метрики_ретротеста"

    ws_metrics.cell(
        row=1, column=1, value="ФормСинтез — Отчет о слепом ретро-тесте"
    ).font = _TITLE_FONT

    mode_label = (
        "K-Fold кросс-валидация"
        if detail.mode == "kfold"
        else "Временной срез (Time-Split)"
    )
    confidence_pct = round((1.0 - detail.alpha) * 100.0, 1)
    meta_rows: list[tuple[str, str | int | float]] = [
        ("Проект", _safe_excel_text(project_name)),
        ("ID запуска", str(detail.id)),
        ("Режим валидации", mode_label),
        ("Доверительный интервал", f"{confidence_pct:.1f}% (alpha={detail.alpha:.2f})"),
        ("Число фолдов (n_splits)", detail.n_splits),
        ("Вычислительный бэкенд", detail.compute_backend),
        ("Версия модели", _safe_excel_text(detail.model_version or "—")),
        ("Использовано замесов", detail.n_batches_used),
        ("Исключено замесов", detail.n_excluded_batches),
        ("Дата запуска (UTC)", detail.created_at.strftime("%Y-%m-%d %H:%M:%S")),
    ]
    for offset, (label, val) in enumerate(meta_rows, start=3):
        c_lbl = ws_metrics.cell(row=offset, column=1, value=label)
        c_val = ws_metrics.cell(row=offset, column=2, value=val)
        c_lbl.fill = _SUBHEADER_FILL
        c_lbl.font = _SECTION_FONT
        c_val.font = _BODY_FONT
        c_lbl.border = _CELL_BORDER
        c_val.border = _CELL_BORDER

    metrics_header_row = len(meta_rows) + 5
    ws_metrics.cell(
        row=metrics_header_row - 1,
        column=1,
        value="Сравнение ансамбля с линейным бейзлайном (Ridge)",
    ).font = _SECTION_FONT

    metric_headers = [
        "Свойство",
        "R² (модель)",
        "R² (Ridge)",
        "MAE (модель)",
        "MAE (Ridge)",
        "RMSE",
        "PICP (покрытие)",
        "Оценено замесов",
    ]
    for col_idx, header in enumerate(metric_headers, start=1):
        ws_metrics.cell(row=metrics_header_row, column=col_idx, value=header)
    _style_header_row(ws_metrics, metrics_header_row, len(metric_headers))

    cur_row = metrics_header_row + 1
    for m in detail.metrics:
        values: list[str | int | float] = [
            _safe_excel_text(m.property_name),
            m.r2,
            m.baseline_r2,
            m.mae,
            m.baseline_mae,
            m.rmse,
            m.picp,
            m.n_evaluated,
        ]
        formats = [None, "0.000", "0.000", "0.000", "0.000", "0.000", "0.0%", "0"]
        for col_idx, (val, fmt) in enumerate(zip(values, formats, strict=True), start=1):
            cell = ws_metrics.cell(row=cur_row, column=col_idx, value=val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            if fmt is not None:
                cell.number_format = fmt
        cur_row += 1

    if detail.ood_summary is not None:
        ood_start = cur_row + 2
        ws_metrics.cell(
            row=ood_start - 1,
            column=1,
            value="Сводка области применимости (OOD: Ledoit-Wolf + kNN)",
        ).font = _SECTION_FONT
        ood_headers = [
            "Порог P90",
            "Порог P97",
            "IN_DOMAIN",
            "BORDERLINE",
            "OOD_HIGH_RISK",
        ]
        for col_idx, header in enumerate(ood_headers, start=1):
            ws_metrics.cell(row=ood_start, column=col_idx, value=header)
        _style_header_row(ws_metrics, ood_start, len(ood_headers))

        ood_vals: list[int | float] = [
            detail.ood_summary.p90_threshold,
            detail.ood_summary.p97_threshold,
            detail.ood_summary.in_domain_count,
            detail.ood_summary.borderline_count,
            detail.ood_summary.ood_high_risk_count,
        ]
        ood_fmts = ["0.000", "0.000", "0", "0", "0"]
        for col_idx, (val, fmt) in enumerate(zip(ood_vals, ood_fmts, strict=True), start=1):
            cell = ws_metrics.cell(row=ood_start + 1, column=col_idx, value=val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            cell.number_format = fmt

    _autofit_columns(ws_metrics)

    # --- Sheet 2: Факт_против_Прогноза ---
    ws_preds = wb.create_sheet(title="Факт_против_Прогноза")
    pred_headers = [
        "Свойство",
        "Код замеса",
        "Дата",
        "Факт (y_true)",
        "Прогноз (y_hat)",
        "Нижняя граница (y_low)",
        "Верхняя граница (y_high)",
        "Абс. ошибка",
        "Отн. ошибка, %",
        "В интервале",
        "OOD статус",
        "OOD дистанция",
        "Цензурировано",
    ]
    for col_idx, header in enumerate(pred_headers, start=1):
        ws_preds.cell(row=1, column=col_idx, value=header)
    _style_header_row(ws_preds, 1, len(pred_headers))

    pred_row = 2
    for prop_name, points in detail.predictions.items():
        safe_prop = _safe_excel_text(prop_name)
        for pt in points:
            row_vals: list[str | int | float | None] = [
                safe_prop,
                _safe_excel_text(pt.batch_code),
                pt.experiment_date.isoformat() if pt.experiment_date else "",
                pt.y_true,
                pt.y_hat,
                pt.y_low,
                pt.y_high,
                pt.abs_error,
                pt.rel_error_pct,
                "Да" if pt.inside_interval else "Нет",
                pt.ood_status or "",
                pt.ood_distance,
                "Да" if pt.is_censored else "Нет",
            ]
            row_fmts = [
                None,
                None,
                None,
                "0.000",
                "0.000",
                "0.000",
                "0.000",
                "0.000",
                "0.00",
                None,
                None,
                "0.000",
                None,
            ]
            for col_idx, (cell_val, fmt) in enumerate(
                zip(row_vals, row_fmts, strict=True), start=1
            ):
                cell = ws_preds.cell(row=pred_row, column=col_idx, value=cell_val)
                cell.font = _BODY_FONT
                cell.border = _CELL_BORDER
                if fmt is not None and cell_val is not None:
                    cell.number_format = fmt
            pred_row += 1

    _autofit_columns(ws_preds)

    # --- Sheet 3: Топ_ошибок_и_OOD ---
    ws_err = wb.create_sheet(title="Топ_ошибок_и_OOD")
    err_headers = [
        "Свойство",
        "Ранг ошибки",
        "Код замеса",
        "Дата",
        "Факт (y_true)",
        "Прогноз (y_hat)",
        "Абс. ошибка",
        "Отн. ошибка, %",
        "В интервале",
        "OOD статус",
        "OOD дистанция",
        "Цензурировано",
    ]
    for col_idx, header in enumerate(err_headers, start=1):
        ws_err.cell(row=1, column=col_idx, value=header)
    _style_header_row(ws_err, 1, len(err_headers))

    err_row = 2
    for prop_name, points in detail.top_errors.items():
        safe_prop = _safe_excel_text(prop_name)
        for rank, pt in enumerate(points, start=1):
            row_vals = [
                safe_prop,
                rank,
                _safe_excel_text(pt.batch_code),
                pt.experiment_date.isoformat() if pt.experiment_date else "",
                pt.y_true,
                pt.y_hat,
                pt.abs_error,
                pt.rel_error_pct,
                "Да" if pt.inside_interval else "Нет",
                pt.ood_status or "",
                pt.ood_distance,
                "Да" if pt.is_censored else "Нет",
            ]
            row_fmts = [
                None,
                "0",
                None,
                None,
                "0.000",
                "0.000",
                "0.000",
                "0.00",
                None,
                None,
                "0.000",
                None,
            ]
            for col_idx, (cell_val, fmt) in enumerate(
                zip(row_vals, row_fmts, strict=True), start=1
            ):
                cell = ws_err.cell(row=err_row, column=col_idx, value=cell_val)
                cell.font = _BODY_FONT
                cell.border = _CELL_BORDER
                if fmt is not None and cell_val is not None:
                    cell.number_format = fmt
            err_row += 1

    _autofit_columns(ws_err)

    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def build_retrotest_pdf(project_name: str, detail: RetrotestRunDetailOut) -> bytes:
    """Generate an air-gapped landscape PDF retrotest report via fpdf2 with local Unicode TTF."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.set_margins(left=12, top=12, right=12)

    font_pair = _discover_local_unicode_font()
    use_unicode_ttf = font_pair is not None
    if font_pair is not None:
        reg_path, bold_path = font_pair
        font_family = "FormSynthSans"
        pdf.add_font(font_family, "", str(reg_path))
        pdf.add_font(font_family, "B", str(bold_path or reg_path))
    else:
        font_family = "Helvetica"

    def txt(value: str) -> str:
        return value if use_unicode_ttf else _transliterate_ascii(value)

    pdf.add_page()

    # Title banner
    pdf.set_font(font_family, "B", 15)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        0,
        9,
        txt("ФормСинтез — Отчет о слепом ретро-тесте"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # Metadata summary
    pdf.set_font(font_family, "", 9.5)
    pdf.set_text_color(31, 41, 55)
    mode_str = "K-Fold" if detail.mode == "kfold" else "Time-Split"
    conf_pct = (1.0 - detail.alpha) * 100.0
    meta_lines = [
        f"Проект: {project_name} | Запуск: {detail.id}",
        (
            f"Режим: {mode_str} (n_splits={detail.n_splits}) | "
            f"Интервал: {conf_pct:.0f}% (alpha={detail.alpha:.2f}) | "
            f"Бэкенд: {detail.compute_backend} | Модель: {detail.model_version or '-'}"
        ),
        (
            f"Замесов в оценке: {detail.n_batches_used} | Исключено: {detail.n_excluded_batches} | "
            f"Дата (UTC): {detail.created_at.strftime('%Y-%m-%d %H:%M')}"
        ),
    ]
    for line in meta_lines:
        pdf.cell(0, 5.5, txt(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Section 1: Metrics vs Ridge baseline
    pdf.set_font(font_family, "B", 11)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        0,
        7,
        txt("1. Метрики точности и калибровки (Модель vs Ridge бейзлайн)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    m_widths = [78.0, 26.0, 26.0, 28.0, 28.0, 28.0, 32.0, 25.0]
    m_headers = [
        "Свойство",
        "R2 мод.",
        "R2 Ridge",
        "MAE мод.",
        "MAE Ridge",
        "RMSE",
        "PICP (%)",
        "N",
    ]
    pdf.set_fill_color(30, 58, 95)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 9)
    for w, h in zip(m_widths, m_headers, strict=True):
        pdf.cell(w, 7, txt(h), border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_text_color(17, 24, 39)
    pdf.set_font(font_family, "", 9)
    for m in detail.metrics:
        cells = [
            _truncate(m.property_name, 38),
            f"{m.r2:.3f}",
            f"{m.baseline_r2:.3f}",
            f"{m.mae:.3f}",
            f"{m.baseline_mae:.3f}",
            f"{m.rmse:.3f}",
            f"{m.picp * 100.0:.1f}%",
            str(m.n_evaluated),
        ]
        aligns = ["L", "R", "R", "R", "R", "R", "R", "R"]
        for w, val, al in zip(m_widths, cells, aligns, strict=True):
            pdf.cell(w, 6.5, txt(val), border=1, align=al)
        pdf.ln()

    pdf.ln(3)

    # Section 2: OOD Summary
    if detail.ood_summary is not None:
        pdf.set_font(font_family, "B", 11)
        pdf.set_text_color(30, 58, 95)
        pdf.cell(
            0,
            7,
            txt("2. Область применимости (OOD: Ledoit-Wolf Mahalanobis + kNN)"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font(font_family, "", 9.5)
        pdf.set_text_color(17, 24, 39)
        ood = detail.ood_summary
        ood_line = (
            f"Порог P90: {ood.p90_threshold:.3f} | Порог P97: {ood.p97_threshold:.3f} | "
            f"IN_DOMAIN: {ood.in_domain_count} | BORDERLINE: {ood.borderline_count} | "
            f"OOD_HIGH_RISK: {ood.ood_high_risk_count}"
        )
        pdf.cell(0, 6, txt(ood_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    # Section 3: Top Errors Table
    pdf.set_font(font_family, "B", 11)
    pdf.set_text_color(30, 58, 95)
    pdf.cell(
        0,
        7,
        txt("3. Топ ошибок ретро-теста (наибольшие отклонения факт vs прогноз)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    e_widths = [54.0, 26.0, 23.0, 21.0, 21.0, 38.0, 21.0, 34.0, 17.0, 16.0]
    e_headers = [
        "Свойство",
        "Замес",
        "Дата",
        "Факт",
        "Прогноз",
        "Интервал",
        "Ошибка",
        "OOD",
        "В инт.",
        "Ценз.",
    ]

    def _draw_err_header() -> None:
        pdf.set_fill_color(30, 58, 95)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 8.5)
        for w, h in zip(e_widths, e_headers, strict=True):
            pdf.cell(w, 6.5, txt(h), border=1, align="C", fill=True)
        pdf.ln()
        pdf.set_text_color(17, 24, 39)
        pdf.set_font(font_family, "", 8.5)

    _draw_err_header()

    for prop_name, points in detail.top_errors.items():
        for pt in points[:8]:
            if pdf.get_y() > 185:
                pdf.add_page()
                _draw_err_header()
            row_cells = [
                _truncate(prop_name, 26),
                _truncate(pt.batch_code, 14),
                pt.experiment_date.isoformat() if pt.experiment_date else "-",
                f"{pt.y_true:.2f}",
                f"{pt.y_hat:.2f}",
                f"[{pt.y_low:.2f}; {pt.y_high:.2f}]",
                f"{pt.abs_error:.2f}",
                pt.ood_status or "-",
                "Да" if pt.inside_interval else "Нет",
                "Да" if pt.is_censored else "Нет",
            ]
            row_aligns = ["L", "L", "C", "R", "R", "C", "R", "C", "C", "C"]
            for w, val, al in zip(e_widths, row_cells, row_aligns, strict=True):
                pdf.cell(w, 6, txt(val), border=1, align=al)
            pdf.ln()

    return bytes(pdf.output())
