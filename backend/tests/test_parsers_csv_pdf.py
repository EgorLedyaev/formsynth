"""Unit tests for CSV/PDF parsers, censored >limit values, storage security, and ML task."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.storage import LocalStorageBackend
from app.etl.cleaner import parse_date_value, parse_numeric_value
from app.etl.parsers import parse_csv, parse_pdf


def _build_minimal_table_pdf(headers: list[str], rows: list[list[str]]) -> bytes:
    """Build a valid minimal PDF 1.4 document with an explicit bordered grid table."""
    all_rows = [headers, *rows]
    n_rows = len(all_rows)
    n_cols = len(headers)

    left_x = 40.0
    top_y = 740.0
    col_w = 130.0
    row_h = 24.0
    right_x = left_x + n_cols * col_w
    bottom_y = top_y - n_rows * row_h

    ops: list[str] = ["0.5 w"]
    # Horizontal lines
    for r in range(n_rows + 1):
        y = top_y - r * row_h
        ops.append(f"{left_x:.1f} {y:.1f} m {right_x:.1f} {y:.1f} l S")
    # Vertical lines
    for c in range(n_cols + 1):
        x = left_x + c * col_w
        ops.append(f"{x:.1f} {top_y:.1f} m {x:.1f} {bottom_y:.1f} l S")

    # Cell text
    for r, row in enumerate(all_rows):
        y_text = top_y - r * row_h - 16.0
        for c, cell in enumerate(row):
            x_text = left_x + c * col_w + 6.0
            escaped = cell.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 10 Tf {x_text:.1f} {y_text:.1f} Td ({escaped}) Tj ET")

    stream_bytes = "\n".join(ops).encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def test_csv_parser_cp1251_semicolon_and_utf8_comma() -> None:
    """Verify CSV parser auto-detects CP1251 + ';' and UTF-8 + ',' accurately."""
    cp1251_csv = (
        "Код замеса;Дата;ПП 01030;Удар Шарпи\r\n"
        "B-01;08.01.2025;75,5;14,2\r\n"
        "B-02;09.01.2025;74,0;н/д\r\n"
    ).encode("cp1251")

    parsed_cp = parse_csv(cp1251_csv)
    assert parsed_cp.file_format == "csv"
    assert parsed_cp.columns == ["Код замеса", "Дата", "ПП 01030", "Удар Шарпи"]
    assert len(parsed_cp.rows) == 2
    assert parsed_cp.rows[0]["Код замеса"] == "B-01"
    assert parse_numeric_value(parsed_cp.rows[0]["Удар Шарпи"]).value == pytest.approx(14.2)
    assert parse_numeric_value(parsed_cp.rows[1]["Удар Шарпи"]).is_missing is True

    utf8_csv = (
        "batch_code,date,resin_pct,mfi\n"
        "U-01,2025-02-01,80.0,>100\n"
        'U-02,2025-02-02,78.5,"< 0,5"\n'
    ).encode("utf-8-sig")

    parsed_utf = parse_csv(utf8_csv)
    assert parsed_utf.columns == ["batch_code", "date", "resin_pct", "mfi"]
    assert len(parsed_utf.rows) == 2
    assert parse_date_value(parsed_utf.rows[0]["date"]).isoformat() == "2025-02-01"  # type: ignore[union-attr]


def test_censored_gt_and_lt_values_with_multiplier() -> None:
    """Verify censored '<limit' and '>limit' parsing including configurable gt_multiplier."""
    lt_val = parse_numeric_value("< 0,5")
    assert lt_val.censored_flag == "lt"
    assert lt_val.censored_limit == pytest.approx(0.5)
    assert lt_val.value == pytest.approx(0.25)
    assert lt_val.is_missing is False

    gt_default = parse_numeric_value(">100")
    assert gt_default.censored_flag == "gt"
    assert gt_default.censored_limit == pytest.approx(100.0)
    assert gt_default.value == pytest.approx(100.0)

    gt_custom = parse_numeric_value(">100", gt_multiplier=1.25)
    assert gt_custom.censored_flag == "gt"
    assert gt_custom.censored_limit == pytest.approx(100.0)
    assert gt_custom.value == pytest.approx(125.0)


def test_pdf_parser_extracts_protocol_table() -> None:
    """Verify pdfplumber extracts structured headers and data rows from a PDF table."""
    pdf_bytes = _build_minimal_table_pdf(
        headers=["Batch", "Resin_pct", "Filler_pct", "Charpy"],
        rows=[
            ["PDF-001", "80.0", "20.0", "15.4"],
            ["PDF-002", "75.0", "25.0", "<4.0"],
        ],
    )
    parsed = parse_pdf(pdf_bytes)
    assert parsed.file_format == "pdf"
    assert parsed.columns == ["Batch", "Resin_pct", "Filler_pct", "Charpy"]
    assert len(parsed.rows) == 2
    assert parsed.rows[0]["Batch"] == "PDF-001"
    assert parse_numeric_value(parsed.rows[0]["Charpy"]).value == pytest.approx(15.4)
    censored = parse_numeric_value(parsed.rows[1]["Charpy"])
    assert censored.censored_flag == "lt"
    assert censored.value == pytest.approx(2.0)


def test_local_storage_prevents_path_traversal(tmp_path: Path) -> None:
    """Verify LocalStorageBackend stores/reads files safely and rejects path traversal."""
    storage = LocalStorageBackend(tmp_path / "uploads")
    key = storage.save_bytes("tenant1/proj1/sample.csv", b"a,b\n1,2\n")
    assert storage.exists(key)
    assert storage.read_bytes(key) == b"a,b\n1,2\n"

    with pytest.raises(ValueError, match="Path traversal"):
        storage.save_bytes("../../outside.txt", b"hack")

    with pytest.raises(ValueError, match="Absolute"):
        storage.read_bytes("/etc/passwd")

    storage.delete(key)
    assert not storage.exists(key)
