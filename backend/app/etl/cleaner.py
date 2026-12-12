"""Value cleaning, decimal comma normalization, missing markers, censored values, and dates."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

CensoredFlag = Literal["lt", "gt"]

MISSING_MARKERS: frozenset[str] = frozenset(
    {
        "",
        "н/д",
        "н.д.",
        "н.д",
        "нд",
        "n/a",
        "na",
        "nan",
        "null",
        "none",
        "-",
        "—",
        "–",
        "нет",
        "отсутствует",
    }
)

_CENSORED_RE = re.compile(r"^\s*([<>]=?)\s*([+-]?\d+(?:[.,]\d+)?)\s*%?\s*$")
_SPACES_RE = re.compile(r"[\s\u00a0\u202f]+")

_DATE_FORMATS: tuple[str, ...] = (
    "%d.%m.%Y",
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d.%m.%y",
    "%Y-%m-%d %H:%M:%S",
    "%d.%m.%Y %H:%M:%S",
)


@dataclass(frozen=True, slots=True)
class ParsedNumber:
    """Cleaned numeric cell value preserving raw text, missingness, and censoring metadata."""

    value: float | None
    raw_value: str | None
    is_missing: bool
    censored_flag: CensoredFlag | None = None
    censored_limit: float | None = None


def parse_numeric_value(
    raw: Any,
    *,
    gt_multiplier: float = 1.0,
) -> ParsedNumber:
    """Parse a raw cell value into a cleaned float, missing marker, or censored measurement.

    Rules (docs/03_domain_invariants.md):
    - Decimal commas (e.g. ``"12,2 "``) -> ``12.2``
    - Missing markers (``"н/д"``, ``"N/A"``, ``"-"``, ``""``, ``None``) ->
      ``(None, is_missing=True)``
    - Censored ``<limit`` -> ``censored_flag="lt"``, ``censored_limit=limit``, ``value=0.5 * limit``
    - Censored ``>limit`` -> ``censored_flag="gt"``, ``censored_limit=limit``,
      ``value=gt_multiplier * limit``
    """
    if raw is None:
        return ParsedNumber(value=None, raw_value=None, is_missing=True)

    if isinstance(raw, bool):
        return ParsedNumber(value=None, raw_value=str(raw), is_missing=True)

    if isinstance(raw, (int, float)):
        numeric = float(raw)
        if not math.isfinite(numeric):
            return ParsedNumber(value=None, raw_value=str(raw), is_missing=True)
        return ParsedNumber(value=numeric, raw_value=str(raw), is_missing=False)

    raw_str = str(raw).strip()
    if raw_str.lower() in MISSING_MARKERS:
        return ParsedNumber(
            value=None,
            raw_value=raw_str if raw_str else None,
            is_missing=True,
        )

    censored_match = _CENSORED_RE.match(raw_str)
    if censored_match is not None:
        op_token = censored_match.group(1)
        limit_str = censored_match.group(2).replace(",", ".")
        limit_val = float(limit_str)
        if op_token.startswith("<"):
            return ParsedNumber(
                value=0.5 * limit_val,
                raw_value=raw_str,
                is_missing=False,
                censored_flag="lt",
                censored_limit=limit_val,
            )
        return ParsedNumber(
            value=gt_multiplier * limit_val,
            raw_value=raw_str,
            is_missing=False,
            censored_flag="gt",
            censored_limit=limit_val,
        )

    cleaned = _SPACES_RE.sub("", raw_str)
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    cleaned = cleaned.replace(",", ".")

    try:
        numeric_val = float(cleaned)
    except ValueError:
        return ParsedNumber(value=None, raw_value=raw_str, is_missing=True)

    if not math.isfinite(numeric_val):
        return ParsedNumber(value=None, raw_value=raw_str, is_missing=True)

    return ParsedNumber(value=numeric_val, raw_value=raw_str, is_missing=False)


def parse_date_value(raw: Any) -> date | None:
    """Parse Excel datetime/date objects or DD.MM.YYYY / YYYY-MM-DD strings into a date."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw

    text = str(raw).strip()
    if not text or text.lower() in MISSING_MARKERS:
        return None

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def parse_bool_value(raw: Any, *, default: bool = False) -> bool:
    """Parse boolean strings from CSV/Excel ('true', 'false', 'да', 'нет', '1', '0')."""
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "y", "да", "истина"}:
        return True
    if text in {"0", "false", "no", "n", "нет", "ложь", ""}:
        return False
    return default
