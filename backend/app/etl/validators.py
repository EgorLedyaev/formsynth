"""Domain validators: mass balance, bounds, MAD outlier detection, passed_spec, cost."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import TypeVar

import numpy as np
from ml_core.schemas.formulation import compute_cost_per_ton

from app.etl.synonyms import normalize_synonym_text

K = TypeVar("K")

DEFAULT_MASS_BALANCE_EPSILON = Decimal("0.50")
DEFAULT_OUTLIER_Z_THRESHOLD = 3.5

_FOUR_DP = Decimal("0.0001")
_TWO_DP = Decimal("0.01")
_HUNDRED = Decimal("100.0000")

_PASS_NOTE_MARKERS: tuple[str, ...] = (
    "норма",
    "годен",
    "соответствует",
    "прошел ту",
    "прошёл ту",
    "passed",
)
_FAIL_NOTE_MARKERS: tuple[str, ...] = (
    "не прошел",
    "не прошёл",
    "не годен",
    "не соответствует",
    "брак",
    "отказ",
    "failed",
    "fail",
    "rejected",
)
_NON_NEGATIVE_PROPERTY_HINTS: tuple[str, ...] = (
    "удар",
    "шарпи",
    "птр",
    "mfi",
    "модуль",
    "прочност",
    "вязкост",
    "плотност",
    "твердост",
    "удлинен",
    "себестоим",
    "cost",
)


@dataclass(frozen=True, slots=True)
class OutlierResult:
    """Outlier detection decision for a single property measurement."""

    is_outlier: bool
    modified_z_score: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class TargetLimitCheck:
    """Minimal target limit spec used to evaluate batch GOST/TU compliance."""

    property_name: str
    min_limit: float | None
    max_limit: float | None
    is_cost_target: bool = False


def check_mass_balance(
    raw_shares: Mapping[K, Decimal],
    *,
    epsilon: Decimal = DEFAULT_MASS_BALANCE_EPSILON,
) -> tuple[Decimal, bool]:
    """Compute exact mass sum and flag rows outside ``100.0 ± epsilon``.

    Rows outside tolerance are NEVER dropped; they are flagged with
    ``mass_balance_error=True`` and exact ``mass_sum_pct``.
    """
    mass_sum = sum(raw_shares.values(), Decimal("0")).quantize(_FOUR_DP, rounding=ROUND_HALF_UP)
    is_error = mass_sum <= Decimal("0") or abs(mass_sum - _HUNDRED) > epsilon
    return mass_sum, is_error


def normalize_shares_to_100(shares: Mapping[K, Decimal]) -> dict[K, Decimal]:
    """Opt-in proportional normalization of non-negative shares to exact 100.0000%.

    MUST ONLY be called when explicitly requested by a technologist via
    ``PATCH /batches/{id}`` with ``normalize_mass_balance=True`` — NEVER automatically
    during ETL ingestion.
    """
    if not shares:
        raise ValueError("Cannot normalize empty ingredient shares.")

    total = sum(shares.values(), Decimal("0"))
    if total <= Decimal("0"):
        raise ValueError("Cannot normalize shares with non-positive sum.")

    normalized: dict[K, Decimal] = {}
    for key, val in shares.items():
        if val < Decimal("0"):
            raise ValueError(f"Ingredient share must be non-negative, got {val}.")
        scaled = (val * _HUNDRED / total).quantize(_FOUR_DP, rounding=ROUND_HALF_UP)
        normalized[key] = scaled

    # Absorb any 0.0001 rounding residual on the largest share so exact sum == 100.0000
    residual = _HUNDRED - sum(normalized.values(), Decimal("0"))
    if residual != Decimal("0"):
        largest_key = max(normalized, key=lambda k: normalized[k])
        normalized[largest_key] = (normalized[largest_key] + residual).quantize(
            _FOUR_DP, rounding=ROUND_HALF_UP
        )

    return normalized


def check_ingredient_bounds(
    share_pct: Decimal,
    min_pct: Decimal,
    max_pct: Decimal,
) -> bool:
    """Return True if share_pct violates ``0 <= min_pct <= share_pct <= max_pct <= 100``."""
    return (
        share_pct < Decimal("0")
        or share_pct > _HUNDRED
        or share_pct < min_pct
        or share_pct > max_pct
    )


def detect_outliers_for_property(
    indexed_values: Sequence[tuple[int, float | None]],
    *,
    property_name: str,
    z_threshold: float = DEFAULT_OUTLIER_Z_THRESHOLD,
) -> dict[int, OutlierResult]:
    """Detect statistical typos/outliers using Modified Z-score (MAD) + physical checks.

    Formula: ``M_i = 0.6745 * (x_i - median) / MAD`` with threshold ``3.5``.
    Includes an IQR / median-ratio fallback when ``MAD == 0``, plus non-negativity
    physical check for inherently positive material properties.
    """
    results: dict[int, OutlierResult] = {}
    finite_pairs = [
        (idx, float(val))
        for idx, val in indexed_values
        if val is not None and math.isfinite(val)
    ]

    if not finite_pairs:
        return results

    prop_lower = property_name.lower()
    must_be_non_negative = any(hint in prop_lower for hint in _NON_NEGATIVE_PROPERTY_HINTS)

    arr = np.array([v for _, v in finite_pairs], dtype=float)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    q25, q75 = (float(x) for x in np.percentile(arr, [25.0, 75.0]))
    iqr = q75 - q25

    for idx, val in finite_pairs:
        if must_be_non_negative and val < 0.0:
            z_val = (0.6745 * (val - median) / mad) if mad > 1e-12 else -99.0
            results[idx] = OutlierResult(
                is_outlier=True,
                modified_z_score=round(float(z_val), 4),
                reason=f"Negative physical value ({val}) for '{property_name}'",
            )
            continue

        if len(finite_pairs) < 4:
            results[idx] = OutlierResult(is_outlier=False, modified_z_score=0.0, reason=None)
            continue

        if mad > 1e-12:
            mod_z = 0.6745 * (val - median) / mad
            is_out = abs(mod_z) > z_threshold
            reason = (
                f"Modified Z-score {mod_z:.2f} exceeds threshold ±{z_threshold:.1f} "
                f"(median={median:.3g}, MAD={mad:.3g})"
                if is_out
                else None
            )
            results[idx] = OutlierResult(
                is_outlier=is_out,
                modified_z_score=round(float(mod_z), 4),
                reason=reason,
            )
        elif iqr > 1e-12:
            scaled_dev = (val - median) / (0.7413 * iqr)
            is_out = abs(val - median) > 3.0 * iqr
            reason = (
                f"Value {val} deviates >3*IQR from median={median:.3g} (IQR={iqr:.3g})"
                if is_out
                else None
            )
            results[idx] = OutlierResult(
                is_outlier=is_out,
                modified_z_score=round(float(scaled_dev), 4),
                reason=reason,
            )
        else:
            # All or nearly all values identical (MAD == 0 and IQR == 0)
            denom = abs(median) if abs(median) > 1e-12 else 1.0
            rel_dev = abs(val - median) / denom
            is_out = rel_dev > 3.0
            synthetic_z = (val - median) / denom * 10.0
            reason = (
                f"Value {val} deviates >3x from constant baseline median={median:.3g}"
                if is_out
                else None
            )
            results[idx] = OutlierResult(
                is_outlier=is_out,
                modified_z_score=round(float(synthetic_z), 4),
                reason=reason,
            )

    return results


def evaluate_passed_spec(
    note: str | None,
    property_values: Mapping[str, float | None],
    target_specs: Sequence[TargetLimitCheck],
) -> bool | None:
    """Determine whether a laboratory batch passed GOST/TU specifications.

    Priority:
    1. Explicit fail markers in technologist note (``"Не прошел ТУ"``, ``"Брак"``) -> ``False``.
    2. Explicit pass markers in technologist note (``"Норма"``, ``"Годен"``) -> ``True``.
    3. Evaluation against non-cost project TargetSpecs (missing required property -> ``False``).
    """
    if note:
        note_lower = note.strip().lower()
        if any(marker in note_lower for marker in _FAIL_NOTE_MARKERS):
            return False
        if any(marker in note_lower for marker in _PASS_NOTE_MARKERS):
            return True

    non_cost_targets = [
        t
        for t in target_specs
        if not t.is_cost_target and (t.min_limit is not None or t.max_limit is not None)
    ]
    if not non_cost_targets:
        return None

    norm_props: dict[str, float | None] = {
        normalize_synonym_text(k): v for k, v in property_values.items()
    }

    checked_any = False
    for spec in non_cost_targets:
        spec_norm = normalize_synonym_text(spec.property_name)
        if spec.property_name in property_values:
            val = property_values[spec.property_name]
        elif spec_norm in norm_props:
            val = norm_props[spec_norm]
        else:
            continue

        checked_any = True
        if val is None:
            return False
        if spec.min_limit is not None and val < spec.min_limit:
            return False
        if spec.max_limit is not None and val > spec.max_limit:
            return False

    return True if checked_any else None


def calculate_batch_cost(
    shares_by_code: Mapping[str, float],
    prices_by_code: Mapping[str, float],
) -> Decimal | None:
    """Compute batch raw-material cost in RUB/ton using ml_core domain invariant helper."""
    if not shares_by_code:
        return None
    if any(code not in prices_by_code for code in shares_by_code):
        return None
    cost = compute_cost_per_ton(dict(shares_by_code), dict(prices_by_code))
    return Decimal(str(cost)).quantize(_TWO_DP, rounding=ROUND_HALF_UP)
