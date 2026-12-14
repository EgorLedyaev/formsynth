"""Physical domain bounds for strictly non-negative formulation properties.

Prevents unphysical negative point predictions or MAPIE lower bounds for
strictly non-negative properties (filtration loss, viscosity, mechanical
strength, density, modulus, cost), while preserving signed properties
(temperatures in deg C, LogS, LogP, Tg, deviations).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_SIGNED_PROPERTY_TOKENS: tuple[str, ...] = (
    "logp",
    "logs",
    "log_s",
    "log_p",
    "температур",
    "temp",
    "застыван",
    "помутнен",
    "хрупкост",
    "кристаллиз",
    "стеклован",
    "tg",
    "потенциал",
    "zeta",
    "энтальп",
    "delta",
    "дельт",
    "отклонен",
    "изменен",
    "ошибк",
)

_NON_NEGATIVE_PROPERTY_TOKENS: tuple[str, ...] = (
    # Russian physical properties & units
    "фильтрац",
    "водоотдач",
    "вязкост",
    "прочност",
    "плотност",
    "модул",
    "себестоимост",
    "стоимост",
    "цен",
    "удлинен",
    "ударн",
    "твердост",
    "твёрдост",
    "птр",
    "текучест",
    "растекаемост",
    "осадк",
    "распадаемост",
    "растворен",
    "истираемост",
    "пористост",
    "влажност",
    "зольност",
    "адгези",
    "когези",
    "напряжен",
    "сдвиг",
    "гель",
    "толщин",
    "масс",
    "концентрац",
    "доля",
    "выход",
    "натяжен",
    "дисперсност",
    "размер",
    "время",
    "мпа",
    "кдж",
    "г/10мин",
    "г/см",
    "кг/м",
    "мл/30",
    "руб/т",
    "₽/т",
    # English physical properties & units
    "filtration",
    "fluid_loss",
    "fluid loss",
    "api_fl",
    "viscosity",
    "yield_point",
    "yield point",
    "gel_strength",
    "gel strength",
    "strength",
    "compressive",
    "tensile",
    "flexural",
    "modulus",
    "density",
    "cost",
    "price",
    "impact",
    "hardness",
    "mfi",
    "mfr",
    "slump",
    "flow",
    "elongation",
    "disintegration",
    "dissolution",
    "friability",
    "porosity",
    "moisture",
    "adhesion",
    "thickness",
    "particle_size",
    "surface_tension",
    "turbidity",
    "opacity",
    "gloss",
    "mpa",
    "mpa",
    "cp",
    "mpa*s",
    "pa*s",
)


def is_non_negative_physical_property(
    property_name: str,
    *,
    y_train: ArrayLike | None = None,
    min_limit: float | None = None,
) -> bool:
    """Return True when ``property_name`` represents a physically non-negative quantity.

    Safety rules:
    1. Explicitly signed quantities (temperatures, LogS, LogP, Tg, deltas) return False.
    2. If ``y_train`` contains any strictly negative finite value, return False so we
       never contradict empirical data.
    3. Otherwise return True if ``property_name`` matches the strictly non-negative
       domain catalog or has an explicit non-negative specification ``min_limit >= 0``.
    """
    normalized = property_name.strip().lower()
    if any(token in normalized for token in _SIGNED_PROPERTY_TOKENS):
        return False

    if y_train is not None:
        y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        finite = y_arr[np.isfinite(y_arr)]
        if finite.size > 0 and bool(np.any(finite < 0.0)):
            return False

    if any(token in normalized for token in _NON_NEGATIVE_PROPERTY_TOKENS):
        return True

    # Also catch abbreviated oilfield rheology names (PV, YP, GS) when standalone tokens.
    tokens = {
        tok.strip("()[]{}.,;:/")
        for tok in normalized.replace("-", " ").replace("_", " ").split()
    }
    if tokens & {"pv", "yp", "av", "gs", "ph"}:
        return True

    return bool(min_limit is not None and min_limit >= 0.0)


def clip_non_negative_predictions(
    y_hat: NDArray[np.float64],
    y_low: NDArray[np.float64],
    y_high: NDArray[np.float64],
    *,
    lower_bound: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Clip point prediction and conformal interval lower bound at ``lower_bound`` (>= 0).

    Preserves the invariant ``lower_bound <= y_low <= y_hat <= y_high``.
    """
    hat_clipped = np.maximum(np.asarray(y_hat, dtype=np.float64), lower_bound)
    low_clipped = np.maximum(np.asarray(y_low, dtype=np.float64), lower_bound)
    low_clipped = np.minimum(low_clipped, hat_clipped)
    high_clipped = np.maximum(np.asarray(y_high, dtype=np.float64), hat_clipped)
    return hat_clipped, low_clipped, high_clipped
