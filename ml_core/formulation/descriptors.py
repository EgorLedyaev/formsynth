"""Ingredient Passport Mixture Descriptors (transfer learning across raw-material grades).

Computes strictly row-wise physical mixture statistics (share-weighted mean and
share-weighted standard deviation) from raw-material passport properties (e.g., MFI,
density, particle size D50, Shore A hardness). Because the transform operates purely
per formulation row without looking across batches, it introduces zero cross-validation
leakage while allowing surrogates to transfer physical behavior to brand-new supplier
ingredients that have 0% historical usage.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

_MIN_ACTIVE_WEIGHT = 1e-9


def resolve_eligible_mixture_properties(
    ingredient_codes: Sequence[str],
    ingredient_properties: Mapping[str, Mapping[str, float]] | None,
) -> list[str]:
    """Return sorted property names present (with finite float value) in >= 2 ingredients."""
    if not ingredient_codes or not ingredient_properties:
        return []

    prop_counts: dict[str, int] = {}
    seen_codes: set[str] = set()
    for code in ingredient_codes:
        if code in seen_codes:
            continue
        seen_codes.add(code)
        raw_props = ingredient_properties.get(code)
        if not raw_props:
            continue
        seen_props_for_ing: set[str] = set()
        for raw_key, raw_val in raw_props.items():
            key = raw_key.strip()
            if not key or key in seen_props_for_ing:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            seen_props_for_ing.add(key)
            prop_counts[key] = prop_counts.get(key, 0) + 1

    return sorted(prop for prop, cnt in prop_counts.items() if cnt >= 2)


def compute_mixture_descriptor_matrix(
    shares_matrix: NDArray[np.float64],
    ingredient_codes: Sequence[str],
    ingredient_properties: Mapping[str, Mapping[str, float]] | None,
    prop_names: Sequence[str] | None = None,
) -> tuple[NDArray[np.float64], list[str]]:
    """Compute share-weighted ``mix_wmean_<prop>`` and ``mix_wstd_<prop>`` descriptor columns.

    For each eligible property ``prop``, aggregates strictly over ingredients defining a finite
    value for ``prop``, normalized by their total active share ``W = sum_{i in S_prop} x_i``.
    Rows with ``W <= 1e-9`` emit ``np.nan`` so the train-fold ``SimpleImputer(strategy="median")``
    handles missing coverage with zero data leakage.
    """
    shares_arr = np.asarray(shares_matrix, dtype=np.float64)
    if shares_arr.ndim == 1:
        shares_arr = shares_arr.reshape(1, -1)
    n_samples = int(shares_arr.shape[0])
    n_ing = len(ingredient_codes)
    if shares_arr.shape[1] != n_ing:
        raise ValueError(
            f"shares_matrix width ({shares_arr.shape[1]}) must match "
            f"len(ingredient_codes) ({n_ing})."
        )

    if not ingredient_properties:
        return np.empty((n_samples, 0), dtype=np.float64), []

    eligible = (
        resolve_eligible_mixture_properties(ingredient_codes, ingredient_properties)
        if prop_names is None
        else list(prop_names)
    )
    if not eligible:
        return np.empty((n_samples, 0), dtype=np.float64), []

    # Pre-clean property maps with stripped keys for O(1) lookup.
    cleaned_props: dict[str, dict[str, float]] = {}
    for code in ingredient_codes:
        raw_map = ingredient_properties.get(code)
        if not raw_map:
            continue
        c_map: dict[str, float] = {}
        for raw_k, raw_v in raw_map.items():
            k = raw_k.strip()
            if not k:
                continue
            try:
                v = float(raw_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                c_map[k] = v
        cleaned_props[code] = c_map

    cols: list[NDArray[np.float64]] = []
    col_names: list[str] = []

    for prop in eligible:
        idxs: list[int] = []
        vals: list[float] = []
        for j, code in enumerate(ingredient_codes):
            ing_props_map = cleaned_props.get(code)
            if ing_props_map is not None and prop in ing_props_map:
                idxs.append(j)
                vals.append(ing_props_map[prop])

        wmean = np.full(n_samples, np.nan, dtype=np.float64)
        wstd = np.full(n_samples, np.nan, dtype=np.float64)

        if idxs:
            vals_arr = np.asarray(vals, dtype=np.float64)
            x_sub_raw = shares_arr[:, idxs]
            x_sub = np.where(np.isfinite(x_sub_raw), np.maximum(x_sub_raw, 0.0), 0.0)
            total_w = np.sum(x_sub, axis=1)
            valid = total_w > _MIN_ACTIVE_WEIGHT
            if bool(np.any(valid)):
                w_norm = x_sub[valid] / total_w[valid, None]
                mu = w_norm @ vals_arr
                var = np.sum(w_norm * ((vals_arr[None, :] - mu[:, None]) ** 2), axis=1)
                wmean[valid] = mu
                wstd[valid] = np.sqrt(np.maximum(var, 0.0))

        cols.append(wmean)
        cols.append(wstd)
        col_names.append(f"mix_wmean_{prop}")
        col_names.append(f"mix_wstd_{prop}")

    if not cols:
        return np.empty((n_samples, 0), dtype=np.float64), []

    return np.column_stack(cols).astype(np.float64), col_names


def augment_feature_matrix_with_descriptors(
    x_base: NDArray[np.float64],
    ingredient_col_indices: Sequence[int],
    ingredient_codes: Sequence[str],
    ingredient_properties: Mapping[str, Mapping[str, float]] | None,
    prop_names: Sequence[str] | None = None,
) -> tuple[NDArray[np.float64], list[str]]:
    """Append eligible mixture descriptors to ``x_base``, or return ``(x_base, [])`` unchanged."""
    if not ingredient_col_indices or not ingredient_codes or not ingredient_properties:
        return x_base, []

    if len(ingredient_col_indices) != len(ingredient_codes):
        raise ValueError(
            f"ingredient_col_indices length ({len(ingredient_col_indices)}) must match "
            f"ingredient_codes length ({len(ingredient_codes)})."
        )

    eligible = (
        resolve_eligible_mixture_properties(ingredient_codes, ingredient_properties)
        if prop_names is None
        else list(prop_names)
    )
    if not eligible:
        return x_base, []

    x_arr = np.asarray(x_base, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)

    shares_sub = x_arr[:, list(ingredient_col_indices)]
    desc_mat, desc_names = compute_mixture_descriptor_matrix(
        shares_sub,
        ingredient_codes,
        ingredient_properties,
        prop_names=eligible,
    )
    if desc_mat.shape[1] == 0:
        return x_base, []

    return np.hstack([x_arr, desc_mat]), desc_names
