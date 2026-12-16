"""Cold-Start Design of Experiments (DoE) with constrained Maximin Space-Filling."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from ml_core.contracts.errors import ComputeBackendError
from ml_core.formulation.constraints import (
    enumerate_feasible_active_subsets,
    sample_feasible_formulations,
    validate_candidate_constraints,
)
from ml_core.schemas.formulation import (
    DoeExperimentPoint,
    DoeRequest,
    DoeResponse,
    ProcessParamBoundsSchema,
    compute_cost_per_ton,
)

_ACTIVE_SHARE_EPS = 1e-6
_MIN_SPAN_EPS = 1e-6
_MAX_CORNER_PAIRS = 16


def _resolve_doe_process_bounds(
    bounds: Sequence[ProcessParamBoundsSchema],
) -> dict[str, tuple[float, float]]:
    """Resolve deterministic ``(lo, hi)`` bounds for Cold-Start DoE process parameters."""
    resolved: dict[str, tuple[float, float]] = {}
    for item in bounds:
        if item.min_value is not None and item.max_value is not None:
            lo, hi = float(item.min_value), float(item.max_value)
        elif item.min_value is not None:
            lo = hi = float(item.min_value)
        elif item.max_value is not None:
            lo = hi = float(item.max_value)
        else:
            lo, hi = 0.0, 1.0
        resolved[item.name] = (lo, hi)
    return resolved


def _generate_lhs_process_vectors(
    resolved_bounds: dict[str, tuple[float, float]],
    n_points: int,
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    """Generate stratified Latin-Hypercube process parameter dicts strictly within bounds."""
    if not resolved_bounds or n_points <= 0:
        return [{} for _ in range(n_points)]

    proc_names = list(resolved_bounds.keys())
    n_proc = len(proc_names)
    lhs_matrix = np.empty((n_points, n_proc), dtype=np.float64)

    for col_idx, name in enumerate(proc_names):
        lo, hi = resolved_bounds[name]
        if hi - lo <= 1e-12:
            lhs_matrix[:, col_idx] = lo
        else:
            strata = rng.permutation(n_points).astype(np.float64)
            u = (strata + rng.uniform(0.0, 1.0, size=n_points)) / float(n_points)
            raw_vals = lo + u * (hi - lo)
            lhs_matrix[:, col_idx] = np.clip(np.round(raw_vals, 4), lo, hi)

    return [
        {name: float(lhs_matrix[i, col_idx]) for col_idx, name in enumerate(proc_names)}
        for i in range(n_points)
    ]


def _generate_process_extreme_corners(
    resolved_bounds: dict[str, tuple[float, float]],
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    """Generate extreme corner process vectors (always including all-low and all-high)."""
    if not resolved_bounds:
        return []

    proc_names = list(resolved_bounds.keys())
    free_names = [
        name
        for name in proc_names
        if resolved_bounds[name][1] - resolved_bounds[name][0] > 1e-12
    ]
    if not free_names:
        return []

    corners: list[dict[str, float]] = []
    if len(free_names) <= 4:
        for bits in itertools.product((0, 1), repeat=len(free_names)):
            vec = {name: resolved_bounds[name][0] for name in proc_names}
            for f_name, bit in zip(free_names, bits, strict=True):
                vec[f_name] = float(resolved_bounds[f_name][bit])
            corners.append(vec)
    else:
        all_lo = {name: float(resolved_bounds[name][0]) for name in proc_names}
        all_hi = {name: float(resolved_bounds[name][1]) for name in proc_names}
        corners.append(all_lo)
        corners.append(all_hi)
        seen: set[tuple[float, ...]] = {
            tuple(all_lo[n] for n in proc_names),
            tuple(all_hi[n] for n in proc_names),
        }
        while len(corners) < _MAX_CORNER_PAIRS:
            bits_arr = rng.integers(0, 2, size=len(free_names))
            vec = {name: float(resolved_bounds[name][0]) for name in proc_names}
            for f_name, bit in zip(free_names, bits_arr, strict=True):
                vec[f_name] = float(resolved_bounds[f_name][int(bit)])
            key = tuple(vec[n] for n in proc_names)
            if key not in seen:
                seen.add(key)
                corners.append(vec)

    return corners


def _compute_space_filling_score(
    selected_z: NDArray[np.float64],
    min_pairwise_dist: float,
    mean_nn_dist: float,
    d_eff: int,
) -> float:
    """Compute a deterministic normalized space-filling quality score in ``[0.0, 1.0]``."""
    n_sel = int(selected_z.shape[0])
    if n_sel <= 1 or mean_nn_dist <= 1e-12:
        return 0.0

    dist_mat = cdist(selected_z, selected_z, metric="euclidean")
    diameter = float(np.max(dist_mat))
    if diameter <= 1e-12:
        return 0.0

    # Uniformity: ratio of worst-case gap to mean nearest-neighbor spacing (1.0 = perfectly even).
    uniformity = min(1.0, max(0.0, min_pairwise_dist / max(mean_nn_dist, 1e-12)))

    # Spread: ratio of mean nearest-neighbor spacing to theoretical packing spacing in d_eff dims.
    ref_spacing = diameter / max(1.0, float(n_sel) ** (1.0 / float(max(1, d_eff))))
    spread = min(1.0, max(0.0, mean_nn_dist / max(ref_spacing, 1e-12)))

    return round(float(min(1.0, max(0.0, 0.5 * uniformity + 0.5 * spread))), 4)


def generate_cold_start_doe(request: DoeRequest) -> DoeResponse:
    """Generate a constrained Maximin Space-Filling Cold-Start DoE experimental plan.

    Combines LP-feasible active-subset decomposition, Hit-and-Run polytope sampling,
    stratified Latin-Hypercube process parameter sampling (plus extreme corners),
    forbidden-pair branch representation, and greedy Maximin Euclidean selection.
    """
    feasible_subsets = enumerate_feasible_active_subsets(
        request.ingredients,
        request.forbidden_pairs,
        request.group_constraints,
        request.ratio_constraints,
    )

    pool_size = max(1400, request.n_experiments * 90)
    simplex_pool = sample_feasible_formulations(
        request.ingredients,
        request.forbidden_pairs,
        request.group_constraints,
        request.ratio_constraints,
        n_samples=pool_size,
        random_seed=request.random_seed,
    )

    resolved_proc_bounds = _resolve_doe_process_bounds(request.process_param_bounds)
    proc_names = list(resolved_proc_bounds.keys())
    has_free_proc = any(
        hi - lo > 1e-12 for lo, hi in resolved_proc_bounds.values()
    )

    # If the simplex polytope is degenerate (few unique points) but process parameters vary,
    # replicate simplex points across the pool so LHS can explore the process box richly.
    pool_shares: list[dict[str, float]] = list(simplex_pool)
    if has_free_proc and len(pool_shares) < pool_size:
        base_len = len(pool_shares)
        pool_shares = [simplex_pool[i % base_len] for i in range(pool_size)]

    rng = np.random.default_rng(request.random_seed + 1009)
    pool_proc = _generate_lhs_process_vectors(resolved_proc_bounds, len(pool_shares), rng)

    # Inject extreme process corners paired with diverse early simplex vertices/points.
    corners = _generate_process_extreme_corners(resolved_proc_bounds, rng)
    if corners and simplex_pool:
        n_base = len(simplex_pool)
        stride = max(1, n_base // max(len(corners), 1))
        for idx, corner_proc in enumerate(corners):
            pool_shares.append(simplex_pool[(idx * stride) % n_base])
            pool_proc.append(corner_proc)

    ingredient_codes = [ing.canonical_code for ing in request.ingredients]
    prices_map = {ing.canonical_code: float(ing.price_rub_per_kg) for ing in request.ingredients}

    # Build raw matrix [ingredient_shares, process_params] and normalize to [0, 1]^d.
    n_pool = len(pool_shares)
    n_ing = len(ingredient_codes)
    n_proc = len(proc_names)
    x_raw = np.empty((n_pool, n_ing + n_proc), dtype=np.float64)
    for i in range(n_pool):
        shares_i = pool_shares[i]
        proc_i = pool_proc[i]
        for j, code in enumerate(ingredient_codes):
            x_raw[i, j] = float(shares_i[code])
        for p_idx, p_name in enumerate(proc_names):
            x_raw[i, n_ing + p_idx] = float(proc_i[p_name])

    col_lo = np.min(x_raw, axis=0)
    col_hi = np.max(x_raw, axis=0)
    raw_span = col_hi - col_lo
    safe_span = np.maximum(raw_span, _MIN_SPAN_EPS)
    z_norm = np.where(raw_span[None, :] > _MIN_SPAN_EPS, (x_raw - col_lo) / safe_span, 0.0)

    # Identify forbidden-pair branches present in the candidate pool.
    conflict_codes = sorted(
        {
            code
            for pair in request.forbidden_pairs
            for code in (pair.ingredient_a_code, pair.ingredient_b_code)
            if code in prices_map
        }
    )
    branch_to_indices: dict[tuple[str, ...], list[int]] = {}
    point_branches: list[tuple[str, ...]] = []
    for i, shares_i in enumerate(pool_shares):
        sig = tuple(code for code in conflict_codes if shares_i.get(code, 0.0) > _ACTIVE_SHARE_EPS)
        point_branches.append(sig)
        branch_to_indices.setdefault(sig, []).append(i)

    target_n = min(request.n_experiments, n_pool)
    selected: list[int] = []
    selected_mask = np.zeros(n_pool, dtype=np.bool_)

    # 1. Start from the candidate closest to the normalized feasible centroid.
    z_centroid = np.mean(z_norm, axis=0)
    centroid_dists = np.linalg.norm(z_norm - z_centroid[None, :], axis=1)
    first_idx = int(np.argmin(centroid_dists))
    selected.append(first_idx)
    selected_mask[first_idx] = True

    min_dists = np.linalg.norm(z_norm - z_norm[first_idx : first_idx + 1], axis=1)
    min_dists[first_idx] = -1.0

    def _select_point(idx: int) -> None:
        selected.append(idx)
        selected_mask[idx] = True
        d_new = np.linalg.norm(z_norm - z_norm[idx : idx + 1], axis=1)
        np.minimum(min_dists, d_new, out=min_dists)
        min_dists[selected_mask] = -1.0

    # 2. Ensure every feasible forbidden-pair branch gets represented.
    if len(branch_to_indices) > 1:
        represented_branches: set[tuple[str, ...]] = {point_branches[first_idx]}
        for branch_sig in sorted(branch_to_indices.keys()):
            if branch_sig in represented_branches or len(selected) >= target_n:
                continue
            candidates = [idx for idx in branch_to_indices[branch_sig] if not selected_mask[idx]]
            if not candidates:
                continue
            best_branch_idx = max(candidates, key=lambda idx: (float(min_dists[idx]), -idx))
            _select_point(best_branch_idx)
            represented_branches.add(branch_sig)

    # 3. Greedy Maximin Space-Filling for remaining slots.
    while len(selected) < target_n:
        best_idx = int(np.argmax(min_dists))
        if float(min_dists[best_idx]) <= 1e-12:
            break
        _select_point(best_idx)

    # 4. Enforce strict constraint gate on every selected experiment.
    selected_z = z_norm[selected]
    n_sel = len(selected)
    if n_sel > 1:
        pair_dists = cdist(selected_z, selected_z, metric="euclidean")
        np.fill_diagonal(pair_dists, math.inf)
        nn_dists = np.min(pair_dists, axis=1)
        min_pairwise_distance = round(float(np.min(nn_dists)), 4)
        mean_nn_distance = round(float(np.mean(nn_dists)), 4)
    else:
        nn_dists = np.zeros(n_sel, dtype=np.float64)
        min_pairwise_distance = 0.0
        mean_nn_distance = 0.0

    # Effective free degrees of freedom (subtract 1 for simplex sum constraint if ingredients vary).
    free_ing_dims = int(np.sum(raw_span[:n_ing] > _MIN_SPAN_EPS))
    free_proc_dims = int(np.sum(raw_span[n_ing:] > _MIN_SPAN_EPS))
    d_eff = max(1, max(0, free_ing_dims - 1) + free_proc_dims)
    space_filling_score = _compute_space_filling_score(
        selected_z,
        min_pairwise_distance,
        mean_nn_distance,
        d_eff,
    )

    experiments: list[DoeExperimentPoint] = []
    for run_order, (pool_idx, nn_d) in enumerate(zip(selected, nn_dists, strict=True), start=1):
        shares_map = dict(pool_shares[pool_idx])
        proc_map = dict(pool_proc[pool_idx])
        violations = validate_candidate_constraints(
            shares_map,
            ingredients=request.ingredients,
            forbidden_pairs=request.forbidden_pairs,
            group_constraints=request.group_constraints,
            ratio_constraints=request.ratio_constraints,
            process_params=proc_map if request.process_param_bounds else None,
            process_param_bounds=request.process_param_bounds,
            simplex_tol=1e-4,
        )
        if violations:
            raise ComputeBackendError(
                f"Internal constraint gate failed on DoE run {run_order}: " + "; ".join(violations)
            )

        cost_val = round(float(compute_cost_per_ton(shares_map, prices_map)), 2)
        mass_sum = round(sum(shares_map.values()), 4)
        experiments.append(
            DoeExperimentPoint(
                run_order=run_order,
                experiment_code=f"{request.experiment_id_prefix}-{run_order:03d}",
                ingredient_shares=shares_map,
                mass_sum_pct=mass_sum,
                process_params=proc_map,
                cost_per_ton_rub=cost_val,
                min_dist_to_others=round(float(nn_d), 4),
            )
        )

    warnings: list[str] = []
    if len(experiments) < request.n_experiments:
        warnings.append(
            f"Допустимая область ограничений вырождена: удалось сгенерировать {len(experiments)} "
            f"уникальных опытов вместо запрошенных {request.n_experiments}."
        )
    if len(feasible_subsets) > 1 and conflict_codes:
        branch_counts: dict[tuple[str, ...], int] = {}
        for pool_idx in selected:
            sig = point_branches[pool_idx]
            branch_counts[sig] = branch_counts.get(sig, 0) + 1
        summary = ", ".join(
            f"{'+'.join(sig) if sig else 'none'}: {cnt}"
            for sig, cnt in sorted(branch_counts.items())
        )
        warnings.append(
            f"В плане DoE представлены все допустимые ветки взаимоисключающих ограничений "
            f"({summary})."
        )

    return DoeResponse(
        n_experiments=len(experiments),
        experiments=experiments,
        min_pairwise_distance=min_pairwise_distance,
        mean_nearest_neighbor_distance=mean_nn_distance,
        space_filling_score=space_filling_score,
        warnings=warnings,
    )
