"""Exact simplex, box, group, and forbidden-pair constraint solver for FormSynth Stage 3."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import null_space
from scipy.optimize import linprog

from ml_core.contracts.errors import ComputeBackendError
from ml_core.schemas.formulation import (
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    ProcessParamBoundsSchema,
    RatioConstraintSchema,
)

_BOX_TOL = 1e-6
_GROUP_TOL = 1e-5
_RATIO_LIN_TOL = 1e-5
_RATIO_VALIDATE_TOL = 1e-4
_FORBIDDEN_TOL = 1e-6
_PROC_TOL = 1e-6
_EQ_TOL = 1e-9
_RAY_SLOPE_EPS = 1e-12
_MAX_INDEPENDENT_SETS = 128
_ROUND_DECIMALS = 4
_ROUND_SCALE = 10**_ROUND_DECIMALS

AnchorRef = int | tuple[int, int, float] | None


def validate_candidate_constraints(
    shares: Mapping[str, float],
    *,
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    process_params: Mapping[str, float] | None = None,
    process_param_bounds: Sequence[ProcessParamBoundsSchema] = (),
    simplex_tol: float = 1e-3,
) -> list[str]:
    """Validate all hard domain invariants on a candidate formulation.

    Returns an empty list when the candidate satisfies every constraint.
    """
    violations: list[str] = []

    if not shares:
        return ["Candidate ingredient_shares must not be empty."]

    for code, val in shares.items():
        if not math.isfinite(val):
            violations.append(f"Ingredient '{code}' share is not finite ({val}).")
        elif val < -_BOX_TOL:
            violations.append(f"Ingredient '{code}' share is negative ({val:.6f}%).")

    total_sum = sum(float(v) for v in shares.values() if math.isfinite(v))
    if abs(total_sum - 100.0) > simplex_tol:
        violations.append(
            f"Simplex mass balance violated: sum={total_sum:.6f}% "
            f"(allowed 100.0 +/- {simplex_tol:.6f}%)."
        )

    for ing in ingredients:
        code = ing.canonical_code
        if code not in shares:
            violations.append(f"Missing required ingredient '{code}' in candidate shares.")
            continue
        val = float(shares[code])
        if not math.isfinite(val):
            continue
        if val < ing.min_pct - _BOX_TOL or val > ing.max_pct + _BOX_TOL:
            violations.append(
                f"Ingredient '{code}' share {val:.6f}% outside bounds "
                f"[{ing.min_pct:.4f}%, {ing.max_pct:.4f}%]."
            )

    for group in group_constraints:
        group_sum = sum(float(shares.get(code, 0.0)) for code in group.ingredient_codes)
        if group_sum < group.min_sum_pct - _GROUP_TOL or group_sum > group.max_sum_pct + _GROUP_TOL:
            violations.append(
                f"Group '{group.name}' sum {group_sum:.6f}% outside bounds "
                f"[{group.min_sum_pct:.4f}%, {group.max_sum_pct:.4f}%]."
            )

    for pair in forbidden_pairs:
        a_val = float(shares.get(pair.ingredient_a_code, 0.0))
        b_val = float(shares.get(pair.ingredient_b_code, 0.0))
        if a_val > _FORBIDDEN_TOL and b_val > _FORBIDDEN_TOL:
            violations.append(
                f"Forbidden pair violated: '{pair.ingredient_a_code}' ({a_val:.4f}%) and "
                f"'{pair.ingredient_b_code}' ({b_val:.4f}%) are both active."
            )

    for rc in ratio_constraints:
        num_val = float(shares.get(rc.numerator_code, 0.0))
        den_val = float(shares.get(rc.denominator_code, 0.0))
        if not (math.isfinite(num_val) and math.isfinite(den_val)):
            continue
        tol_rhs = _RATIO_VALIDATE_TOL * max(1.0, den_val)
        if rc.max_ratio is not None and (num_val - rc.max_ratio * den_val) > tol_rhs:
            ratio_str = (
                f"{num_val / den_val:.4f}" if den_val > _EQ_TOL else f"{num_val:.4f}/0"
            )
            violations.append(
                f"Ratio constraint '{rc.name}' violated: "
                f"{rc.numerator_code}/{rc.denominator_code} = {ratio_str} > max {rc.max_ratio:.4f}."
            )
        if rc.min_ratio is not None and (rc.min_ratio * den_val - num_val) > tol_rhs:
            ratio_str = (
                f"{num_val / den_val:.4f}" if den_val > _EQ_TOL else f"{num_val:.4f}/0"
            )
            violations.append(
                f"Ratio constraint '{rc.name}' violated: "
                f"{rc.numerator_code}/{rc.denominator_code} = {ratio_str} < min {rc.min_ratio:.4f}."
            )

    for bound in process_param_bounds:
        if process_params is None or bound.name not in process_params:
            violations.append(f"Missing process parameter '{bound.name}'.")
            continue
        p_val = float(process_params[bound.name])
        if not math.isfinite(p_val):
            violations.append(f"Process parameter '{bound.name}' is not finite ({p_val}).")
            continue
        if bound.min_value is not None and p_val < bound.min_value - _PROC_TOL:
            violations.append(
                f"Process parameter '{bound.name}'={p_val:.6f} below min {bound.min_value:.6f}."
            )
        if bound.max_value is not None and p_val > bound.max_value + _PROC_TOL:
            violations.append(
                f"Process parameter '{bound.name}'={p_val:.6f} above max {bound.max_value:.6f}."
            )

    return violations


def _build_active_lp_matrices(
    active_ingredients: Sequence[IngredientConstraintSchema],
    group_constraints: Sequence[GroupConstraintSchema],
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    list[tuple[float, float]],
    list[tuple[NDArray[np.float64], float, float]],
    list[tuple[NDArray[np.float64], float]],
    list[NDArray[np.float64]],
]:
    """Build HiGHS LP matrices in reduced active-ingredient coordinates."""
    m = len(active_ingredients)
    idx_map = {ing.canonical_code: i for i, ing in enumerate(active_ingredients)}

    a_eq = np.ones((1, m), dtype=np.float64)
    b_eq = np.array([100.0], dtype=np.float64)
    bounds = [(float(ing.min_pct), float(ing.max_pct)) for ing in active_ingredients]

    a_ub_rows: list[NDArray[np.float64]] = []
    b_ub_vals: list[float] = []
    group_specs: list[tuple[NDArray[np.float64], float, float]] = []
    ratio_ineq_specs: list[tuple[NDArray[np.float64], float]] = []
    ratio_eq_rows: list[NDArray[np.float64]] = []

    for group in group_constraints:
        row = np.zeros(m, dtype=np.float64)
        for code in group.ingredient_codes:
            if code in idx_map:
                row[idx_map[code]] = 1.0
        a_ub_rows.append(row)
        b_ub_vals.append(float(group.max_sum_pct))
        a_ub_rows.append(-row)
        b_ub_vals.append(-float(group.min_sum_pct))
        group_specs.append((row, float(group.min_sum_pct), float(group.max_sum_pct)))

    for rc in ratio_constraints:
        num_idx = idx_map.get(rc.numerator_code)
        den_idx = idx_map.get(rc.denominator_code)
        if num_idx is None and den_idx is None:
            continue
        is_exact_eq = (
            rc.min_ratio is not None
            and rc.max_ratio is not None
            and abs(float(rc.max_ratio) - float(rc.min_ratio)) <= _EQ_TOL
        )
        if rc.max_ratio is not None:
            u_row = np.zeros(m, dtype=np.float64)
            if num_idx is not None:
                u_row[num_idx] = 1.0
            if den_idx is not None:
                u_row[den_idx] = -float(rc.max_ratio)
            a_ub_rows.append(u_row)
            b_ub_vals.append(0.0)
            if is_exact_eq:
                ratio_eq_rows.append(u_row)
            else:
                ratio_ineq_specs.append((u_row, 0.0))
        if rc.min_ratio is not None:
            l_row = np.zeros(m, dtype=np.float64)
            if num_idx is not None:
                l_row[num_idx] = -1.0
            if den_idx is not None:
                l_row[den_idx] = float(rc.min_ratio)
            a_ub_rows.append(l_row)
            b_ub_vals.append(0.0)
            if not is_exact_eq:
                ratio_ineq_specs.append((l_row, 0.0))

    if a_ub_rows:
        a_ub: NDArray[np.float64] | None = np.vstack(a_ub_rows)
        b_ub: NDArray[np.float64] | None = np.asarray(b_ub_vals, dtype=np.float64)
    else:
        a_ub = None
        b_ub = None

    return a_eq, b_eq, a_ub, b_ub, bounds, group_specs, ratio_ineq_specs, ratio_eq_rows


def _solve_lp_point(
    c: NDArray[np.float64],
    a_eq: NDArray[np.float64],
    b_eq: NDArray[np.float64],
    a_ub: NDArray[np.float64] | None,
    b_ub: NDArray[np.float64] | None,
    bounds: Sequence[tuple[float, float]],
) -> NDArray[np.float64] | None:
    """Solve a single HiGHS LP inside the active simplex polytope."""
    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=list(bounds),
        method="highs",
    )
    if not res.success or res.x is None:
        return None
    sol = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(sol)):
        return None
    return sol


def _maximal_independent_sets(
    nodes: Sequence[str],
    adjacency: Mapping[str, set[str]],
    *,
    max_sets: int = _MAX_INDEPENDENT_SETS,
) -> list[set[str]]:
    """Enumerate maximal independent sets via Bron-Kerbosch with pivoting on complement."""
    node_set = set(nodes)
    # Complement adjacency: u and v are adjacent in complement iff they do NOT conflict.
    comp_adj: dict[str, set[str]] = {
        u: (node_set - {u} - adjacency.get(u, set())) for u in nodes
    }
    results: list[set[str]] = []

    def _bron_kerbosch(r_set: set[str], p_set: set[str], x_set: set[str]) -> None:
        if len(results) >= max_sets:
            return
        if not p_set and not x_set:
            results.append(set(r_set))
            return
        union_px = p_set | x_set
        # Deterministic pivot choosing node with largest degree in complement graph.
        pivot = max(union_px, key=lambda u: (len(comp_adj[u] & p_set), u))
        candidates = sorted(p_set - comp_adj[pivot])
        for v in candidates:
            if len(results) >= max_sets:
                return
            _bron_kerbosch(
                r_set | {v},
                p_set & comp_adj[v],
                x_set & comp_adj[v],
            )
            p_set.remove(v)
            x_set.add(v)

    _bron_kerbosch(set(), set(nodes), set())
    return results


def enumerate_feasible_active_subsets(
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
) -> list[tuple[str, ...]]:
    """Decompose forbidden pairs into LP-feasible maximal active ingredient subsets.

    Raises ``ComputeBackendError`` if no subset can satisfy the simplex, box,
    group, and forbidden-pair constraints simultaneously.
    """
    if not ingredients:
        raise ComputeBackendError("At least one ingredient constraint is required.")

    ing_by_code = {ing.canonical_code: ing for ing in ingredients}
    if len(ing_by_code) != len(ingredients):
        raise ComputeBackendError("Duplicate ingredient canonical_code values found.")

    ordered_codes = [ing.canonical_code for ing in ingredients]
    adjacency: dict[str, set[str]] = {code: set() for code in ordered_codes}

    for pair in forbidden_pairs:
        a = pair.ingredient_a_code
        b = pair.ingredient_b_code
        if a in ing_by_code and b in ing_by_code:
            adjacency[a].add(b)
            adjacency[b].add(a)

    # Check direct conflict between mandatory (min_pct > 0) ingredients.
    for a, neighbors in adjacency.items():
        if ing_by_code[a].min_pct > _EQ_TOL:
            for b in neighbors:
                if ing_by_code[b].min_pct > _EQ_TOL:
                    raise ComputeBackendError(
                        f"Infeasible constraints: forbidden pair ('{a}', '{b}') cannot both "
                        f"have min_pct > 0 ({ing_by_code[a].min_pct}%, {ing_by_code[b].min_pct}%)."
                    )

    mandatory_conflict = {
        code for code in ordered_codes if adjacency[code] and ing_by_code[code].min_pct > _EQ_TOL
    }
    excluded_by_mandatory: set[str] = set()
    for code in mandatory_conflict:
        excluded_by_mandatory.update(adjacency[code])

    unconstrained_nodes = {code for code in ordered_codes if not adjacency[code]}
    branch_nodes = [
        code
        for code in ordered_codes
        if code not in unconstrained_nodes
        and code not in mandatory_conflict
        and code not in excluded_by_mandatory
    ]

    branch_adj: dict[str, set[str]] = {
        u: adjacency[u].intersection(branch_nodes) for u in branch_nodes
    }
    mis_list = _maximal_independent_sets(branch_nodes, branch_adj) if branch_nodes else [set()]

    feasible_subsets: list[tuple[str, ...]] = []
    seen_subsets: set[tuple[str, ...]] = set()

    for mis in mis_list:
        active_set = unconstrained_nodes | mandatory_conflict | mis
        active_tuple = tuple(code for code in ordered_codes if code in active_set)
        if not active_tuple or active_tuple in seen_subsets:
            continue
        seen_subsets.add(active_tuple)

        # Ensure every excluded ingredient has min_pct == 0.
        if any(
            ing_by_code[code].min_pct > _EQ_TOL
            for code in ordered_codes
            if code not in active_set
        ):
            continue

        active_ings = [ing_by_code[code] for code in active_tuple]
        a_eq, b_eq, a_ub, b_ub, bounds, _, _, _ = _build_active_lp_matrices(
            active_ings, group_constraints, ratio_constraints
        )
        probe = _solve_lp_point(
            np.zeros(len(active_ings), dtype=np.float64),
            a_eq,
            b_eq,
            a_ub,
            b_ub,
            bounds,
        )
        if probe is not None:
            feasible_subsets.append(active_tuple)

    if not feasible_subsets:
        min_sum = sum(ing.min_pct for ing in ingredients)
        max_sum = sum(ing.max_pct for ing in ingredients)
        raise ComputeBackendError(
            "Infeasible formulation constraints: no active ingredient subset satisfies "
            "sum(x_i)=100%, ingredient bounds, group constraints, ratio constraints, "
            "and forbidden pairs "
            f"(sum(min_pct)={min_sum:.3f}%, sum(max_pct)={max_sum:.3f}%, "
            f"n_groups={len(group_constraints)}, n_ratios={len(ratio_constraints)}, "
            f"n_forbidden_pairs={len(forbidden_pairs)})."
        )

    return feasible_subsets


def _is_active_point_feasible(
    z: NDArray[np.float64],
    lows: NDArray[np.float64],
    highs: NDArray[np.float64],
    group_specs: Sequence[tuple[NDArray[np.float64], float, float]],
    ratio_ineq_specs: Sequence[tuple[NDArray[np.float64], float]] = (),
    ratio_eq_rows: Sequence[NDArray[np.float64]] = (),
    *,
    tol: float = 1e-6,
) -> bool:
    """Check whether active-coordinate vector z lies inside the polytope."""
    if abs(float(np.sum(z)) - 100.0) > max(tol, 1e-5):
        return False
    if bool(np.any(z < lows - tol)) or bool(np.any(z > highs + tol)):
        return False
    for row, g_min, g_max in group_specs:
        g_val = float(np.dot(row, z))
        if g_val < g_min - _GROUP_TOL or g_val > g_max + _GROUP_TOL:
            return False
    for row, rhs in ratio_ineq_specs:
        if float(np.dot(row, z)) > rhs + _RATIO_LIN_TOL:
            return False
    return all(abs(float(np.dot(eq_row, z))) <= _RATIO_LIN_TOL for eq_row in ratio_eq_rows)


def _l1_project_onto_polytope(
    target: NDArray[np.float64],
    a_eq: NDArray[np.float64],
    b_eq: NDArray[np.float64],
    a_ub: NDArray[np.float64] | None,
    b_ub: NDArray[np.float64] | None,
    bounds: Sequence[tuple[float, float]],
) -> NDArray[np.float64] | None:
    """Project an anchor vector onto the active polytope by minimizing L1 distance via LP."""
    m = int(target.shape[0])
    # Variables: [z_0..z_{m-1}, t_0..t_{m-1}] with -t_j <= z_j - target_j <= t_j.
    c = np.concatenate([np.zeros(m, dtype=np.float64), np.ones(m, dtype=np.float64)])
    a_eq_ext = np.hstack([a_eq, np.zeros((a_eq.shape[0], m), dtype=np.float64)])

    eye_m = np.eye(m, dtype=np.float64)
    l1_a = np.vstack(
        [
            np.hstack([eye_m, -eye_m]),
            np.hstack([-eye_m, -eye_m]),
        ]
    )
    l1_b = np.concatenate([target, -target])

    if a_ub is not None and b_ub is not None:
        grp_a = np.hstack([a_ub, np.zeros((a_ub.shape[0], m), dtype=np.float64)])
        full_a_ub = np.vstack([grp_a, l1_a])
        full_b_ub = np.concatenate([b_ub, l1_b])
    else:
        full_a_ub = l1_a
        full_b_ub = l1_b

    ext_bounds = list(bounds) + [(0.0, None)] * m
    res = linprog(
        c=c,
        A_ub=full_a_ub,
        b_ub=full_b_ub,
        A_eq=a_eq_ext,
        b_eq=b_eq,
        bounds=ext_bounds,
        method="highs",
    )
    if not res.success or res.x is None:
        return None
    return np.asarray(res.x[:m], dtype=np.float64)


def _ray_bounds(
    z: NDArray[np.float64],
    direction: NDArray[np.float64],
    lows: NDArray[np.float64],
    highs: NDArray[np.float64],
    free_box_mask: NDArray[np.bool_],
    ineq_groups: Sequence[tuple[NDArray[np.float64], float, float]],
    ratio_ineq_specs: Sequence[tuple[NDArray[np.float64], float]] = (),
) -> tuple[float, float]:
    """Compute exact analytical [t_min, t_max] along ray z + t * direction."""
    t_min = -math.inf
    t_max = math.inf

    for j in range(int(z.shape[0])):
        if not free_box_mask[j]:
            continue
        slope = float(direction[j])
        if abs(slope) <= _RAY_SLOPE_EPS:
            continue
        lo_t = (float(lows[j]) - float(z[j])) / slope
        hi_t = (float(highs[j]) - float(z[j])) / slope
        if slope > 0.0:
            t_min = max(t_min, lo_t)
            t_max = min(t_max, hi_t)
        else:
            t_min = max(t_min, hi_t)
            t_max = min(t_max, lo_t)

    for row, g_min, g_max in ineq_groups:
        slope = float(np.dot(row, direction))
        if abs(slope) <= _RAY_SLOPE_EPS:
            continue
        cur = float(np.dot(row, z))
        lo_t = (g_min - cur) / slope
        hi_t = (g_max - cur) / slope
        if slope > 0.0:
            t_min = max(t_min, lo_t)
            t_max = min(t_max, hi_t)
        else:
            t_min = max(t_min, hi_t)
            t_max = min(t_max, lo_t)

    for row, rhs in ratio_ineq_specs:
        slope = float(np.dot(row, direction))
        if abs(slope) <= _RAY_SLOPE_EPS:
            continue
        cur = float(np.dot(row, z))
        bound_t = (rhs - cur) / slope
        if slope > 0.0:
            t_max = min(t_max, bound_t)
        else:
            t_min = max(t_min, bound_t)

    if not math.isfinite(t_min) or not math.isfinite(t_max):
        return 0.0, 0.0
    return t_min, t_max


def _round_active_vector_exact(
    z: NDArray[np.float64],
    lows: NDArray[np.float64],
    highs: NDArray[np.float64],
    group_specs: Sequence[tuple[NDArray[np.float64], float, float]],
    ratio_ineq_specs: Sequence[tuple[NDArray[np.float64], float]] = (),
    ratio_eq_rows: Sequence[NDArray[np.float64]] = (),
) -> NDArray[np.float64]:
    """Round active shares to 4 decimals while preserving exact 100.0000% sum and bounds."""
    m = int(z.shape[0])
    r = np.clip(np.round(z, _ROUND_DECIMALS), lows, highs)

    # Integer units of 1e-4 to avoid binary floating-point drift.
    target_units = 100 * _ROUND_SCALE
    r_units = np.rint(r * _ROUND_SCALE).astype(np.int64)
    delta_units = int(target_units - int(np.sum(r_units)))

    for _ in range(max(4 * m, 32)):
        if delta_units == 0:
            break
        r_cur = r_units.astype(np.float64) / _ROUND_SCALE

        if delta_units > 0:
            best_j = -1
            best_slack = 0
            for j in range(m):
                slack_float = float(highs[j]) - float(r_cur[j])
                for row, _g_min, g_max in group_specs:
                    if row[j] > 0.5:
                        g_sum = float(np.dot(row, r_cur))
                        slack_float = min(slack_float, g_max - g_sum)
                for row, rhs in ratio_ineq_specs:
                    coef = float(row[j])
                    if coef > 1e-9:
                        slack_float = min(slack_float, (rhs - float(np.dot(row, r_cur))) / coef)
                slack_units = int(math.floor(slack_float * _ROUND_SCALE + 1e-9))
                if slack_units > best_slack:
                    best_slack = slack_units
                    best_j = j
            if best_j < 0 or best_slack <= 0:
                break
            step = min(delta_units, best_slack)
            r_units[best_j] += step
            delta_units -= step
        else:
            need = -delta_units
            best_j = -1
            best_slack = 0
            for j in range(m):
                slack_float = float(r_cur[j]) - float(lows[j])
                for row, g_min, _g_max in group_specs:
                    if row[j] > 0.5:
                        g_sum = float(np.dot(row, r_cur))
                        slack_float = min(slack_float, g_sum - g_min)
                for row, rhs in ratio_ineq_specs:
                    coef = float(row[j])
                    if coef < -1e-9:
                        slack_float = min(slack_float, (rhs - float(np.dot(row, r_cur))) / (-coef))
                slack_units = int(math.floor(slack_float * _ROUND_SCALE + 1e-9))
                if slack_units > best_slack:
                    best_slack = slack_units
                    best_j = j
            if best_j < 0 or best_slack <= 0:
                break
            step = min(need, best_slack)
            r_units[best_j] -= step
            delta_units += step

    candidate = np.asarray(r_units.astype(np.float64) / _ROUND_SCALE, dtype=np.float64)
    if _is_active_point_feasible(
        candidate, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows, tol=1e-6
    ) and (abs(float(np.sum(candidate)) - 100.0) <= 1e-4):
        return candidate

    # Fallback: preserve exact continuous LP/Hit-and-Run point clipped safely inside box bounds.
    fallback = np.asarray(np.clip(z, lows, highs), dtype=np.float64)
    return fallback


def _sample_single_active_polytope(
    active_ingredients: Sequence[IngredientConstraintSchema],
    group_constraints: Sequence[GroupConstraintSchema],
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    *,
    historical_shares: Sequence[Mapping[str, float]],
    n_target: int,
    rng: np.random.Generator,
) -> list[tuple[NDArray[np.float64], AnchorRef]]:
    """Sample strictly feasible points with optional paired historical anchor indices."""
    m = len(active_ingredients)
    active_codes = [ing.canonical_code for ing in active_ingredients]
    lows = np.asarray([float(ing.min_pct) for ing in active_ingredients], dtype=np.float64)
    highs = np.asarray([float(ing.max_pct) for ing in active_ingredients], dtype=np.float64)
    prices = np.asarray(
        [float(ing.price_rub_per_kg) for ing in active_ingredients], dtype=np.float64
    )

    a_eq, b_eq, a_ub, b_ub, bounds, group_specs, ratio_ineq_specs, ratio_eq_rows = (
        _build_active_lp_matrices(active_ingredients, group_constraints, ratio_constraints)
    )

    # 1. Collect LP vertices along cost, coordinate axes, and random directions.
    vertices: list[NDArray[np.float64]] = []
    directions: list[NDArray[np.float64]] = [prices, -prices]
    for j in range(m):
        e_j = np.zeros(m, dtype=np.float64)
        e_j[j] = 1.0
        directions.append(e_j)
        directions.append(-e_j)
    n_rand_lp = min(24, max(8, 2 * m))
    for _ in range(n_rand_lp):
        directions.append(rng.normal(0.0, 1.0, size=m))

    for c_vec in directions:
        sol = _solve_lp_point(c_vec, a_eq, b_eq, a_ub, b_ub, bounds)
        if sol is not None:
            vertices.append(sol)

    if not vertices:
        return []

    vertex_arr = np.vstack(vertices)
    centroid = np.mean(vertex_arr, axis=0)

    # 2. Build null space of active equalities for exact Hit-and-Run steps.
    eq_rows: list[NDArray[np.float64]] = [np.ones(m, dtype=np.float64)]
    free_box_mask = (highs - lows) > _EQ_TOL
    for j in range(m):
        if not free_box_mask[j]:
            e_j = np.zeros(m, dtype=np.float64)
            e_j[j] = 1.0
            eq_rows.append(e_j)

    ineq_groups: list[tuple[NDArray[np.float64], float, float]] = []
    for row, g_min, g_max in group_specs:
        if g_max - g_min <= _EQ_TOL:
            eq_rows.append(row)
        else:
            ineq_groups.append((row, g_min, g_max))
    for r_eq in ratio_eq_rows:
        eq_rows.append(r_eq)

    basis = null_space(np.vstack(eq_rows))
    eff_dim = int(basis.shape[1])

    raw_points: list[tuple[NDArray[np.float64], AnchorRef]] = [(v, None) for v in vertices]
    raw_points.append((centroid, None))

    if eff_dim == 0 or float(np.max(np.ptp(vertex_arr, axis=0))) <= 1e-8:
        return [
            (
                _round_active_vector_exact(
                    centroid, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows
                ),
                None,
            )
        ]

    # 3. Convex combinations of LP vertices (intensively cover cost & extreme trade-offs).
    n_conv = min(max(24, n_target // 6), len(vertices) * 4)
    min_cost_vertex = vertices[0]
    for _ in range(n_conv):
        if rng.random() < 0.45:
            other = vertices[int(rng.integers(0, len(vertices)))]
            lam = float(rng.uniform(0.05, 0.95))
            raw_points.append((lam * min_cost_vertex + (1.0 - lam) * other, None))
        else:
            k_pick = min(len(vertices), int(rng.integers(2, min(5, len(vertices)) + 1)))
            chosen = rng.choice(len(vertices), size=k_pick, replace=False)
            weights = rng.dirichlet(np.ones(k_pick, dtype=np.float64))
            raw_points.append((weights @ vertex_arr[chosen], None))

    # 4. Local feasible perturbations & convex interpolations around historical batches
    #    (preserving paired sample indices for coherent composition+process exploration).
    hist_anchors: list[tuple[NDArray[np.float64], int]] = []
    seen_anchor_vecs: set[tuple[float, ...]] = set()
    max_hist_anchors = min(len(historical_shares), 45)
    if historical_shares:
        indices = np.linspace(0, len(historical_shares) - 1, max_hist_anchors, dtype=int)
        for idx in indices:
            orig_idx = int(idx)
            h = historical_shares[orig_idx]
            vec = np.asarray([float(h.get(code, 0.0)) for code in active_codes], dtype=np.float64)
            anchor_vec: NDArray[np.float64] | None = None
            if _is_active_point_feasible(
                vec, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows, tol=1e-5
            ):
                anchor_vec = vec
            else:
                proj = _l1_project_onto_polytope(vec, a_eq, b_eq, a_ub, b_ub, bounds)
                if proj is not None and _is_active_point_feasible(
                    proj, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows, tol=1e-5
                ):
                    anchor_vec = proj
            if anchor_vec is not None:
                a_key = tuple(round(float(v), 4) for v in anchor_vec)
                if a_key not in seen_anchor_vecs:
                    seen_anchor_vecs.add(a_key)
                    hist_anchors.append((anchor_vec, orig_idx))

    # 4a. Pairwise convex combinations of feasible historical anchors stay strictly inside both
    #     the polytope and the historical DOE convex hull (preserving IN_DOMAIN subspace).
    if len(hist_anchors) >= 2:
        n_hist_conv = min(max(40, n_target // 6), len(hist_anchors) * (len(hist_anchors) - 1) * 2)
        for _ in range(n_hist_conv):
            i_a = int(rng.integers(0, len(hist_anchors)))
            i_b = int(rng.integers(0, len(hist_anchors) - 1))
            if i_b >= i_a:
                i_b += 1
            vec_a, idx_a = hist_anchors[i_a]
            vec_b, idx_b = hist_anchors[i_b]
            lam = float(rng.uniform(0.10, 0.90))
            raw_points.append((lam * vec_a + (1.0 - lam) * vec_b, (idx_a, idx_b, lam)))

    n_local_budget = min(max(0, n_target // 4), len(hist_anchors) * 8)
    if hist_anchors and n_local_budget > 0:
        per_anchor = max(1, n_local_budget // len(hist_anchors))
        for anchor, orig_idx in hist_anchors:
            raw_points.append((anchor, orig_idx))
            cur = anchor.copy()
            for _ in range(per_anchor):
                w = rng.normal(0.0, 1.0, size=eff_dim)
                d = basis @ w
                norm = float(np.linalg.norm(d))
                if norm <= _RAY_SLOPE_EPS:
                    continue
                d = d / norm
                t_min, t_max = _ray_bounds(
                    cur, d, lows, highs, free_box_mask, ineq_groups, ratio_ineq_specs
                )
                if t_max > t_min + 1e-12:
                    # Short local radius around historical neighborhood.
                    radius = float(rng.uniform(1.0, 8.0))
                    lo_step = max(t_min, -radius)
                    hi_step = min(t_max, radius)
                    if hi_step > lo_step + 1e-12:
                        step = float(rng.uniform(lo_step, hi_step))
                        cur = cur + step * d
                        raw_points.append((cur.copy(), orig_idx))

    # 5. Global Hit-and-Run walk from interior centroid to uniformly fill polytope P_k.
    cur_z = centroid.copy()
    n_hit_and_run = max(n_target - len(raw_points) + 40, n_target // 2)
    burn_in = 16
    thin = 2

    for step_idx in range(burn_in + n_hit_and_run * thin):
        w = rng.normal(0.0, 1.0, size=eff_dim)
        d = basis @ w
        norm = float(np.linalg.norm(d))
        if norm <= _RAY_SLOPE_EPS:
            continue
        d = d / norm
        t_min, t_max = _ray_bounds(
            cur_z, d, lows, highs, free_box_mask, ineq_groups, ratio_ineq_specs
        )
        if t_max > t_min + 1e-12:
            step = float(rng.uniform(t_min, t_max))
            cur_z = cur_z + step * d
        else:
            # Nudging toward centroid recovers interior slack if walk hits a sharp corner.
            cur_z = 0.98 * cur_z + 0.02 * centroid

        if step_idx % 50 == 49 and abs(float(np.sum(cur_z)) - 100.0) > 1e-9:
            cur_z = 0.999 * cur_z + 0.001 * centroid

        if step_idx >= burn_in and (step_idx - burn_in) % thin == 0:
            raw_points.append((cur_z.copy(), None))

    rounded_points = [
        (
            _round_active_vector_exact(
                pt, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows
            ),
            anchor_idx,
        )
        for pt, anchor_idx in raw_points
    ]
    return rounded_points


def sample_feasible_formulations_with_anchors(
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    *,
    historical_shares: Sequence[Mapping[str, float]] = (),
    n_samples: int = 1600,
    random_seed: int = 42,
) -> list[tuple[dict[str, float], AnchorRef]]:
    """Sample strictly feasible formulations paired with their historical anchor reference."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    feasible_subsets = enumerate_feasible_active_subsets(
        ingredients,
        forbidden_pairs,
        group_constraints,
        ratio_constraints,
    )
    ing_by_code = {ing.canonical_code: ing for ing in ingredients}
    all_codes = [ing.canonical_code for ing in ingredients]
    rng = np.random.default_rng(random_seed)

    per_subset = max(16, math.ceil(n_samples / len(feasible_subsets)))
    subset_buckets: list[list[tuple[dict[str, float], AnchorRef]]] = []

    for active_tuple in feasible_subsets:
        active_ings = [ing_by_code[code] for code in active_tuple]
        active_points = _sample_single_active_polytope(
            active_ings,
            group_constraints,
            ratio_constraints,
            historical_shares=historical_shares,
            n_target=per_subset,
            rng=rng,
        )

        seen_keys: set[tuple[float, ...]] = set()
        valid_bucket: list[tuple[dict[str, float], AnchorRef]] = []
        for vec, anchor_idx in active_points:
            shares: dict[str, float] = {code: 0.0 for code in all_codes}
            for code, val in zip(active_tuple, vec, strict=True):
                shares[code] = float(val)

            violations = validate_candidate_constraints(
                shares,
                ingredients=ingredients,
                forbidden_pairs=forbidden_pairs,
                group_constraints=group_constraints,
                ratio_constraints=ratio_constraints,
                simplex_tol=1e-4,
            )
            if violations:
                continue

            key = tuple(round(shares[code], _ROUND_DECIMALS) for code in all_codes)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            valid_bucket.append((shares, anchor_idx))
            if len(valid_bucket) >= per_subset:
                break

        if valid_bucket:
            subset_buckets.append(valid_bucket)

    if not subset_buckets:
        raise ComputeBackendError(
            "Unable to sample any strictly feasible formulation satisfying all constraints."
        )

    # Interleave across all feasible active subsets so every branch is represented.
    merged: list[tuple[dict[str, float], AnchorRef]] = []
    max_len = max(len(bucket) for bucket in subset_buckets)
    for pos in range(max_len):
        for bucket in subset_buckets:
            if pos < len(bucket):
                merged.append(bucket[pos])
                if len(merged) >= n_samples:
                    return merged
    return merged


def sample_feasible_formulations(
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    *,
    historical_shares: Sequence[Mapping[str, float]] = (),
    n_samples: int = 1600,
    random_seed: int = 42,
) -> list[dict[str, float]]:
    """Sample strictly feasible formulations across all LP-feasible active subsets.

    Every returned formulation satisfies:
    - ``abs(sum(x_i) - 100.0) <= 1e-3`` (and typically ``<= 1e-4``)
    - ``min_pct <= x_i <= max_pct`` for every ingredient
    - ``min_sum_pct <= sum(group) <= max_sum_pct`` for every group constraint
    - ``min_ratio <= A / B <= max_ratio`` for every ratio constraint
    - no forbidden pair ever has both ingredients active (``> 0``)
    """
    paired = sample_feasible_formulations_with_anchors(
        ingredients,
        forbidden_pairs,
        group_constraints,
        ratio_constraints,
        historical_shares=historical_shares,
        n_samples=n_samples,
        random_seed=random_seed,
    )
    return [shares for shares, _ in paired]


def resolve_process_param_bounds(
    historical_samples: Sequence[FormulationSampleSchema],
    explicit_bounds: Sequence[ProcessParamBoundsSchema] = (),
) -> dict[str, tuple[float, float]]:
    """Resolve deterministic ``(min_value, max_value)`` bounds for all process parameters."""
    explicit_map = {bound.name: bound for bound in explicit_bounds}
    all_names = sorted(
        set(explicit_map.keys()).union(
            *(sample.process_params.keys() for sample in historical_samples)
        )
    )

    resolved: dict[str, tuple[float, float]] = {}
    for name in all_names:
        observed = [
            float(val)
            for sample in historical_samples
            if (val := sample.process_params.get(name)) is not None and math.isfinite(val)
        ]
        bound = explicit_map.get(name)
        if bound is not None and bound.min_value is not None:
            lo = float(bound.min_value)
        elif observed:
            lo = min(observed)
        elif bound is not None and bound.max_value is not None:
            lo = float(bound.max_value)
        else:
            lo = 0.0

        if bound is not None and bound.max_value is not None:
            hi = float(bound.max_value)
        elif observed:
            hi = max(observed)
        else:
            hi = lo

        if lo > hi + _PROC_TOL:
            raise ComputeBackendError(
                f"Infeasible bounds for process parameter '{name}': min={lo} > max={hi}."
            )
        if lo > hi:
            mid = 0.5 * (lo + hi)
            lo, hi = mid, mid
        resolved[name] = (lo, hi)

    return resolved


def sample_process_params(
    resolved_bounds: Mapping[str, tuple[float, float]],
    *,
    historical_samples: Sequence[FormulationSampleSchema],
    n_samples: int,
    random_seed: int = 42,
    anchor_indices: Sequence[AnchorRef] | None = None,
) -> list[dict[str, float]]:
    """Sample process parameter dictionaries strictly within resolved ``[min, max]`` bounds.

    When ``anchor_indices`` is provided, candidates anchored around a specific historical
    formulation perturb that paired historical sample's ``process_params`` locally instead
    of pairing with uncorrelated process vectors.
    """
    if not resolved_bounds:
        return [{} for _ in range(n_samples)]

    rng = np.random.default_rng(random_seed)
    names = list(resolved_bounds.keys())
    observed_by_name: dict[str, list[float]] = {
        name: [
            float(val)
            for sample in historical_samples
            if (val := sample.process_params.get(name)) is not None and math.isfinite(val)
        ]
        for name in names
    }
    medians_by_name: dict[str, float] = {
        name: (
            float(np.median(observed_by_name[name]))
            if observed_by_name[name]
            else 0.5 * (resolved_bounds[name][0] + resolved_bounds[name][1])
        )
        for name in names
    }

    samples: list[dict[str, float]] = []
    n_hist = len(historical_samples)
    seen_anchors: set[int] = set()

    for i in range(n_samples):
        anchor_ref: AnchorRef = (
            anchor_indices[i]
            if (anchor_indices is not None and i < len(anchor_indices))
            else None
        )
        row: dict[str, float] = {}

        if isinstance(anchor_ref, tuple):
            idx_a, idx_b, lam = anchor_ref
            proc_a = historical_samples[idx_a].process_params if 0 <= idx_a < n_hist else {}
            proc_b = historical_samples[idx_b].process_params if 0 <= idx_b < n_hist else {}
            for name in names:
                lo, hi = resolved_bounds[name]
                if hi - lo <= _EQ_TOL:
                    val = lo
                else:
                    raw_a = proc_a.get(name)
                    raw_b = proc_b.get(name)
                    val_a = (
                        float(raw_a)
                        if (raw_a is not None and math.isfinite(raw_a))
                        else medians_by_name[name]
                    )
                    val_b = (
                        float(raw_b)
                        if (raw_b is not None and math.isfinite(raw_b))
                        else medians_by_name[name]
                    )
                    val = lam * val_a + (1.0 - lam) * val_b
                row[name] = float(np.clip(round(val, 2), lo, hi))
        elif isinstance(anchor_ref, int) and 0 <= anchor_ref < n_hist:
            paired_proc = historical_samples[anchor_ref].process_params
            is_first_for_anchor = anchor_ref not in seen_anchors
            seen_anchors.add(anchor_ref)
            for name in names:
                lo, hi = resolved_bounds[name]
                if hi - lo <= _EQ_TOL:
                    val = lo
                else:
                    raw_paired = paired_proc.get(name)
                    base_val = (
                        float(raw_paired)
                        if (raw_paired is not None and math.isfinite(raw_paired))
                        else medians_by_name[name]
                    )
                    if is_first_for_anchor:
                        # Keep the exact paired historical process regime on the unperturbed anchor.
                        val = base_val
                    else:
                        spread = 0.08 * (hi - lo)
                        val = base_val + float(rng.normal(0.0, spread))
                row[name] = float(np.clip(round(val, 2), lo, hi))
        else:
            # Global candidate: jointly draw a coherent historical process vector (50%) or uniform.
            use_joint_hist = n_hist > 0 and (i == 0 or rng.random() < 0.50)
            chosen_hist_proc = (
                historical_samples[int(rng.integers(0, n_hist))].process_params
                if (use_joint_hist and i > 0)
                else None
            )
            for name in names:
                lo, hi = resolved_bounds[name]
                if hi - lo <= _EQ_TOL:
                    val = lo
                elif i == 0 and observed_by_name[name]:
                    val = medians_by_name[name]
                elif chosen_hist_proc is not None:
                    raw_v = chosen_hist_proc.get(name)
                    anchor = (
                        float(raw_v)
                        if (raw_v is not None and math.isfinite(raw_v))
                        else medians_by_name[name]
                    )
                    spread = 0.10 * (hi - lo)
                    val = anchor + float(rng.normal(0.0, spread))
                else:
                    val = float(rng.uniform(lo, hi))
                row[name] = float(np.clip(round(val, 2), lo, hi))

        samples.append(row)

    return samples


def refine_feasible_formulations(
    seed_candidates: Sequence[tuple[Mapping[str, float], Mapping[str, float]]],
    *,
    ingredients: Sequence[IngredientConstraintSchema],
    forbidden_pairs: Sequence[ForbiddenPairSchema] = (),
    group_constraints: Sequence[GroupConstraintSchema] = (),
    ratio_constraints: Sequence[RatioConstraintSchema] = (),
    resolved_proc_bounds: Mapping[str, tuple[float, float]] | None = None,
    n_samples: int = 600,
    step_radius_pct: float = 4.0,
    proc_step_ratio: float = 0.08,
    random_seed: int = 42,
    existing_keys: set[tuple[float, ...]] | None = None,
) -> list[tuple[dict[str, float], dict[str, float]]]:
    """Generate local shrinking-radius simplex refinements around top Pareto/feasible seeds.

    Every generated candidate stays strictly inside its seed's LP-feasible active polytope:
    - ``abs(sum(x_i) - 100.0) <= 1e-4``
    - ``min_pct <= x_i <= max_pct``
    - ``min_sum_pct <= sum(group) <= max_sum_pct``
    - ``min_ratio <= A / B <= max_ratio``
    - zero forbidden-pair violations (inactive ingredients stay strictly ``0.0``)
    - process parameters clipped strictly within ``resolved_proc_bounds``
    """
    if n_samples < 1 or not seed_candidates:
        return []

    feasible_subsets = enumerate_feasible_active_subsets(
        ingredients,
        forbidden_pairs,
        group_constraints,
        ratio_constraints,
    )
    ing_by_code = {ing.canonical_code: ing for ing in ingredients}
    all_codes = [ing.canonical_code for ing in ingredients]
    proc_bounds_map: Mapping[str, tuple[float, float]] = resolved_proc_bounds or {}
    proc_names = list(proc_bounds_map.keys())
    rng = np.random.default_rng(random_seed)

    # Assign each seed to the first feasible active subset covering all positive shares.
    seeds_by_subset: dict[
        tuple[str, ...], list[tuple[Mapping[str, float], Mapping[str, float]]]
    ] = {}
    for shares_map, proc_map in seed_candidates:
        positive_codes = {
            code for code in all_codes if float(shares_map.get(code, 0.0)) > _FORBIDDEN_TOL
        }
        for active_tuple in feasible_subsets:
            if positive_codes.issubset(active_tuple):
                seeds_by_subset.setdefault(active_tuple, []).append((shares_map, proc_map))
                break

    if not seeds_by_subset:
        return []

    seen_keys: set[tuple[float, ...]] = set(existing_keys) if existing_keys is not None else set()
    active_subset_list = list(seeds_by_subset.keys())
    per_subset_budget = max(12, math.ceil(n_samples / len(active_subset_list)))
    refined: list[tuple[dict[str, float], dict[str, float]]] = []

    def _perturb_proc(base_proc: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for p_name in proc_names:
            lo, hi = proc_bounds_map[p_name]
            if hi - lo <= _EQ_TOL:
                out[p_name] = float(lo)
            else:
                raw_v = base_proc.get(p_name)
                cur_v = (
                    float(raw_v)
                    if (raw_v is not None and math.isfinite(float(raw_v)))
                    else 0.5 * (lo + hi)
                )
                delta = float(rng.normal(0.0, max(proc_step_ratio, 1e-4) * (hi - lo)))
                out[p_name] = float(np.clip(round(cur_v + delta, 2), lo, hi))
        return out

    def _blend_proc(
        proc_a: Mapping[str, float],
        proc_b: Mapping[str, float],
        lam: float,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for p_name in proc_names:
            lo, hi = proc_bounds_map[p_name]
            if hi - lo <= _EQ_TOL:
                out[p_name] = float(lo)
            else:
                va = float(proc_a.get(p_name, 0.5 * (lo + hi)))
                vb = float(proc_b.get(p_name, 0.5 * (lo + hi)))
                blended = lam * va + (1.0 - lam) * vb
                jitter = float(rng.normal(0.0, 0.5 * max(proc_step_ratio, 1e-4) * (hi - lo)))
                out[p_name] = float(np.clip(round(blended + jitter, 2), lo, hi))
        return out

    for active_tuple in active_subset_list:
        subset_seeds = seeds_by_subset[active_tuple]
        active_ings = [ing_by_code[code] for code in active_tuple]
        m = len(active_ings)
        lows = np.asarray([float(ing.min_pct) for ing in active_ings], dtype=np.float64)
        highs = np.asarray([float(ing.max_pct) for ing in active_ings], dtype=np.float64)

        a_eq, b_eq, a_ub, b_ub, bounds, group_specs, ratio_ineq_specs, ratio_eq_rows = (
            _build_active_lp_matrices(active_ings, group_constraints, ratio_constraints)
        )

        # Project any seed strictly inside P_k if numerical drift occurred.
        feasible_seeds: list[tuple[NDArray[np.float64], Mapping[str, float]]] = []
        for s_shares, s_proc in subset_seeds:
            vec = np.asarray(
                [float(s_shares.get(code, 0.0)) for code in active_tuple], dtype=np.float64
            )
            if _is_active_point_feasible(
                vec, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows, tol=1e-5
            ):
                feasible_seeds.append((vec, s_proc))
            else:
                proj = _l1_project_onto_polytope(vec, a_eq, b_eq, a_ub, b_ub, bounds)
                if proj is not None and _is_active_point_feasible(
                    proj, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows, tol=1e-5
                ):
                    feasible_seeds.append((proj, s_proc))

        if not feasible_seeds:
            continue

        # Null-space basis of active equality constraints for analytical ray-bounded steps.
        eq_rows: list[NDArray[np.float64]] = [np.ones(m, dtype=np.float64)]
        free_box_mask = (highs - lows) > _EQ_TOL
        for j in range(m):
            if not free_box_mask[j]:
                e_j = np.zeros(m, dtype=np.float64)
                e_j[j] = 1.0
                eq_rows.append(e_j)

        ineq_groups: list[tuple[NDArray[np.float64], float, float]] = []
        for row, g_min, g_max in group_specs:
            if g_max - g_min <= _EQ_TOL:
                eq_rows.append(row)
            else:
                ineq_groups.append((row, g_min, g_max))
        for r_eq in ratio_eq_rows:
            eq_rows.append(r_eq)

        basis = null_space(np.vstack(eq_rows))
        eff_dim = int(basis.shape[1])

        subset_added = 0
        max_attempts = per_subset_budget * 3
        for _ in range(max_attempts):
            if subset_added >= per_subset_budget or len(refined) >= n_samples:
                break

            use_crossover = len(feasible_seeds) >= 2 and rng.random() < 0.30
            if use_crossover:
                idx_a = int(rng.integers(0, len(feasible_seeds)))
                idx_b = int(rng.integers(0, len(feasible_seeds) - 1))
                if idx_b >= idx_a:
                    idx_b += 1
                vec_a, proc_a = feasible_seeds[idx_a]
                vec_b, proc_b = feasible_seeds[idx_b]
                lam = float(rng.uniform(0.15, 0.85))
                cand_vec = lam * vec_a + (1.0 - lam) * vec_b
                cand_proc = _blend_proc(proc_a, proc_b, lam)
                jitter_rad = 0.35 * step_radius_pct
            else:
                seed_idx = int(rng.integers(0, len(feasible_seeds)))
                base_vec, base_proc = feasible_seeds[seed_idx]
                cand_vec = base_vec.copy()
                cand_proc = _perturb_proc(base_proc)
                jitter_rad = step_radius_pct

            if eff_dim >= 1 and jitter_rad > 1e-6:
                n_hops = 2 if (not use_crossover and rng.random() < 0.40) else 1
                for _hop in range(n_hops):
                    w = rng.normal(0.0, 1.0, size=eff_dim)
                    d = basis @ w
                    norm = float(np.linalg.norm(d))
                    if norm <= _RAY_SLOPE_EPS:
                        continue
                    d = d / norm
                    t_min, t_max = _ray_bounds(
                        cand_vec, d, lows, highs, free_box_mask, ineq_groups, ratio_ineq_specs
                    )
                    if t_max > t_min + 1e-12:
                        lo_step = max(t_min, -jitter_rad)
                        hi_step = min(t_max, jitter_rad)
                        if hi_step > lo_step + 1e-12:
                            raw_step = float(rng.normal(0.0, 0.55 * jitter_rad))
                            if not (lo_step <= raw_step <= hi_step):
                                raw_step = float(rng.uniform(lo_step, hi_step))
                            cand_vec = cand_vec + raw_step * d

            rounded = _round_active_vector_exact(
                cand_vec, lows, highs, group_specs, ratio_ineq_specs, ratio_eq_rows
            )
            shares_out: dict[str, float] = {code: 0.0 for code in all_codes}
            for code, val in zip(active_tuple, rounded, strict=True):
                shares_out[code] = float(val)

            violations = validate_candidate_constraints(
                shares_out,
                ingredients=ingredients,
                forbidden_pairs=forbidden_pairs,
                group_constraints=group_constraints,
                ratio_constraints=ratio_constraints,
                process_params=cand_proc,
                simplex_tol=1e-4,
            )
            if violations:
                continue

            key = tuple(
                [round(shares_out[code], _ROUND_DECIMALS) for code in all_codes]
                + [round(cand_proc[p_name], 2) for p_name in proc_names]
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            refined.append((shares_out, cand_proc))
            subset_added += 1

        if len(refined) >= n_samples:
            break

    return refined
