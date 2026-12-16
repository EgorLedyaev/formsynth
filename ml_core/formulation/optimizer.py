"""Multi-objective Pareto formulation optimizer (Core 1, Stage 3).

CRITICAL INVARIANT (docs/03_domain_invariants.md Section 4.1):
This module MUST NEVER import ``torch``, ``torch.cuda``, or ``botorch`` at module import time.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ml_core.contracts.errors import ComputeBackendError, ComputeBackendUnavailableError
from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.constraints import (
    refine_feasible_formulations,
    resolve_process_param_bounds,
    sample_feasible_formulations_with_anchors,
    sample_process_params,
    validate_candidate_constraints,
)
from ml_core.formulation.descriptors import (
    augment_feature_matrix_with_descriptors,
    resolve_eligible_mixture_properties,
)
from ml_core.formulation.ensemble import build_formulation_pipeline
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.physics import is_non_negative_physical_property
from ml_core.formulation.retrotest import compute_formulation_groups
from ml_core.schemas.common import GoalComplianceStatus, OODStatus, OptimizationDirection
from ml_core.schemas.formulation import (
    CandidateFormulation,
    OptimizeRequest,
    OptimizeResponse,
    PropertyPredictionInterval,
    TargetSpecSchema,
    compute_cost_per_ton,
)
from ml_core.schemas.passport import ParetoPoint

DEFAULT_CPU_OPT_MODEL_VERSION = "local-cpu-catboost-et-hgb-mapie-pareto-v1"
DEFAULT_GPU_OPT_MODEL_VERSION = "gpu-tabpfn-botorch-qnehvi-mapie-v1"
_GPU_CATBOOST_BOTORCH_MODEL_VERSION = "gpu-catboost-botorch-qnehvi-mapie-v1"
_GPU_TABPFN_PARETO_MODEL_VERSION = "gpu-tabpfn-pareto-mapie-v1"

_MIN_OPT_SAMPLES = 3
_DEFAULT_CPU_POOL_SIZE = 1800
_PHASE2_TOP_SEEDS = 30
_PHASE2_ROUNDS: tuple[tuple[int, float, float], ...] = (
    (650, 6.0, 0.12),
    (600, 2.5, 0.06),
    (550, 1.0, 0.025),
)
_LARGE_N_CPU_POOL_SIZE = 1200
_LARGE_N_PHASE2_ROUNDS: tuple[tuple[int, float, float], ...] = (
    (400, 6.0, 0.12),
    (350, 2.5, 0.06),
    (300, 1.0, 0.025),
)
_LIMIT_TOL = 1e-9
_COST_LIMIT_TOL = 1e-6
_ACTIVE_SHARE_EPS = 1e-6

_OOD_RANK: dict[OODStatus, int] = {
    OODStatus.IN_DOMAIN: 0,
    OODStatus.BORDERLINE: 1,
    OODStatus.OOD_HIGH_RISK: 2,
}


@dataclass(slots=True)
class _EvaluatedCandidate:
    """Internal container for a single scored candidate in the feasible pool."""

    pool_index: int
    ingredient_shares: dict[str, float]
    process_params: dict[str, float]
    predictions: dict[str, PropertyPredictionInterval]
    compliance: dict[str, GoalComplianceStatus]
    cost_per_ton_rub: float
    ood_status: OODStatus
    ood_distance: float
    hard_violation: float
    interval_risk_margin: float
    pass_count: int
    all_pass: bool
    branch_signature: tuple[str, ...]
    objective_vector: NDArray[np.float64]


def _has_botorch_runtime() -> bool:
    """Check whether torch and botorch are installed without importing them."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("botorch") is not None
    )


def _score_with_botorch_qnehvi(
    x_train: NDArray[np.float64],
    y_train_max: NDArray[np.float64],
    x_pool: NDArray[np.float64],
    *,
    device: str,
    allow_cpu_fallback: bool,
    random_seed: int,
) -> NDArray[np.float64] | None:
    """Lazily compute BoTorch qNEHVI acquisition scores on the feasible candidate pool.

    NEVER imports ``torch`` or ``botorch`` at module top level.
    """
    if not _has_botorch_runtime():
        if allow_cpu_fallback:
            return None
        raise ComputeBackendUnavailableError(
            "BoTorch / PyTorch is not installed in this environment (use_botorch=True). "
            "Install 'torch' and 'botorch' on a GPU worker or run with COMPUTE_BACKEND=local_cpu."
        )

    try:
        # Lazy imports strictly inside GPU/BoTorch runtime path.
        import torch  # noqa: PLC0415
        from botorch.acquisition.multi_objective.monte_carlo import (  # noqa: PLC0415
            qNoisyExpectedHypervolumeImprovement,
        )
        from botorch.fit import fit_gpytorch_mll  # noqa: PLC0415
        from botorch.models import SingleTaskGP  # noqa: PLC0415
        from botorch.sampling.normal import SobolQMCNormalSampler  # noqa: PLC0415
        from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: PLC0415

        torch.manual_seed(random_seed)
        target_device = torch.device(
            "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        dtype = torch.double

        # Standardize features and objectives strictly on training data.
        col_medians = np.nanmedian(x_train, axis=0)
        col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
        x_tr_imp = np.where(np.isfinite(x_train), x_train, col_medians)
        x_pl_imp = np.where(np.isfinite(x_pool), x_pool, col_medians)

        x_min = np.min(x_tr_imp, axis=0)
        x_span = np.maximum(np.max(x_tr_imp, axis=0) - x_min, 1e-6)
        x_tr_norm = np.clip((x_tr_imp - x_min) / x_span, 0.0, 1.0)
        x_pl_norm = np.clip((x_pl_imp - x_min) / x_span, -0.5, 1.5)

        y_mean = np.mean(y_train_max, axis=0)
        y_std = np.maximum(np.std(y_train_max, axis=0), 1e-6)
        y_tr_norm = (y_train_max - y_mean) / y_std

        train_x_t = torch.tensor(x_tr_norm, dtype=dtype, device=target_device)
        train_y_t = torch.tensor(y_tr_norm, dtype=dtype, device=target_device)
        pool_x_t = torch.tensor(x_pl_norm, dtype=dtype, device=target_device)

        gp = SingleTaskGP(train_x_t, train_y_t).to(device=target_device, dtype=dtype)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        ref_point = torch.min(train_y_t, dim=0).values - 0.1
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]))
        acq = qNoisyExpectedHypervolumeImprovement(
            model=gp,
            ref_point=ref_point.tolist(),
            X_baseline=train_x_t,
            prune_baseline=True,
            sampler=sampler,
        )

        # Evaluate in mini-batches to bound GPU/CPU memory.
        scores_chunks: list[NDArray[np.float64]] = []
        batch_size = 128
        with torch.no_grad():
            for start in range(0, pool_x_t.shape[0], batch_size):
                batch = pool_x_t[start : start + batch_size].unsqueeze(1)
                vals = acq(batch).detach().cpu().numpy().astype(np.float64)
                scores_chunks.append(vals.reshape(-1))

        scores = np.concatenate(scores_chunks)
        if not np.all(np.isfinite(scores)):
            return None
        return scores
    except Exception as exc:  # noqa: BLE001
        if allow_cpu_fallback:
            return None
        raise ComputeBackendError(f"BoTorch qNEHVI execution failed: {exc}") from exc


def _nondominated_fronts(
    obj_matrix: NDArray[np.float64],
    *,
    max_items: int | None = None,
) -> list[list[int]]:
    """Partition row indices into exact non-dominated Pareto fronts (minimization)."""
    n = int(obj_matrix.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    # Pairwise dominance: i dominates j iff obj[i] <= obj[j] everywhere and < somewhere.
    remaining = np.arange(n, dtype=np.intp)
    fronts: list[list[int]] = []
    collected = 0

    while remaining.size > 0:
        sub = obj_matrix[remaining]
        # Broadcast comparison: shape (k, k, m) can be large, so iterate cleanly per row.
        k = int(sub.shape[0])
        is_dominated = np.zeros(k, dtype=np.bool_)
        for i in range(k):
            if is_dominated[i]:
                continue
            row_i = sub[i]
            # Does any j dominate i?
            le_mask = np.all(sub <= row_i + 1e-12, axis=1)
            lt_mask = np.any(sub < row_i - 1e-12, axis=1)
            if bool(np.any(le_mask & lt_mask)):
                is_dominated[i] = True
            else:
                # Mark all rows dominated by i immediately to skip redundant work.
                dom_by_i = np.all(row_i <= sub + 1e-12, axis=1) & np.any(
                    row_i < sub - 1e-12, axis=1
                )
                is_dominated |= dom_by_i

        front_local = np.flatnonzero(~is_dominated)
        if front_local.size == 0:
            # Numerical safeguard: break cycle by taking all remaining.
            fronts.append([int(idx) for idx in remaining])
            break
        front_global = [int(remaining[pos]) for pos in front_local]
        fronts.append(front_global)
        collected += len(front_global)
        if max_items is not None and collected >= max_items:
            break
        remaining = remaining[is_dominated]

    return fronts


def _evaluate_target_objective(
    spec: TargetSpecSchema,
    y_hat: float,
    y_scale: float,
) -> tuple[float, float]:
    """Return ``(minimized_objective_value, point_feasibility_violation)`` for one target."""
    viol = 0.0
    if spec.min_limit is not None and y_hat < spec.min_limit - _LIMIT_TOL:
        viol += (spec.min_limit - y_hat) / y_scale
    if spec.max_limit is not None and y_hat > spec.max_limit + _LIMIT_TOL:
        viol += (y_hat - spec.max_limit) / y_scale

    if spec.direction == OptimizationDirection.MAXIMIZE:
        obj = -y_hat
    elif spec.direction == OptimizationDirection.MINIMIZE:
        obj = y_hat
    else:
        # TARGET_RANGE
        if spec.min_limit is not None and spec.max_limit is not None:
            mid = 0.5 * (spec.min_limit + spec.max_limit)
            obj = abs(y_hat - mid) + 2.0 * viol * y_scale
        elif spec.min_limit is not None:
            obj = max(0.0, spec.min_limit - y_hat) + 0.1 * abs(y_hat - spec.min_limit)
        elif spec.max_limit is not None:
            obj = max(0.0, y_hat - spec.max_limit) + 0.1 * abs(y_hat - spec.max_limit)
        else:
            obj = 0.0

    return obj, viol


def _evaluate_interval_compliance(
    spec: TargetSpecSchema,
    y_hat: float,
    y_low: float,
    y_high: float,
    y_scale: float,
) -> tuple[GoalComplianceStatus, float]:
    """Assess conservative GOST/TU compliance using full MAPIE interval ``[y_low, y_high]``."""
    margin = 0.0
    if spec.min_limit is not None:
        if y_low < spec.min_limit - _LIMIT_TOL:
            margin += (spec.min_limit - y_low) / y_scale
        if y_hat < spec.min_limit - _LIMIT_TOL:
            margin += (spec.min_limit - y_hat) / y_scale
    if spec.max_limit is not None:
        if y_high > spec.max_limit + _LIMIT_TOL:
            margin += (y_high - spec.max_limit) / y_scale
        if y_hat > spec.max_limit + _LIMIT_TOL:
            margin += (y_hat - spec.max_limit) / y_scale

    status = GoalComplianceStatus.PASS if margin <= _LIMIT_TOL else GoalComplianceStatus.RISK
    return status, margin


def _select_diverse_pareto_batch(
    evaluated: Sequence[_EvaluatedCandidate],
    *,
    n_candidates: int,
    x_pool: NDArray[np.float64],
    primary_obj_col: int | None,
    has_forbidden_pairs: bool,
    qnehvi_scores: NDArray[np.float64] | None,
) -> list[_EvaluatedCandidate]:
    """Select ``n_candidates`` Pareto-optimal candidates spanning the trade-off front."""
    n_pool = len(evaluated)
    target_n = min(n_candidates, n_pool)
    if target_n <= 0:
        return []

    obj_all = np.vstack([cand.objective_vector for cand in evaluated])

    # Build standardized diversity feature matrix combining composition and objectives.
    div_raw = np.hstack([x_pool, obj_all])
    div_mean = np.mean(div_raw, axis=0)
    div_std = np.std(div_raw, axis=0)
    div_std = np.where(div_std > 1e-9, div_std, 1.0)
    div_feat = (div_raw - div_mean) / div_std

    # 3-tier GOST compliance hierarchy (with OOD preference inside each tier):
    #   Tier 0 (0a/0b): all_pass == True (entire 90% MAPIE interval inside all hard GOST limits)
    #   Tier 1 (1a/1b): hard_violation <= 1e-9 (point y_hat meets all hard limits; ranked by
    #                   pass_count + interval_risk_margin)
    #   Tier 2 (2a/2b): remaining candidates ranked by minimal hard_violation
    tier_indices: list[list[int]] = [[], [], [], [], [], []]
    for idx, cand in enumerate(evaluated):
        in_or_border = cand.ood_status != OODStatus.OOD_HIGH_RISK
        if cand.all_pass:
            tier_indices[0 if in_or_border else 1].append(idx)
        elif cand.hard_violation <= _LIMIT_TOL:
            tier_indices[2 if in_or_border else 3].append(idx)
        else:
            tier_indices[4 if in_or_border else 5].append(idx)

    ordered_fronts: list[list[int]] = []
    front_budget = max(target_n * 4, 60)
    collected_total = 0
    for tier_pos, t_idxs in enumerate(tier_indices):
        if not t_idxs:
            continue
        sub_obj = obj_all[t_idxs]
        if tier_pos in (2, 3):
            # Inside Tier 1, prioritize higher hard pass_count and lower interval_risk_margin.
            tier1_extra = np.array(
                [
                    [-float(evaluated[i].pass_count), evaluated[i].interval_risk_margin]
                    for i in t_idxs
                ],
                dtype=np.float64,
            )
            sub_obj = np.hstack([sub_obj, tier1_extra])
        elif tier_pos in (4, 5):
            tier2_extra = np.array(
                [[evaluated[i].hard_violation, evaluated[i].interval_risk_margin] for i in t_idxs],
                dtype=np.float64,
            )
            sub_obj = np.hstack([sub_obj, tier2_extra])
        remaining_budget = max(target_n * 2, front_budget - collected_total)
        local_fronts = _nondominated_fronts(sub_obj, max_items=remaining_budget)
        for lf in local_fronts:
            ordered_fronts.append([t_idxs[pos] for pos in lf])
            collected_total += len(lf)
        if collected_total >= front_budget and not has_forbidden_pairs:
            break

    selected: list[int] = []
    selected_set: set[int] = set()

    def _add_candidate(pool_idx: int) -> None:
        if pool_idx not in selected_set and len(selected) < target_n:
            selected.append(pool_idx)
            selected_set.add(pool_idx)

    # 1. Anchor extremes from the highest-priority Pareto front.
    top_front = ordered_fronts[0]
    # Anchor A: lowest-cost recipe on top front.
    lowest_cost_idx = min(
        top_front,
        key=lambda i: (
            evaluated[i].cost_per_ton_rub,
            -evaluated[i].pass_count,
            evaluated[i].hard_violation,
            evaluated[i].interval_risk_margin,
            evaluated[i].ood_distance,
        ),
    )
    _add_candidate(lowest_cost_idx)

    # Anchor B: highest-performance recipe on primary target (if present).
    if primary_obj_col is not None and len(selected) < target_n:
        best_perf_idx = min(
            top_front,
            key=lambda i: (
                float(obj_all[i, primary_obj_col]),
                evaluated[i].cost_per_ton_rub,
            ),
        )
        _add_candidate(best_perf_idx)

    # Anchor C: highest BoTorch qNEHVI score (if available) or balanced knee on top front.
    if len(selected) < target_n:
        if qnehvi_scores is not None:
            best_acq_idx = max(top_front, key=lambda i: float(qnehvi_scores[i]))
            _add_candidate(best_acq_idx)
        else:
            front_obj = obj_all[top_front]
            f_min = np.min(front_obj, axis=0)
            f_span = np.maximum(np.max(front_obj, axis=0) - f_min, 1e-9)
            norm_front = (front_obj - f_min) / f_span
            knee_pos = int(np.argmin(np.linalg.norm(norm_front, axis=1)))
            _add_candidate(top_front[knee_pos])

    # 2. Ensure competitive alternative forbidden-pair branches (e.g., POE_CN_815 substitution)
    #    are represented when feasible even if historical data was skewed toward one branch.
    if has_forbidden_pairs and len(selected) < target_n:
        by_branch: dict[tuple[str, ...], list[int]] = {}
        for idx, cand in enumerate(evaluated):
            by_branch.setdefault(cand.branch_signature, []).append(idx)

        represented_branches = {evaluated[i].branch_signature for i in selected}
        for branch_sig in sorted(by_branch.keys()):
            if branch_sig in represented_branches or len(selected) >= target_n:
                continue
            branch_idxs = by_branch[branch_sig]
            best_branch_idx = min(
                branch_idxs,
                key=lambda i: (
                    not evaluated[i].all_pass,
                    evaluated[i].hard_violation > _LIMIT_TOL,
                    -evaluated[i].pass_count,
                    round(evaluated[i].hard_violation, 6),
                    round(evaluated[i].interval_risk_margin, 6),
                    evaluated[i].cost_per_ton_rub,
                    _OOD_RANK[evaluated[i].ood_status],
                    evaluated[i].ood_distance,
                ),
            )
            _add_candidate(best_branch_idx)
            represented_branches.add(branch_sig)

    # 3. Fill remaining slots via greedy max-min Euclidean diversity across ordered Pareto fronts.
    norm_qnehvi: NDArray[np.float64] | None = None
    if qnehvi_scores is not None:
        q_min = float(np.min(qnehvi_scores))
        q_span = max(float(np.max(qnehvi_scores)) - q_min, 1e-9)
        norm_qnehvi = (qnehvi_scores - q_min) / q_span

    for front in ordered_fronts:
        if len(selected) >= target_n:
            break
        remaining_front = [i for i in front if i not in selected_set]
        while remaining_front and len(selected) < target_n:
            sel_vecs = div_feat[selected]
            best_idx = -1
            best_score = -math.inf
            for cand_i in remaining_front:
                dists = np.linalg.norm(sel_vecs - div_feat[cand_i], axis=1)
                min_dist = float(np.min(dists))
                score = min_dist
                if norm_qnehvi is not None:
                    score += 0.25 * float(norm_qnehvi[cand_i])
                if score > best_score:
                    best_score = score
                    best_idx = cand_i
            if best_idx < 0:
                break
            _add_candidate(best_idx)
            remaining_front.remove(best_idx)

    return [evaluated[i] for i in selected]


def _build_technologist_warnings(
    candidates: Sequence[CandidateFormulation],
    request: OptimizeRequest,
) -> list[str]:
    """Generate clear Russian technologist warnings for OOD, MAPIE risk, and raw-material swaps."""
    warnings: list[str] = []

    ood_high_ids = [c.candidate_id for c in candidates if c.ood_status == OODStatus.OOD_HIGH_RISK]
    if ood_high_ids:
        warnings.append(
            f"Кандидаты {', '.join(ood_high_ids)} находятся вне исторической области применимости "
            "(OOD_HIGH_RISK): обязательна лабораторная проверка перед промышленной наработкой."
        )

    borderline_ids = [c.candidate_id for c in candidates if c.ood_status == OODStatus.BORDERLINE]
    if borderline_ids:
        warnings.append(
            f"Кандидаты {', '.join(borderline_ids)} находятся на границе области применимости "
            "(BORDERLINE): рекомендуется усиленный контроль дозирования и режима переработки."
        )

    conf_pct = int(round((1.0 - request.alpha) * 100.0))
    for spec in request.targets:
        risk_ids = [
            c.candidate_id
            for c in candidates
            if c.compliance.get(spec.property_name) == GoalComplianceStatus.RISK
        ]
        if risk_ids:
            warnings.append(
                f"По показателю '{spec.property_name}' доверительный интервал MAPIE ({conf_pct}%) "
                f"затрагивает или нарушает предел ГОСТ/ТУ у кандидатов: {', '.join(risk_ids)}."
            )

    import_replaced_codes = {
        ing.canonical_code for ing in request.ingredients if ing.is_import_replaced
    }
    for pair in request.forbidden_pairs:
        a_code = pair.ingredient_a_code
        b_code = pair.ingredient_b_code
        a_users = [
            c.candidate_id
            for c in candidates
            if c.ingredient_shares.get(a_code, 0.0) > _ACTIVE_SHARE_EPS
        ]
        b_users = [
            c.candidate_id
            for c in candidates
            if c.ingredient_shares.get(b_code, 0.0) > _ACTIVE_SHARE_EPS
        ]
        if a_users and b_users:
            warnings.append(
                f"Активно взаимоисключающее ограничение '{a_code}' ↔ '{b_code}': "
                f"ветка '{a_code}' представлена ({len(a_users)} канд.), "
                f"ветка '{b_code}' представлена ({len(b_users)} канд.)."
            )
        elif (a_code in import_replaced_codes and b_users and not a_users) or (
            b_code in import_replaced_codes and a_users and not b_users
        ):
            replaced = a_code if a_code in import_replaced_codes else b_code
            replacement = b_code if replaced == a_code else a_code
            warnings.append(
                f"Импортозамещение: компонент '{replaced}' полностью замещён на '{replacement}' "
                "в рекомендованной партии кандидатов."
            )

    return warnings


def _evaluate_candidate_batch(
    *,
    shares_list: Sequence[dict[str, float]],
    proc_list: Sequence[dict[str, float]],
    x_batch: NDArray[np.float64],
    pool_offset: int,
    predictors: dict[str, MapieConformalPredictor],
    ood_detector: LedoitWolfKnnOODDetector,
    non_cost_targets: Sequence[TargetSpecSchema],
    cost_targets: Sequence[TargetSpecSchema],
    target_scales: dict[str, float],
    prices_map: dict[str, float],
    conflict_codes: Sequence[str],
    cost_scale: float,
    alpha: float,
) -> list[_EvaluatedCandidate]:
    """Run vectorized surrogate interval predictions & OOD scoring on a candidate batch."""
    n_batch = len(shares_list)
    if n_batch == 0:
        return []

    pred_arrays: dict[
        str, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    ] = {
        spec.property_name: predictors[spec.property_name].predict_interval(x_batch)
        for spec in non_cost_targets
    }
    ood_results = ood_detector.score_points(x_batch)

    evaluated: list[_EvaluatedCandidate] = []
    for i in range(n_batch):
        shares = shares_list[i]
        proc = proc_list[i]
        cost_val = compute_cost_per_ton(shares, prices_map)
        ood_status, ood_dist = ood_results[i]

        preds_dict: dict[str, PropertyPredictionInterval] = {}
        comp_dict: dict[str, GoalComplianceStatus] = {}
        obj_vals: list[float] = [cost_val]
        hard_viol = 0.0
        hard_interval_risk = 0.0
        hard_pass_count = 0

        for spec in non_cost_targets:
            y_hat_arr, y_low_arr, y_high_arr = pred_arrays[spec.property_name]
            y_hat = float(y_hat_arr[i])
            y_low = float(y_low_arr[i])
            y_high = float(y_high_arr[i])
            y_scale = target_scales[spec.property_name]

            preds_dict[spec.property_name] = PropertyPredictionInterval(
                y_hat=y_hat,
                y_low=y_low,
                y_high=y_high,
                alpha=alpha,
            )
            obj_v, point_viol = _evaluate_target_objective(spec, y_hat, y_scale)
            obj_vals.append(obj_v)
            hard_viol += point_viol

            c_status, c_margin = _evaluate_interval_compliance(spec, y_hat, y_low, y_high, y_scale)
            comp_dict[spec.property_name] = c_status
            hard_interval_risk += c_margin
            if c_status == GoalComplianceStatus.PASS:
                hard_pass_count += 1

        for c_spec in cost_targets:
            c_viol = 0.0
            if c_spec.min_limit is not None and cost_val < c_spec.min_limit - _COST_LIMIT_TOL:
                c_viol += (c_spec.min_limit - cost_val) / cost_scale
            if c_spec.max_limit is not None and cost_val > c_spec.max_limit + _COST_LIMIT_TOL:
                c_viol += (cost_val - c_spec.max_limit) / cost_scale
            comp_dict[c_spec.property_name] = (
                GoalComplianceStatus.PASS if c_viol <= _LIMIT_TOL else GoalComplianceStatus.RISK
            )

        obj_vals.append(hard_viol)
        all_hard_pass = hard_pass_count == len(non_cost_targets)
        branch_sig = tuple(
            code for code in conflict_codes if shares.get(code, 0.0) > _ACTIVE_SHARE_EPS
        )

        evaluated.append(
            _EvaluatedCandidate(
                pool_index=pool_offset + i,
                ingredient_shares=shares,
                process_params=proc,
                predictions=preds_dict,
                compliance=comp_dict,
                cost_per_ton_rub=cost_val,
                ood_status=ood_status,
                ood_distance=ood_dist,
                hard_violation=hard_viol,
                interval_risk_margin=hard_interval_risk,
                pass_count=hard_pass_count,
                all_pass=all_hard_pass,
                branch_signature=branch_sig,
                objective_vector=np.asarray(obj_vals, dtype=np.float64),
            )
        )

    return evaluated


def _select_refinement_seeds(
    evaluated: Sequence[_EvaluatedCandidate],
    *,
    top_k: int = _PHASE2_TOP_SEEDS,
) -> list[tuple[dict[str, float], dict[str, float]]]:
    """Select up to ``top_k`` best Pareto & feasible candidates as Phase 2 refinement seeds."""
    if not evaluated:
        return []

    obj_all = np.vstack([c.objective_vector for c in evaluated])
    tiers: list[list[int]] = [[], [], [], [], [], []]
    for idx, cand in enumerate(evaluated):
        in_or_border = cand.ood_status != OODStatus.OOD_HIGH_RISK
        if cand.all_pass:
            tiers[0 if in_or_border else 1].append(idx)
        elif cand.hard_violation <= _LIMIT_TOL:
            tiers[2 if in_or_border else 3].append(idx)
        else:
            tiers[4 if in_or_border else 5].append(idx)

    chosen_indices: list[int] = []
    chosen_set: set[int] = set()
    for t_idxs in tiers:
        if not t_idxs or len(chosen_indices) >= top_k:
            continue
        remaining_slots = top_k - len(chosen_indices)
        fronts = _nondominated_fronts(obj_all[t_idxs], max_items=remaining_slots)
        for front in fronts:
            front_global = [t_idxs[pos] for pos in front]
            front_global.sort(
                key=lambda i: (
                    _OOD_RANK[evaluated[i].ood_status],
                    -evaluated[i].pass_count,
                    round(evaluated[i].hard_violation, 6),
                    round(evaluated[i].interval_risk_margin, 6),
                    round(evaluated[i].cost_per_ton_rub, 2),
                )
            )
            for g_idx in front_global:
                if g_idx not in chosen_set:
                    chosen_indices.append(g_idx)
                    chosen_set.add(g_idx)
                    if len(chosen_indices) >= top_k:
                        break
            if len(chosen_indices) >= top_k:
                break

    return [
        (evaluated[idx].ingredient_shares, evaluated[idx].process_params)
        for idx in chosen_indices
    ]


def _compute_feature_contributions(
    *,
    chosen: Sequence[_EvaluatedCandidate],
    request: OptimizeRequest,
    ingredient_codes: Sequence[str],
    proc_names: Sequence[str],
    x_hist: NDArray[np.float64],
    predictors: dict[str, MapieConformalPredictor],
    non_cost_targets: Sequence[TargetSpecSchema],
    ingredient_properties: Mapping[str, Mapping[str, float]] | None = None,
    eligible_prop_names: Sequence[str] | None = None,
) -> list[dict[str, dict[str, float]]]:
    """Compute per-ingredient delta contributions vs baseline formulation for each candidate.

    Uses vectorized midpoint perturbation (exact for linear models and efficiency-aligned
    to ``y_hat(cand_shares, base_proc) - y_hat(base_shares, base_proc)`` for nonlinear
    tree ensembles) so unchanged ingredients always have ``0.0`` contribution.
    When ingredient passport properties are active, mixture descriptor columns are
    recomputed consistently on every perturbed row so attributions capture physical transfer.
    """
    n_chosen = len(chosen)
    n_ing = len(ingredient_codes)
    if n_chosen == 0 or n_ing == 0 or not non_cost_targets:
        return [{} for _ in range(n_chosen)]

    # Reference baseline vector in base [ingredient_shares, process_params] coordinates.
    n_base = n_ing + len(proc_names)
    hist_medians = np.nanmedian(x_hist[:, :n_base], axis=0)
    hist_medians = np.where(np.isfinite(hist_medians), hist_medians, 0.0)
    x_base = hist_medians.copy()

    if request.baseline_ingredient_shares is not None:
        for j, code in enumerate(ingredient_codes):
            x_base[j] = float(request.baseline_ingredient_shares.get(code, 0.0))
    if request.baseline_process_params is not None:
        for p_idx, p_name in enumerate(proc_names):
            raw_p = request.baseline_process_params.get(p_name)
            if raw_p is not None and math.isfinite(float(raw_p)):
                x_base[n_ing + p_idx] = float(raw_p)

    # Assemble single vectorized query matrix for all candidates and changed ingredients.
    batch_rows: list[NDArray[np.float64]] = [x_base]
    cand_ing_row_idx: list[int] = []
    # Per candidate: list of (ingredient_index, plus_row_idx, minus_row_idx)
    pair_indices: list[list[tuple[int, int, int]]] = []

    for item in chosen:
        x_cand_ing = x_base.copy()
        for j, code in enumerate(ingredient_codes):
            x_cand_ing[j] = float(item.ingredient_shares.get(code, 0.0))
        cand_ing_row_idx.append(len(batch_rows))
        batch_rows.append(x_cand_ing)

        x_mid = 0.5 * (x_base + x_cand_ing)
        cand_pairs: list[tuple[int, int, int]] = []
        for j in range(n_ing):
            if abs(float(x_cand_ing[j] - x_base[j])) <= _ACTIVE_SHARE_EPS:
                continue
            x_plus = x_mid.copy()
            x_plus[j] = x_cand_ing[j]
            x_minus = x_mid.copy()
            x_minus[j] = x_base[j]
            plus_idx = len(batch_rows)
            batch_rows.append(x_plus)
            minus_idx = len(batch_rows)
            batch_rows.append(x_minus)
            cand_pairs.append((j, plus_idx, minus_idx))
        pair_indices.append(cand_pairs)

    x_attr_base = np.vstack(batch_rows)
    if eligible_prop_names and ingredient_properties:
        x_attr, _ = augment_feature_matrix_with_descriptors(
            x_attr_base,
            list(range(n_ing)),
            ingredient_codes,
            ingredient_properties,
            prop_names=eligible_prop_names,
        )
    else:
        x_attr = x_attr_base
    out_contribs: list[dict[str, dict[str, float]]] = [{} for _ in range(n_chosen)]

    for spec in non_cost_targets:
        y_hat_all, _, _ = predictors[spec.property_name].predict_interval(x_attr)
        y_base = float(y_hat_all[0])
        for c_idx in range(n_chosen):
            y_cand_ing = float(y_hat_all[cand_ing_row_idx[c_idx]])
            total_delta = y_cand_ing - y_base
            prop_map: dict[str, float] = {code: 0.0 for code in ingredient_codes}
            pairs = pair_indices[c_idx]
            if pairs:
                raw_effects = [
                    (j, float(y_hat_all[p_idx] - y_hat_all[m_idx]))
                    for j, p_idx, m_idx in pairs
                ]
                raw_sum = sum(eff for _, eff in raw_effects)
                abs_sum = sum(abs(eff) for _, eff in raw_effects)
                residual = total_delta - raw_sum
                if abs_sum > 1e-9:
                    for j, eff in raw_effects:
                        adj = eff + residual * (abs(eff) / abs_sum)
                        prop_map[ingredient_codes[j]] = round(float(adj), 4)
                else:
                    # Fallback when midpoint diffs are flat: split by |delta_share|.
                    deltas = [
                        (
                            j,
                            abs(
                                float(
                                    chosen[c_idx].ingredient_shares.get(ingredient_codes[j], 0.0)
                                    - x_base[j]
                                )
                            ),
                        )
                        for j, _, _ in pairs
                    ]
                    delta_sum = sum(d for _, d in deltas)
                    if delta_sum > 1e-9:
                        for j, d in deltas:
                            prop_map[ingredient_codes[j]] = round(
                                float(total_delta * (d / delta_sum)), 4
                            )
            out_contribs[c_idx][spec.property_name] = prop_map

    return out_contribs


def run_multi_objective_optimization(
    request: OptimizeRequest,
    *,
    use_botorch: bool = False,
    use_tabpfn: bool = False,
    device: str = "cpu",
    model_version: str | None = None,
    allow_cpu_fallback: bool = True,
) -> OptimizeResponse:
    """Run two-phase constrained multi-objective Pareto optimization with conformal & OOD gating."""
    n_hist = len(request.historical_samples)
    if n_hist < _MIN_OPT_SAMPLES:
        raise ComputeBackendError(
            f"Optimization requires at least {_MIN_OPT_SAMPLES} historical samples, got {n_hist}."
        )

    target_names = [t.property_name for t in request.targets]
    if len(set(target_names)) != len(target_names):
        raise ComputeBackendError("OptimizeRequest.targets property_name values must be unique.")

    non_cost_targets = [t for t in request.targets if not t.is_cost_target]
    cost_targets = [t for t in request.targets if t.is_cost_target]

    ingredient_codes = [ing.canonical_code for ing in request.ingredients]
    prices_map = {ing.canonical_code: float(ing.price_rub_per_kg) for ing in request.ingredients}
    ing_props: dict[str, dict[str, float]] = {
        ing.canonical_code: dict(ing.properties)
        for ing in request.ingredients
        if ing.properties
    }
    eligible_props = resolve_eligible_mixture_properties(ingredient_codes, ing_props)
    ing_col_indices = list(range(len(ingredient_codes)))

    resolved_proc_bounds = resolve_process_param_bounds(
        request.historical_samples,
        request.process_param_bounds,
    )
    proc_names = list(resolved_proc_bounds.keys())

    # 1. Build historical feature matrix X_hist (ingredient shares + process params + descriptors).
    x_hist_rows: list[list[float]] = []
    for sample in request.historical_samples:
        row_vals = [float(sample.ingredient_shares.get(code, 0.0)) for code in ingredient_codes]
        for p_name in proc_names:
            raw_p = sample.process_params.get(p_name)
            row_vals.append(
                float(raw_p) if (raw_p is not None and math.isfinite(raw_p)) else math.nan
            )
        x_hist_rows.append(row_vals)
    x_hist_base = np.asarray(x_hist_rows, dtype=np.float64)
    x_hist, _ = augment_feature_matrix_with_descriptors(
        x_hist_base,
        ing_col_indices,
        ingredient_codes,
        ing_props,
        prop_names=eligible_props,
    )

    # 2. Fit per-target heteroscedastic conformal surrogate predictors on all valid historical rows.
    predictors: dict[str, MapieConformalPredictor] = {}
    target_scales: dict[str, float] = {}
    for target_idx, spec in enumerate(non_cost_targets):
        valid_rows: list[int] = []
        valid_vals: list[float] = []
        for row_idx, sample in enumerate(request.historical_samples):
            val = sample.targets.get(spec.property_name)
            if val is not None and math.isfinite(val):
                valid_rows.append(row_idx)
                valid_vals.append(float(val))
        if len(valid_rows) < _MIN_OPT_SAMPLES:
            raise ComputeBackendError(
                f"Target '{spec.property_name}' has only {len(valid_rows)} valid historical "
                f"observations; at least {_MIN_OPT_SAMPLES} are required for optimization."
            )

        x_valid = x_hist[valid_rows]
        y_valid = np.asarray(valid_vals, dtype=np.float64)
        groups_valid = compute_formulation_groups(
            x_hist_base[valid_rows][:, : len(ingredient_codes)], decimals=4
        )
        n_valid = len(valid_rows)
        inner_cv = 3 if n_valid >= 1200 else max(2, min(5, n_valid))
        pipe = build_formulation_pipeline(
            use_tabpfn=use_tabpfn,
            device=device,
            random_state=request.random_seed + target_idx,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        lower_bound = (
            0.0
            if is_non_negative_physical_property(
                spec.property_name,
                y_train=y_valid,
                min_limit=spec.min_limit,
            )
            else None
        )
        conformal = MapieConformalPredictor(
            pipe,
            alpha=request.alpha,
            cv=inner_cv,
            random_state=request.random_seed + target_idx,
            lower_bound=lower_bound,
        )
        conformal.fit(x_valid, y_valid, groups=groups_valid)
        predictors[spec.property_name] = conformal
        target_scales[spec.property_name] = max(float(np.std(y_valid)), 1e-6)

    # 3. Fit Ledoit-Wolf + kNN OOD detector on full historical design matrix.
    ood_detector = LedoitWolfKnnOODDetector()
    ood_detector.fit(x_hist)

    conflict_codes = sorted(
        {
            code
            for pair in request.forbidden_pairs
            for code in (pair.ingredient_a_code, pair.ingredient_b_code)
            if code in prices_map
        }
    )
    cost_scale = max(float(request.baseline_cost_per_ton_rub or 0.0), 10_000.0)

    def _to_feature_matrix(
        shares_seq: Sequence[dict[str, float]],
        proc_seq: Sequence[dict[str, float]],
    ) -> NDArray[np.float64]:
        rows: list[list[float]] = []
        for shares, proc in zip(shares_seq, proc_seq, strict=True):
            row = [float(shares[code]) for code in ingredient_codes]
            for p_name in proc_names:
                row.append(float(proc[p_name]))
            rows.append(row)
        x_base = np.asarray(rows, dtype=np.float64)
        x_aug, _ = augment_feature_matrix_with_descriptors(
            x_base,
            ing_col_indices,
            ingredient_codes,
            ing_props,
            prop_names=eligible_props,
        )
        return x_aug

    # 4. Phase 1: Global feasible simplex coverage (~1,800 Hit-and-Run + historical anchors).
    phase1_pool_size = _LARGE_N_CPU_POOL_SIZE if n_hist >= 1000 else _DEFAULT_CPU_POOL_SIZE
    paired_phase1 = sample_feasible_formulations_with_anchors(
        request.ingredients,
        request.forbidden_pairs,
        request.group_constraints,
        request.ratio_constraints,
        historical_shares=[s.ingredient_shares for s in request.historical_samples],
        n_samples=phase1_pool_size,
        random_seed=request.random_seed,
    )
    phase1_shares = [shares for shares, _ in paired_phase1]
    phase1_anchors = [anchor_idx for _, anchor_idx in paired_phase1]
    phase1_proc = sample_process_params(
        resolved_proc_bounds,
        historical_samples=request.historical_samples,
        n_samples=len(phase1_shares),
        random_seed=request.random_seed + 1009,
        anchor_indices=phase1_anchors,
    )
    x_phase1 = _to_feature_matrix(phase1_shares, phase1_proc)

    evaluated: list[_EvaluatedCandidate] = _evaluate_candidate_batch(
        shares_list=phase1_shares,
        proc_list=phase1_proc,
        x_batch=x_phase1,
        pool_offset=0,
        predictors=predictors,
        ood_detector=ood_detector,
        non_cost_targets=non_cost_targets,
        cost_targets=cost_targets,
        target_scales=target_scales,
        prices_map=prices_map,
        conflict_codes=conflict_codes,
        cost_scale=cost_scale,
        alpha=request.alpha,
    )
    x_blocks: list[NDArray[np.float64]] = [x_phase1]

    seen_pool_keys: set[tuple[float, ...]] = {
        tuple(
            [round(shares[code], 4) for code in ingredient_codes]
            + [round(proc[p_name], 2) for p_name in proc_names]
        )
        for shares, proc in zip(phase1_shares, phase1_proc, strict=True)
    }

    # 5. Phase 2: Iterative shrinking-radius local refinement around top-30 Pareto/feasible seeds.
    phase2_rounds = _LARGE_N_PHASE2_ROUNDS if n_hist >= 1000 else _PHASE2_ROUNDS
    for round_idx, (round_n, step_rad_pct, proc_ratio) in enumerate(phase2_rounds):
        seeds = _select_refinement_seeds(evaluated, top_k=_PHASE2_TOP_SEEDS)
        if not seeds:
            break
        refined_pairs = refine_feasible_formulations(
            seeds,
            ingredients=request.ingredients,
            forbidden_pairs=request.forbidden_pairs,
            group_constraints=request.group_constraints,
            ratio_constraints=request.ratio_constraints,
            resolved_proc_bounds=resolved_proc_bounds,
            n_samples=round_n,
            step_radius_pct=step_rad_pct,
            proc_step_ratio=proc_ratio,
            random_seed=request.random_seed + 4099 + round_idx * 97,
            existing_keys=seen_pool_keys,
        )
        if not refined_pairs:
            continue
        r_shares = [s for s, _ in refined_pairs]
        r_proc = [p for _, p in refined_pairs]
        for s, p in refined_pairs:
            seen_pool_keys.add(
                tuple(
                    [round(s[code], 4) for code in ingredient_codes]
                    + [round(p[p_name], 2) for p_name in proc_names]
                )
            )
        x_round = _to_feature_matrix(r_shares, r_proc)
        round_eval = _evaluate_candidate_batch(
            shares_list=r_shares,
            proc_list=r_proc,
            x_batch=x_round,
            pool_offset=len(evaluated),
            predictors=predictors,
            ood_detector=ood_detector,
            non_cost_targets=non_cost_targets,
            cost_targets=cost_targets,
            target_scales=target_scales,
            prices_map=prices_map,
            conflict_codes=conflict_codes,
            cost_scale=cost_scale,
            alpha=request.alpha,
        )
        evaluated.extend(round_eval)
        x_blocks.append(x_round)

    x_pool = np.vstack(x_blocks)

    # 6. Optional lazy BoTorch qNEHVI scoring on GPU/BoTorch runtime.
    qnehvi_scores: NDArray[np.float64] | None = None
    if use_botorch:
        # Build complete historical training rows for maximization-aligned objectives.
        complete_rows: list[int] = []
        y_max_rows: list[list[float]] = []
        for row_idx, sample in enumerate(request.historical_samples):
            if any(
                (v := sample.targets.get(spec.property_name)) is None or not math.isfinite(v)
                for spec in non_cost_targets
            ):
                continue
            hist_cost = compute_cost_per_ton(
                {c: float(sample.ingredient_shares.get(c, 0.0)) for c in ingredient_codes},
                prices_map,
            )
            row_obj_max = [-hist_cost]
            for spec in non_cost_targets:
                raw_v = float(sample.targets[spec.property_name])  # type: ignore[arg-type]
                obj_min, _ = _evaluate_target_objective(
                    spec, raw_v, target_scales[spec.property_name]
                )
                row_obj_max.append(-obj_min)
            complete_rows.append(row_idx)
            y_max_rows.append(row_obj_max)

        if len(complete_rows) >= _MIN_OPT_SAMPLES:
            qnehvi_scores = _score_with_botorch_qnehvi(
                x_hist[complete_rows],
                np.asarray(y_max_rows, dtype=np.float64),
                x_pool,
                device=device,
                allow_cpu_fallback=allow_cpu_fallback,
                random_seed=request.random_seed,
            )
        elif not allow_cpu_fallback:
            raise ComputeBackendUnavailableError(
                "Insufficient complete historical rows to fit BoTorch qNEHVI multi-output GP."
            )

    # Resolve primary property index inside objective_vector ([cost, non_cost_0, ..., viol]).
    primary_obj_col: int | None = None
    if non_cost_targets:
        primary_name = request.primary_property_name or non_cost_targets[0].property_name
        for idx, spec in enumerate(non_cost_targets):
            if spec.property_name == primary_name:
                primary_obj_col = 1 + idx
                break
        if primary_obj_col is None:
            primary_obj_col = 1

    # 7. Select diverse Pareto-optimal batch.
    chosen = _select_diverse_pareto_batch(
        evaluated,
        n_candidates=request.n_candidates,
        x_pool=x_pool,
        primary_obj_col=primary_obj_col,
        has_forbidden_pairs=bool(request.forbidden_pairs),
        qnehvi_scores=qnehvi_scores,
    )

    # 8. Rank 1..N in recommended lab order: non-OOD-high-risk & ALL_PASS & IN_DOMAIN & savings.
    chosen.sort(
        key=lambda c: (
            c.ood_status == OODStatus.OOD_HIGH_RISK,
            not c.all_pass,
            _OOD_RANK[c.ood_status],
            -c.pass_count,
            round(c.hard_violation, 6),
            round(c.interval_risk_margin, 6),
            round(c.cost_per_ton_rub, 2),
            c.ood_distance,
        )
    )

    # 9. Compute per-ingredient delta contributions vs baseline formulation.
    feature_contribs_list = _compute_feature_contributions(
        chosen=chosen,
        request=request,
        ingredient_codes=ingredient_codes,
        proc_names=proc_names,
        x_hist=x_hist,
        predictors=predictors,
        non_cost_targets=non_cost_targets,
        ingredient_properties=ing_props,
        eligible_prop_names=eligible_props,
    )

    baseline_cost = request.baseline_cost_per_ton_rub
    final_candidates: list[CandidateFormulation] = []
    for rank_idx, (item, feat_contribs) in enumerate(
        zip(chosen, feature_contribs_list, strict=True), start=1
    ):
        violations = validate_candidate_constraints(
            item.ingredient_shares,
            ingredients=request.ingredients,
            forbidden_pairs=request.forbidden_pairs,
            group_constraints=request.group_constraints,
            ratio_constraints=request.ratio_constraints,
            process_params=item.process_params,
            process_param_bounds=request.process_param_bounds,
            simplex_tol=1e-4,
        )
        if violations:
            raise ComputeBackendError(
                f"Internal constraint gate failed on candidate rank {rank_idx}: "
                + "; ".join(violations)
            )

        savings_rub: float | None = None
        savings_pct: float | None = None
        if baseline_cost is not None:
            savings_rub = round(float(baseline_cost - item.cost_per_ton_rub), 2)
            savings_pct = (
                round(float((savings_rub / baseline_cost) * 100.0), 2)
                if baseline_cost > 0.0
                else 0.0
            )

        mass_sum = round(sum(item.ingredient_shares.values()), 4)
        final_candidates.append(
            CandidateFormulation(
                rank=rank_idx,
                candidate_id=f"{request.candidate_id_prefix}-{rank_idx:03d}",
                ingredient_shares=dict(item.ingredient_shares),
                mass_sum_pct=mass_sum,
                process_params=dict(item.process_params),
                predictions=dict(item.predictions),
                compliance=dict(item.compliance),
                cost_per_ton_rub=round(float(item.cost_per_ton_rub), 2),
                savings_rub_per_ton=savings_rub,
                savings_pct=savings_pct,
                ood_status=item.ood_status,
                ood_distance=round(float(item.ood_distance), 4),
                feature_contributions=feat_contribs,
            )
        )

    warnings = _build_technologist_warnings(final_candidates, request)

    used_tabpfn = any(pred.used_tabpfn for pred in predictors.values())
    used_botorch = qnehvi_scores is not None

    if used_botorch and used_tabpfn:
        actual_engine = "tabpfn_v2_botorch_qnehvi_gpu"
        resolved_version = model_version or DEFAULT_GPU_OPT_MODEL_VERSION
    elif used_botorch and not used_tabpfn:
        actual_engine = "catboost_botorch_qnehvi_gpu"
        claims_tabpfn = model_version is not None and "tabpfn" in model_version.lower()
        if use_tabpfn or claims_tabpfn:
            resolved_version = _GPU_CATBOOST_BOTORCH_MODEL_VERSION
            warnings.append(
                "TabPFN v2 did not execute during optimization (CatBoost surrogate + BoTorch "
                f"qNEHVI ran); actual_engine='{actual_engine}', model_version='{resolved_version}'."
            )
        else:
            resolved_version = model_version or _GPU_CATBOOST_BOTORCH_MODEL_VERSION
    elif not used_botorch and used_tabpfn:
        actual_engine = "tabpfn_v2_pareto_gpu"
        claims_botorch = model_version is not None and any(
            tok in model_version.lower() for tok in ("botorch", "qnehvi")
        )
        if use_botorch or claims_botorch:
            resolved_version = _GPU_TABPFN_PARETO_MODEL_VERSION
            warnings.append(
                "BoTorch qNEHVI did not execute during optimization (TabPFN v2 + Pareto ran); "
                f"actual_engine='{actual_engine}', model_version='{resolved_version}'."
            )
        else:
            resolved_version = model_version or _GPU_TABPFN_PARETO_MODEL_VERSION
    else:
        actual_engine = "catboost_pareto_cpu"
        claims_gpu = model_version is not None and any(
            tok in model_version.lower() for tok in ("gpu", "tabpfn", "botorch", "qnehvi")
        )
        if use_botorch or use_tabpfn or claims_gpu:
            resolved_version = DEFAULT_CPU_OPT_MODEL_VERSION
            warnings.append(
                "GPU optimization engines (TabPFN v2 / BoTorch qNEHVI) did not execute; "
                f"CPU fallback ran with actual_engine='{actual_engine}' and "
                f"model_version='{resolved_version}'."
            )
        else:
            resolved_version = model_version or DEFAULT_CPU_OPT_MODEL_VERSION

    return OptimizeResponse(
        model_version=resolved_version,
        actual_engine=actual_engine,
        n_training_samples=n_hist,
        candidates=final_candidates,
        warnings=warnings,
    )


def build_pareto_points(
    candidates: Sequence[CandidateFormulation],
    *,
    primary_property_name: str,
    baseline_cost_per_ton_rub: float | None = None,
    baseline_property_value: float | None = None,
) -> list[ParetoPoint]:
    """Build 2D Pareto projection points (primary property vs cost/ton) for Passport PDF/XLSX."""
    points: list[ParetoPoint] = []

    if baseline_cost_per_ton_rub is not None and baseline_property_value is not None:
        points.append(
            ParetoPoint(
                candidate_id="BASELINE",
                is_baseline=True,
                cost_per_ton_rub=float(baseline_cost_per_ton_rub),
                primary_property_name=primary_property_name,
                primary_property_value=float(baseline_property_value),
                ood_status=OODStatus.IN_DOMAIN,
            )
        )

    for cand in candidates:
        if primary_property_name not in cand.predictions:
            raise ValueError(
                f"Primary property '{primary_property_name}' not found in predictions of "
                f"candidate '{cand.candidate_id}' (available: {sorted(cand.predictions.keys())})."
            )
        points.append(
            ParetoPoint(
                candidate_id=cand.candidate_id,
                is_baseline=False,
                cost_per_ton_rub=float(cand.cost_per_ton_rub),
                primary_property_name=primary_property_name,
                primary_property_value=float(cand.predictions[primary_property_name].y_hat),
                ood_status=cand.ood_status,
            )
        )

    return points
