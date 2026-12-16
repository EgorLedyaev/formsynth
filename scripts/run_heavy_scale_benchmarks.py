"""Heavy-scale industrial stress benchmark (Package G: 620 to 5,035 real rows).

Runs real 5-fold blind retrotesting, constrained multi-objective Pareto optimization
(including Ratio Constraints), Cold-Start DoE, and Custom CSV QSAR on local CPU,
recording exact accuracy (R2 vs Ridge, MAE, PICP 90%), Pareto savings, constraint
violations, wall-clock duration, and peak process RSS memory (MB).
"""

from __future__ import annotations

import csv
import ctypes
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml_core.formulation.constraints import validate_candidate_constraints  # noqa: E402
from ml_core.formulation.doe import generate_cold_start_doe  # noqa: E402
from ml_core.formulation.optimizer import run_multi_objective_optimization  # noqa: E402
from ml_core.formulation.retrotest import run_blind_retrotest  # noqa: E402
from ml_core.molecules.custom_qsar import CustomMolecularQsarPredictor  # noqa: E402
from ml_core.schemas.common import OptimizationDirection, SplitMode  # noqa: E402
from ml_core.schemas.formulation import (  # noqa: E402
    DoeRequest,
    FormulationSampleSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    RatioConstraintSchema,
    RetrotestRequest,
    TargetSpecSchema,
    compute_cost_per_ton,
)

_MANIFEST_PATH = _REPO_ROOT / "data" / "benchmarks" / "manifest.json"
_HEAVY_IDS: tuple[str, ...] = (
    "liion_electrolytes_zenodo",
    "steel_mechanical_mendeley",
    "geopolymer_concrete_zenodo",
    "wbm_drilling_fluids_v2_zenodo",
)


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_rss_mb() -> tuple[float, float]:
    """Return ``(current_rss_mb, peak_rss_mb)`` via native OS API without third-party deps."""
    if sys.platform == "win32":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        hproc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            cur_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
            peak_mb = counters.PeakWorkingSetSize / (1024.0 * 1024.0)
            return cur_mb, peak_mb
    return 0.0, 0.0


def _load_prices_and_limits(path: Path) -> list[IngredientConstraintSchema]:
    items: list[IngredientConstraintSchema] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            items.append(
                IngredientConstraintSchema(
                    canonical_code=row["canonical_id"].strip(),
                    price_rub_per_kg=float(row["price_rub_per_kg"]),
                    min_pct=float(row["min_pct"]),
                    max_pct=float(row["max_pct"]),
                    category=(row.get("category") or "").strip() or None,
                    is_import_replaced=(row.get("is_import_replaced") or "").strip().lower()
                    == "true",
                )
            )
    return items


def _load_targets(path: Path) -> list[TargetSpecSchema]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        TargetSpecSchema(
            property_name=str(item["property_name"]),
            unit=item.get("unit"),
            min_limit=float(item["min_limit"]) if item.get("min_limit") is not None else None,
            max_limit=float(item["max_limit"]) if item.get("max_limit") is not None else None,
            direction=OptimizationDirection(str(item["direction"])),
            is_cost_target=bool(item.get("is_cost_target", False)),
        )
        for item in raw
    ]


def _load_ratio_constraints(path: Path | None) -> list[RatioConstraintSchema]:
    if path is None or not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        RatioConstraintSchema(
            name=str(item["name"]),
            numerator_code=str(item["numerator_code"]),
            denominator_code=str(item["denominator_code"]),
            min_ratio=float(item["min_ratio"]) if item.get("min_ratio") is not None else None,
            max_ratio=float(item["max_ratio"]) if item.get("max_ratio") is not None else None,
        )
        for item in raw
    ]


def _benchmark_dataset(tpl: dict[str, Any]) -> dict[str, Any]:
    tid = str(tpl["template_id"])
    files = tpl["files"]
    csv_path = _REPO_ROOT / files["normalized_batches"]
    prices_path = _REPO_ROOT / files["prices_limits"]
    targets_path = _REPO_ROOT / files["targets"]
    rc_rel = files.get("ratio_constraints")
    rc_path = (_REPO_ROOT / rc_rel) if rc_rel else None

    ingredients = _load_prices_and_limits(prices_path)
    targets = _load_targets(targets_path)
    ratio_constraints = _load_ratio_constraints(rc_path)

    ing_codes = [ing.canonical_code for ing in ingredients]
    proc_cols = [str(c) for c in tpl.get("process_param_columns", [])]
    target_names = [str(t) for t in tpl.get("target_names", [])]
    prices_map = {ing.canonical_code: ing.price_rub_per_kg for ing in ingredients}

    feature_names = [f"ing:{c}" for c in ing_codes] + [f"proc:{p}" for p in proc_cols]
    x_rows: list[list[float | None]] = []
    y_map: dict[str, list[float | None]] = {t: [] for t in target_names}
    dates: list[date | None] = []
    samples: list[FormulationSampleSchema] = []
    hist_costs: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            shares = {c: float(row[c]) for c in ing_codes}
            procs: dict[str, float | None] = {}
            for p in proc_cols:
                raw_p = (row.get(p) or "").strip()
                procs[p] = float(raw_p) if raw_p else None
            tvals: dict[str, float | None] = {}
            for t in target_names:
                raw_t = (row.get(t) or "").strip()
                tvals[t] = float(raw_t) if raw_t else None
                y_map[t].append(tvals[t])

            row_vals: list[float | None] = [float(shares[c]) for c in ing_codes]
            row_vals.extend(procs[p] for p in proc_cols)
            x_rows.append(row_vals)
            raw_d = (row.get("experiment_date") or "").strip()
            exp_d = date.fromisoformat(raw_d) if raw_d else None
            dates.append(exp_d)
            hist_costs.append(compute_cost_per_ton(shares, prices_map))
            samples.append(
                FormulationSampleSchema(
                    sample_index=idx,
                    experiment_date=exp_d,
                    ingredient_shares=shares,
                    process_params=procs,
                    targets=tvals,
                    mass_sum_pct=round(sum(shares.values()), 4),
                )
            )

    t_retro0 = time.perf_counter()
    retro_req = RetrotestRequest(
        feature_names=feature_names,
        target_names=target_names,
        X=x_rows,
        y=y_map,
        dates=dates,
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )
    retro_res = run_blind_retrotest(retro_req)
    retro_sec = time.perf_counter() - t_retro0

    median_cost = float(np.median(hist_costs))
    t_opt0 = time.perf_counter()
    opt_req = OptimizeRequest(
        ingredients=ingredients,
        ratio_constraints=ratio_constraints,
        targets=targets,
        historical_samples=samples,
        baseline_cost_per_ton_rub=median_cost,
        n_candidates=8,
        alpha=0.10,
        random_seed=42,
        candidate_id_prefix=f"HVY-{tid[:4].upper()}",
    )
    opt_res = run_multi_objective_optimization(opt_req)
    opt_sec = time.perf_counter() - t_opt0

    total_viols = 0
    max_simplex_err = 0.0
    for cand in opt_res.candidates:
        max_simplex_err = max(max_simplex_err, abs(sum(cand.ingredient_shares.values()) - 100.0))
        viols = validate_candidate_constraints(
            cand.ingredient_shares,
            ingredients=ingredients,
            ratio_constraints=ratio_constraints,
            simplex_tol=1e-4,
        )
        total_viols += len(viols)

    best_cand = min(opt_res.candidates, key=lambda c: c.cost_per_ton_rub)
    cur_rss, peak_rss = _get_rss_mb()

    out = {
        "template_id": tid,
        "raw_format": Path(files["raw"]).suffix.lstrip(".").upper(),
        "n_rows": len(samples),
        "n_unique_formulations": retro_res.n_unique_formulations,
        "duplicate_formulation_rows": retro_res.duplicate_formulation_rows,
        "split_strategy_applied": retro_res.split_strategy_applied,
        "overlap_formulations_pct": retro_res.overlap_formulations_pct,
        "n_features": len(feature_names),
        "n_ratio_constraints": len(ratio_constraints),
        "retro_sec": round(retro_sec, 2),
        "opt_sec": round(opt_sec, 2),
        "total_sec": round(retro_sec + opt_sec, 2),
        "cur_rss_mb": round(cur_rss, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "metrics": [
            {
                "property": m.property_name,
                "r2": round(m.r2, 4),
                "ridge_r2": round(m.baseline_r2, 4),
                "mae": round(m.mae, 4),
                "picp_pct": round(m.picp * 100.0, 1),
                "n_evaluated": m.n_evaluated,
            }
            for m in retro_res.metrics
        ],
        "median_cost_rub": round(median_cost, 1),
        "best_cost_rub": round(best_cand.cost_per_ton_rub, 1),
        "best_savings_rub": round(best_cand.savings_rub_per_ton or 0.0, 1),
        "best_savings_pct": round(best_cand.savings_pct or 0.0, 1),
        "pass_count": sum(
            1
            for c in opt_res.candidates
            if all(v.value == "PASS" for v in c.compliance.values())
        ),
        "constraint_violations": total_viols,
        "max_simplex_err": round(max_simplex_err, 6),
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def _measure_doe_and_custom_qsar(manifest_templates: list[dict[str, Any]]) -> dict[str, Any]:
    geo_tpl = next(
        t for t in manifest_templates if t["template_id"] == "geopolymer_concrete_zenodo"
    )
    ings = _load_prices_and_limits(_REPO_ROOT / geo_tpl["files"]["prices_limits"])
    rcs = _load_ratio_constraints(_REPO_ROOT / geo_tpl["files"]["ratio_constraints"])

    t0 = time.perf_counter()
    doe_res = generate_cold_start_doe(
        DoeRequest(
            ingredients=ings,
            ratio_constraints=rcs,
            n_experiments=16,
            random_seed=42,
        )
    )
    doe_ms = (time.perf_counter() - t0) * 1000.0
    doe_viols = sum(
        len(
            validate_candidate_constraints(
                exp.ingredient_shares,
                ingredients=ings,
                ratio_constraints=rcs,
                simplex_tol=1e-4,
            )
        )
        for exp in doe_res.experiments
    )

    esol_csv = _REPO_ROOT / "data" / "benchmarks" / "esol_solubility" / "delaney-processed.csv"
    with esol_csv.open("rb") as f:
        lines = [f.readline() for _ in range(151)]  # header + 150 real molecules
    t_q0 = time.perf_counter()
    qsar = CustomMolecularQsarPredictor.train_from_csv(
        b"".join(lines),
        target_column="measured log solubility in mols per litre",
        property_name="Растворимость logS (Custom QSAR)",
        unit="log(mol/L)",
        alpha=0.10,
        random_seed=42,
    )
    qsar_sec = time.perf_counter() - t_q0

    return {
        "doe": {
            "n_experiments": doe_res.n_experiments,
            "elapsed_ms": round(doe_ms, 1),
            "min_pairwise_distance": round(doe_res.min_pairwise_distance, 4),
            "space_filling_score": round(doe_res.space_filling_score, 4),
            "violations": doe_viols,
            "max_simplex_err": round(
                max(abs(e.mass_sum_pct - 100.0) for e in doe_res.experiments), 6
            ),
        },
        "custom_qsar": {
            "n_samples": qsar.metadata.n_samples,
            "n_unique_inchikeys": qsar.metadata.n_unique_inchikeys,
            "cv_r2": qsar.metadata.cv_r2,
            "cv_mae": qsar.metadata.cv_mae,
            "cv_picp_pct": round(qsar.metadata.cv_picp * 100.0, 1),
            "train_sec": round(qsar_sec, 2),
        },
    }


def main() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {t["template_id"]: t for t in manifest["templates"]}

    for tid in _HEAVY_IDS:
        _benchmark_dataset(by_id[tid])
    extras = _measure_doe_and_custom_qsar(manifest["templates"])
    print("EXTRAS:", json.dumps(extras, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
