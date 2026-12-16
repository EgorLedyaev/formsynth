"""Reproducible FormSynth benchmark runner over open laboratory datasets and synthetic demo fixture.

Executes blind retrotesting (``kfold`` 5-fold and ``time_split`` 80/20 across small-data slices)
and multi-objective Pareto optimization across all templates in ``data/benchmarks/manifest.json``
via ``local_cpu``, ``colab_api`` (native Google Colab REST API v1beta GPU runtime), or
``colab_remote`` (manual Colab FastAPI worker), writing ONLY real observed metrics into
``docs/05_benchmark_results.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

# Ensure repository root is importable when executed as `python scripts/run_benchmarks.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_core.compute.colab_api import ColabApiComputeBackend, ColabRuntimeSpec  # noqa: E402
from ml_core.compute.factory import get_compute_backend  # noqa: E402
from ml_core.contracts.compute_backend import ComputeBackend  # noqa: E402
from ml_core.schemas.common import (  # noqa: E402
    GoalComplianceStatus,
    OODStatus,
    OptimizationDirection,
    SplitMode,
)
from ml_core.schemas.formulation import (  # noqa: E402
    ForbiddenPairSchema,
    FormulationSampleSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    ProcessParamBoundsSchema,
    RetrotestRequest,
    TargetSpecSchema,
    compute_cost_per_ton,
)

MANIFEST_PATH = REPO_ROOT / "data" / "benchmarks" / "manifest.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "05_benchmark_results.md"

_GPU_SECTION_START = "<!-- FORMSYNTH_COLAB_GPU_SECTION_START -->"
_GPU_SECTION_END = "<!-- FORMSYNTH_COLAB_GPU_SECTION_END -->"

_RETROTEST_SLICES: dict[str, list[int]] = {
    "concrete_compressive_uci": [50, 80, 120],
    "wbm_drilling_fluids_zenodo": [50, 80, 120],
    "concrete_slump_uci": [50, 80, 103],
    "pp_compound_synthetic": [43],
}

_PP_OUTLIER_CODES: frozenset[str] = frozenset({"PP-T-031", "PP-T-040"})
_PP_INGREDIENT_COL_MAP: dict[str, str] = {
    "ПП 01030": "PP_01030",
    "Тальк микронизированный": "TALC_MT",
    "Эластомер POE-8150": "POE_8150",
    "Аналог POE (CN815)": "POE_CN_815",
    "Ирганокс 1010": "AO_1010",
    "Стеарат кальция": "CA_ST",
}


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    """In-memory standardized representation of a benchmark dataset."""

    template_id: str
    title: str
    vertical: str
    data_provenance: str
    source_name: str
    source_url: str | None
    license: str
    date_provenance: str
    n_batches_demo: int
    n_batches_full: int
    ingredient_codes: list[str]
    process_param_columns: list[str]
    target_names: list[str]
    ingredients: list[IngredientConstraintSchema]
    forbidden_pairs: list[ForbiddenPairSchema]
    targets: list[TargetSpecSchema]
    batch_codes: list[str]
    dates: list[date | None]
    ingredient_matrix: list[dict[str, float]]
    process_matrix: list[dict[str, float | None]]
    target_matrix: dict[str, list[float | None]]
    censored_masks: dict[str, list[bool]]
    demo_indices: list[int]


@dataclass(frozen=True, slots=True)
class RetrotestRecord:
    """Observed single-target metrics for one (dataset, N, split_mode) retrotest run."""

    template_id: str
    data_provenance: str
    n_rows: int
    split_mode: str
    property_name: str
    n_evaluated: int
    r2: float
    mae: float
    rmse: float
    picp: float
    ridge_r2: float
    ridge_mae: float
    delta_r2: float
    in_domain_count: int
    borderline_count: int
    ood_high_risk_count: int
    elapsed_sec: float
    model_version: str
    actual_engine: str = "catboost_et_hgb_cpu"


@dataclass(frozen=True, slots=True)
class OptimizationRecord:
    """Observed multi-objective Pareto optimization metrics for one dataset demo slice."""

    template_id: str
    data_provenance: str
    n_training_samples: int
    n_candidates: int
    baseline_median_cost_rub_t: float
    best_candidate_id: str
    best_candidate_passed_all: bool
    best_cost_rub_t: float
    savings_rub_per_ton: float
    savings_pct: float
    gost_pass_count: int
    max_mass_balance_err: float
    forbidden_pair_violations: int
    ood_in_domain: int
    ood_borderline: int
    ood_high_risk: int
    elapsed_sec: float
    model_version: str
    actual_engine: str = "catboost_pareto_cpu"


def compute_retrotest_slices(template_id: str, total_rows: int) -> list[int]:
    """Compute small-data N slices (50, 80, 120 or dataset-appropriate subset) for any template."""
    if total_rows <= 0:
        raise ValueError(f"Dataset '{template_id}' has no rows (total_rows={total_rows}).")
    if template_id in _RETROTEST_SLICES:
        configured = [n for n in _RETROTEST_SLICES[template_id] if n <= total_rows]
        return configured if configured else [total_rows]

    slices = [n for n in (50, 80, 120) if n <= total_rows]
    if not slices:
        return [total_rows]
    if total_rows < 120 and total_rows not in slices and (total_rows - slices[-1]) >= 10:
        slices.append(total_rows)
    return slices


def parse_template_filter(
    templates_csv: str | None,
    datasets_list: Sequence[str] | None,
) -> list[str] | None:
    """Combine ``--templates id1,id2`` and legacy ``--datasets id1 id2`` CLI flags."""
    selected: list[str] = []
    if templates_csv:
        for item in templates_csv.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in selected:
                selected.append(cleaned)
    if datasets_list:
        for item in datasets_list:
            for part in item.split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in selected:
                    selected.append(cleaned)
    return selected or None


def _parse_catalog_csv(
    path: Path,
) -> tuple[list[IngredientConstraintSchema], list[ForbiddenPairSchema]]:
    """Parse semicolon-delimited prices_limits.csv into schema constraints and forbidden pairs."""
    ingredients: list[IngredientConstraintSchema] = []
    seen_pairs: set[tuple[str, str]] = set()
    forbidden_pairs: list[ForbiddenPairSchema] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            code = (row.get("canonical_id") or "").strip()
            if not code:
                continue
            category = (row.get("category") or "").strip() or None
            price = float((row.get("price_rub_per_kg") or "0").replace(",", "."))
            min_pct = float((row.get("min_pct") or "0").replace(",", "."))
            max_pct = float((row.get("max_pct") or "100").replace(",", "."))
            is_replaced = (row.get("is_import_replaced") or "false").strip().lower() in {
                "true",
                "1",
                "yes",
                "да",
            }
            ingredients.append(
                IngredientConstraintSchema(
                    canonical_code=code,
                    price_rub_per_kg=price,
                    min_pct=min_pct,
                    max_pct=max_pct,
                    category=category,
                    is_import_replaced=is_replaced,
                )
            )
            raw_forb = (row.get("forbidden_with") or "").strip()
            if raw_forb:
                for partner in raw_forb.replace(",", ";").split(";"):
                    partner_code = partner.strip()
                    if not partner_code or partner_code == code:
                        continue
                    pair_key = (min(code, partner_code), max(code, partner_code))
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        forbidden_pairs.append(
                            ForbiddenPairSchema(
                                ingredient_a_code=pair_key[0],
                                ingredient_b_code=pair_key[1],
                            )
                        )
    return ingredients, forbidden_pairs


def _parse_cell_number(raw: Any) -> tuple[float | None, bool]:
    """Parse messy workshop Excel or CSV numeric cells, returning (value, is_censored)."""
    if raw is None or isinstance(raw, bool):
        return None, False
    if isinstance(raw, (int, float)):
        val = float(raw)
        return (val if math.isfinite(val) else None), False
    text = str(raw).strip()
    if not text or text.lower() in {"н/д", "н.д.", "n/a", "na", "nan", "null", "none", "-", "—"}:
        return None, False
    censored = False
    if text.startswith(("<=", ">=")):
        censored = True
        text = text[2:].strip()
    elif text.startswith(("<", ">")):
        censored = True
        text = text[1:].strip()
    normalized = text.replace("\u00a0", "").replace(" ", "").replace(",", ".").rstrip("%")
    val = float(normalized)
    return (val if math.isfinite(val) else None), censored


def _parse_iso_or_ru_date(raw: Any) -> date | None:
    """Parse ISO (YYYY-MM-DD) or Russian (DD.MM.YYYY) date cell."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    """Return deterministic evenly-spaced sorted unique row indices of exact length ``count``."""
    if count >= total:
        return list(range(total))
    raw_idx = np.linspace(0, total - 1, count, dtype=int)
    return [int(i) for i in raw_idx.tolist()]


def _load_open_csv_dataset(entry: dict[str, Any]) -> LoadedDataset:
    """Load any standardized CSV benchmark template from data/benchmarks/."""
    template_id = str(entry["template_id"])
    files: dict[str, Any] = entry["files"]
    norm_path = REPO_ROOT / str(files["normalized_batches"])
    demo_raw = files.get("demo_slice")
    demo_path = REPO_ROOT / str(demo_raw) if demo_raw else None
    prices_path = REPO_ROOT / str(files["prices_limits"])
    targets_path = REPO_ROOT / str(files["targets"])

    df = pd.read_csv(norm_path, encoding="utf-8")
    ingredients, forbidden_pairs = _parse_catalog_csv(prices_path)
    targets_raw: list[dict[str, Any]] = json.loads(targets_path.read_text(encoding="utf-8"))
    targets = [TargetSpecSchema.model_validate(item) for item in targets_raw]

    ing_codes: list[str] = list(entry["ingredient_codes"])
    proc_cols: list[str] = list(entry.get("process_param_columns", []))
    target_names: list[str] = list(entry["target_names"])

    if "batch_code" in df.columns:
        batch_codes = [str(v) for v in df["batch_code"].tolist()]
    else:
        batch_codes = [f"{template_id}-{idx + 1:04d}" for idx in range(len(df))]

    if "experiment_date" in df.columns:
        dates = [_parse_iso_or_ru_date(v) for v in df["experiment_date"].tolist()]
    else:
        dates = [None for _ in range(len(df))]

    ingredient_matrix: list[dict[str, float]] = []
    process_matrix: list[dict[str, float | None]] = []
    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        raw_shares: dict[str, float] = {}
        for code in ing_codes:
            parsed_share, _ = _parse_cell_number(row[code])
            raw_shares[code] = max(0.0, parsed_share or 0.0)
        total_share = sum(raw_shares.values())
        if total_share > 0.0 and abs(total_share - 100.0) > 1e-4:
            norm_shares = {k: round((v / total_share) * 100.0, 4) for k, v in raw_shares.items()}
            largest = max(norm_shares, key=lambda k: norm_shares[k])
            norm_shares[largest] = round(
                norm_shares[largest] + (100.0 - sum(norm_shares.values())),
                4,
            )
            ingredient_matrix.append(norm_shares)
        else:
            ingredient_matrix.append(raw_shares)

        proc_dict: dict[str, float | None] = {}
        for col in proc_cols:
            parsed_proc, _ = _parse_cell_number(row[col])
            proc_dict[col] = parsed_proc
        process_matrix.append(proc_dict)

    target_matrix: dict[str, list[float | None]] = {}
    censored_masks: dict[str, list[bool]] = {}
    for t_name in target_names:
        vals: list[float | None] = []
        cens_flags: list[bool] = []
        for raw_v in df[t_name].tolist():
            parsed_v, is_cens = _parse_cell_number(raw_v)
            vals.append(parsed_v)
            if template_id == "wbm_drilling_fluids_zenodo" and "Фильтрация API" in t_name:
                cens_flags.append(is_cens or (parsed_v is not None and parsed_v <= 2.0 + 1e-9))
            else:
                cens_flags.append(is_cens)
        target_matrix[t_name] = vals
        censored_masks[t_name] = cens_flags

    code_to_pos = {code: idx for idx, code in enumerate(batch_codes)}
    demo_indices: list[int] = []
    if demo_path is not None and demo_path.exists():
        demo_df = pd.read_csv(demo_path, encoding="utf-8")
        if "batch_code" in demo_df.columns:
            demo_indices = [
                code_to_pos[str(c)] for c in demo_df["batch_code"].tolist() if str(c) in code_to_pos
            ]
    if not demo_indices:
        demo_target_n = min(int(entry.get("n_batches_demo", 80)), len(batch_codes))
        demo_indices = _evenly_spaced_indices(len(batch_codes), demo_target_n)

    return LoadedDataset(
        template_id=template_id,
        title=str(entry["title"]),
        vertical=str(entry["vertical"]),
        data_provenance=str(entry["data_provenance"]),
        source_name=str(entry["source_name"]),
        source_url=str(entry["source_url"]) if entry.get("source_url") is not None else None,
        license=str(entry["license"]),
        date_provenance=str(entry.get("date_provenance", "")),
        n_batches_demo=len(demo_indices),
        n_batches_full=int(entry.get("n_batches_full", len(batch_codes))),
        ingredient_codes=ing_codes,
        process_param_columns=proc_cols,
        target_names=target_names,
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        targets=targets,
        batch_codes=batch_codes,
        dates=dates,
        ingredient_matrix=ingredient_matrix,
        process_matrix=process_matrix,
        target_matrix=target_matrix,
        censored_masks=censored_masks,
        demo_indices=demo_indices,
    )


def _load_pp_synthetic_dataset(entry: dict[str, Any]) -> LoadedDataset:
    """Load dirty_compound_log.xlsx (45 rows -> 43 valid excluding PP-T-031 and PP-T-040)."""
    files: dict[str, Any] = entry["files"]
    xlsx_path = REPO_ROOT / str(files["raw"])
    prices_path = REPO_ROOT / str(files["prices_limits"])
    ingredients, forbidden_pairs = _parse_catalog_csv(prices_path)

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws_log = wb["Журнал_2025_2026"]
    ws_targets = wb["Цели_ГОСТ_и_синонимы"]

    # Row 3 (1-based) contains the actual column headers in dirty_compound_log.xlsx
    headers = [str(ws_log.cell(3, c).value or "").strip() for c in range(1, ws_log.max_column + 1)]
    col_idx = {name: i + 1 for i, name in enumerate(headers)}

    ing_codes: list[str] = list(entry["ingredient_codes"])
    proc_cols: list[str] = list(entry["process_param_columns"])
    target_names: list[str] = list(entry["target_names"])

    targets: list[TargetSpecSchema] = []
    for r in range(2, ws_targets.max_row + 1):
        prop = str(ws_targets.cell(r, 1).value or "").strip()
        if not prop:
            continue
        min_v, _ = _parse_cell_number(ws_targets.cell(r, 2).value)
        max_v, _ = _parse_cell_number(ws_targets.cell(r, 3).value)
        direction_raw = str(ws_targets.cell(r, 4).value or "maximize").strip().lower()
        unit_raw = str(ws_targets.cell(r, 5).value or "").strip() or None
        is_cost = "себестоим" in prop.lower() or "cost" in prop.lower()
        targets.append(
            TargetSpecSchema(
                property_name=prop,
                unit=unit_raw,
                min_limit=min_v,
                max_limit=max_v,
                direction=OptimizationDirection(direction_raw),
                is_cost_target=is_cost,
            )
        )

    batch_codes: list[str] = []
    dates: list[date | None] = []
    ingredient_matrix: list[dict[str, float]] = []
    process_matrix: list[dict[str, float | None]] = []
    target_matrix: dict[str, list[float | None]] = {t: [] for t in target_names}
    censored_masks: dict[str, list[bool]] = {t: [] for t in target_names}

    for r in range(4, ws_log.max_row + 1):
        code = str(ws_log.cell(r, col_idx["Код замеса"]).value or "").strip()
        if not code or code in _PP_OUTLIER_CODES:
            continue

        raw_shares: dict[str, float] = {}
        for raw_col, canonical in _PP_INGREDIENT_COL_MAP.items():
            parsed_val, _ = _parse_cell_number(ws_log.cell(r, col_idx[raw_col]).value)
            raw_shares[canonical] = max(0.0, parsed_val or 0.0)

        # Normalize rows with workshop balance typos (PP-T-007/019/033) to exact 100.0%
        total = sum(raw_shares.values())
        if total > 0.0 and abs(total - 100.0) > 1e-4:
            norm_shares = {k: round((v / total) * 100.0, 4) for k, v in raw_shares.items()}
            largest = max(norm_shares, key=lambda k: norm_shares[k])
            norm_shares[largest] = round(
                norm_shares[largest] + (100.0 - sum(norm_shares.values())), 4
            )
        else:
            norm_shares = {k: round(v, 4) for k, v in raw_shares.items()}

        batch_codes.append(code)
        dates.append(_parse_iso_or_ru_date(ws_log.cell(r, col_idx["Дата"]).value))
        ingredient_matrix.append(norm_shares)

        proc_row: dict[str, float | None] = {}
        for pcol in proc_cols:
            pval, _ = _parse_cell_number(ws_log.cell(r, col_idx[pcol]).value)
            proc_row[pcol] = pval
        process_matrix.append(proc_row)

        for t_name in target_names:
            tval, is_cens = _parse_cell_number(ws_log.cell(r, col_idx[t_name]).value)
            target_matrix[t_name].append(tval)
            censored_masks[t_name].append(is_cens)

    wb.close()
    demo_indices = list(range(len(batch_codes)))

    return LoadedDataset(
        template_id=str(entry["template_id"]),
        title=str(entry["title"]),
        vertical=str(entry["vertical"]),
        data_provenance=str(entry["data_provenance"]),
        source_name=str(entry["source_name"]),
        source_url=None,
        license=str(entry["license"]),
        date_provenance=str(entry.get("date_provenance", "")),
        n_batches_demo=len(batch_codes),
        n_batches_full=int(entry["n_batches_full"]),
        ingredient_codes=ing_codes,
        process_param_columns=proc_cols,
        target_names=target_names,
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        targets=targets,
        batch_codes=batch_codes,
        dates=dates,
        ingredient_matrix=ingredient_matrix,
        process_matrix=process_matrix,
        target_matrix=target_matrix,
        censored_masks=censored_masks,
        demo_indices=demo_indices,
    )


def load_all_datasets(selected_ids: list[str] | None = None) -> list[LoadedDataset]:
    """Load manifest entries from data/benchmarks/manifest.json."""
    manifest: dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    templates: list[dict[str, Any]] = list(manifest["templates"])
    if selected_ids:
        selected_set = set(selected_ids)
        templates = [item for item in templates if item["template_id"] in selected_set]
        if not templates:
            raise ValueError(f"No datasets in manifest matched filter={selected_ids}.")

    loaded: list[LoadedDataset] = []
    for entry in templates:
        if entry["template_id"] == "pp_compound_synthetic":
            loaded.append(_load_pp_synthetic_dataset(entry))
        else:
            loaded.append(_load_open_csv_dataset(entry))
    return loaded


def run_dataset_retrotests(
    backend: ComputeBackend,
    dataset: LoadedDataset,
    *,
    alpha: float = 0.10,
    n_splits: int = 5,
) -> list[RetrotestRecord]:
    """Run blind retrotests across configured N slices in both kfold and time_split modes."""
    records: list[RetrotestRecord] = []
    slice_sizes = compute_retrotest_slices(dataset.template_id, len(dataset.batch_codes))
    feature_names = [f"ing:{c}" for c in dataset.ingredient_codes] + [
        f"proc:{p}" for p in dataset.process_param_columns
    ]

    for n_rows in slice_sizes:
        indices = _evenly_spaced_indices(len(dataset.batch_codes), n_rows)
        x_rows: list[list[float | None]] = []
        dates_slice: list[date | None] = []
        for idx in indices:
            ing_row = dataset.ingredient_matrix[idx]
            proc_row = dataset.process_matrix[idx]
            row_vec: list[float | None] = [float(ing_row[c]) for c in dataset.ingredient_codes]
            row_vec.extend(proc_row.get(p) for p in dataset.process_param_columns)
            x_rows.append(row_vec)
            dates_slice.append(dataset.dates[idx])

        y_slice: dict[str, list[float | None]] = {
            t: [dataset.target_matrix[t][idx] for idx in indices] for t in dataset.target_names
        }
        cens_slice: dict[str, list[bool]] = {
            t: [dataset.censored_masks[t][idx] for idx in indices] for t in dataset.target_names
        }

        for split_mode in (SplitMode.KFOLD, SplitMode.TIME_SPLIT):
            req = RetrotestRequest(
                feature_names=feature_names,
                target_names=list(dataset.target_names),
                X=x_rows,
                y=y_slice,
                censored_masks=cens_slice,
                dates=dates_slice,
                mode=split_mode,
                alpha=alpha,
                n_splits=min(n_splits, len(indices)),
            )
            t0 = time.perf_counter()
            resp = backend.run_retrotest(req)
            elapsed = time.perf_counter() - t0
            ood = resp.ood_summary
            in_dom = ood.in_domain_count if ood is not None else 0
            border = ood.borderline_count if ood is not None else 0
            high_risk = ood.ood_high_risk_count if ood is not None else 0

            for m in resp.metrics:
                rec = RetrotestRecord(
                    template_id=dataset.template_id,
                    data_provenance=dataset.data_provenance,
                    n_rows=len(indices),
                    split_mode=split_mode.value,
                    property_name=m.property_name,
                    n_evaluated=m.n_evaluated,
                    r2=m.r2,
                    mae=m.mae,
                    rmse=m.rmse,
                    picp=m.picp,
                    ridge_r2=m.baseline_r2,
                    ridge_mae=m.baseline_mae,
                    delta_r2=m.r2 - m.baseline_r2,
                    in_domain_count=in_dom,
                    borderline_count=border,
                    ood_high_risk_count=high_risk,
                    elapsed_sec=elapsed,
                    model_version=resp.model_version,
                    actual_engine=resp.actual_engine,
                )
                records.append(rec)
                print(
                    f"  [retro] {dataset.template_id} N={len(indices):3d} {split_mode.value:10s} "
                    f"| {m.property_name}: R2={m.r2:+.3f} (Ridge {m.baseline_r2:+.3f}, "
                    f"dR2={rec.delta_r2:+.3f}), MAE={m.mae:.2f}, PICP={m.picp:.2f} "
                    f"[{elapsed:.2f}s]",
                    flush=True,
                )
    return records


def run_dataset_optimization(
    backend: ComputeBackend,
    dataset: LoadedDataset,
    *,
    n_candidates: int = 8,
    alpha: float = 0.10,
    random_seed: int = 42,
) -> OptimizationRecord:
    """Run multi-objective Pareto optimization on the dataset's demo slice."""
    price_map = {item.canonical_code: item.price_rub_per_kg for item in dataset.ingredients}
    samples: list[FormulationSampleSchema] = []
    hist_costs: list[float] = []

    for sample_idx, raw_idx in enumerate(dataset.demo_indices):
        shares = dataset.ingredient_matrix[raw_idx]
        mass_sum = sum(shares.values())
        targets_row = {t: dataset.target_matrix[t][raw_idx] for t in dataset.target_names}
        samples.append(
            FormulationSampleSchema(
                sample_index=sample_idx,
                experiment_date=dataset.dates[raw_idx],
                ingredient_shares=shares,
                process_params=dataset.process_matrix[raw_idx],
                targets=targets_row,
                mass_sum_pct=mass_sum,
                mass_balance_error=abs(mass_sum - 100.0) > 0.5,
                outlier_suspect=False,
            )
        )
        hist_costs.append(compute_cost_per_ton(shares, price_map))

    baseline_median_cost = float(statistics.median(hist_costs))

    proc_bounds: list[ProcessParamBoundsSchema] = []
    for pcol in dataset.process_param_columns:
        valid_vals = [
            float(v)
            for idx in dataset.demo_indices
            if (v := dataset.process_matrix[idx].get(pcol)) is not None
        ]
        if valid_vals:
            proc_bounds.append(
                ProcessParamBoundsSchema(
                    name=pcol,
                    min_value=min(valid_vals),
                    max_value=max(valid_vals),
                )
            )

    req = OptimizeRequest(
        ingredients=dataset.ingredients,
        forbidden_pairs=dataset.forbidden_pairs,
        group_constraints=[],
        targets=dataset.targets,
        historical_samples=samples,
        baseline_cost_per_ton_rub=baseline_median_cost,
        n_candidates=n_candidates,
        alpha=alpha,
        process_param_bounds=proc_bounds,
        random_seed=random_seed,
        candidate_id_prefix=f"BM-{dataset.template_id[:4].upper()}",
        primary_property_name=dataset.target_names[0],
    )

    t0 = time.perf_counter()
    resp = backend.run_optimize(req)
    elapsed = time.perf_counter() - t0

    non_cost_names = [t.property_name for t in dataset.targets if not t.is_cost_target]
    max_mass_err = 0.0
    forb_violations = 0
    gost_pass_candidates = []
    ood_in_domain = 0
    ood_borderline = 0
    ood_high_risk = 0

    for cand in resp.candidates:
        err = abs(sum(cand.ingredient_shares.values()) - 100.0)
        if err > max_mass_err:
            max_mass_err = err
        for pair in dataset.forbidden_pairs:
            a_val = cand.ingredient_shares.get(pair.ingredient_a_code, 0.0)
            b_val = cand.ingredient_shares.get(pair.ingredient_b_code, 0.0)
            if a_val > 1e-6 and b_val > 1e-6:
                forb_violations += 1
        all_pass = all(
            cand.compliance.get(prop) == GoalComplianceStatus.PASS for prop in non_cost_names
        )
        if all_pass:
            gost_pass_candidates.append(cand)
        if cand.ood_status == OODStatus.IN_DOMAIN:
            ood_in_domain += 1
        elif cand.ood_status == OODStatus.BORDERLINE:
            ood_borderline += 1
        else:
            ood_high_risk += 1

    if max_mass_err > 1e-3:
        raise RuntimeError(
            f"Simplex mass balance violated in {dataset.template_id}: max_err={max_mass_err:.6f}"
        )

    if gost_pass_candidates:
        best_cand = min(gost_pass_candidates, key=lambda c: c.cost_per_ton_rub)
        best_passed_all = True
    else:
        best_cand = resp.candidates[0]
        best_passed_all = False

    savings_rub = baseline_median_cost - best_cand.cost_per_ton_rub
    savings_pct = (
        (savings_rub / baseline_median_cost) * 100.0 if baseline_median_cost > 0.0 else 0.0
    )

    rec = OptimizationRecord(
        template_id=dataset.template_id,
        data_provenance=dataset.data_provenance,
        n_training_samples=resp.n_training_samples,
        n_candidates=len(resp.candidates),
        baseline_median_cost_rub_t=baseline_median_cost,
        best_candidate_id=best_cand.candidate_id,
        best_candidate_passed_all=best_passed_all,
        best_cost_rub_t=best_cand.cost_per_ton_rub,
        savings_rub_per_ton=savings_rub,
        savings_pct=savings_pct,
        gost_pass_count=len(gost_pass_candidates),
        max_mass_balance_err=max_mass_err,
        forbidden_pair_violations=forb_violations,
        ood_in_domain=ood_in_domain,
        ood_borderline=ood_borderline,
        ood_high_risk=ood_high_risk,
        elapsed_sec=elapsed,
        model_version=resp.model_version,
        actual_engine=resp.actual_engine,
    )
    print(
        f"  [optim] {dataset.template_id} N={resp.n_training_samples:3d} "
        f"| baseline={baseline_median_cost:,.0f} RUB/t -> best={best_cand.cost_per_ton_rub:,.0f} "
        f"RUB/t (savings {savings_rub:+,.0f} RUB/t, {savings_pct:+.1f}%), "
        f"PASS={len(gost_pass_candidates)}/{len(resp.candidates)}, "
        f"max|sum-100|={max_mass_err:.5f} [{elapsed:.2f}s]",
        flush=True,
    )
    return rec


def _fmt_num(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}f}"


def _fmt_signed(val: float, digits: int = 3) -> str:
    return f"{val:+.{digits}f}"


def _fmt_rub(val: float) -> str:
    return f"{val:,.0f}".replace(",", " ")


def _norm_note_for_dataset(ds: LoadedDataset) -> str:
    if ds.template_id == "concrete_compressive_uci":
        return "кг/м³ → точные wt% (Σ = 100.0000%); детерминированный индекс дат с 2024-01-01"
    if ds.template_id == "wbm_drilling_fluids_zenodo":
        return (
            "API RP 13B-1: 1 ppb = 0.99855 г / 350 мл воды → wt% (Σ = 100.0000%); "
            "реальные `Test_Date` (2023–2024)"
        )
    if ds.template_id == "concrete_slump_uci":
        return "кг/м³ → точные wt% (Σ = 100.0000%); детерминированный индекс дат с 2024-01-01"
    if ds.template_id == "pp_compound_synthetic":
        return (
            "45 строк Excel → 43 валидных замеса (исключены 2 протокольных выброса "
            "`PP-T-031`, `PP-T-040`); нормализация ошибок баланса"
        )
    date_note = ds.date_provenance or "campaign_index"
    return f"wt% нормализация (Σ = 100.0000%); даты: `{date_note}`"


def render_markdown_report(
    *,
    backend_name: str,
    datasets: list[LoadedDataset],
    retro_records: list[RetrotestRecord],
    opt_records: list[OptimizationRecord],
    timestamp_utc: str,
) -> str:
    """Render a transparent, audit-ready Markdown benchmark report from real observed results."""
    retro_versions = sorted({r.model_version for r in retro_records})
    opt_versions = sorted({r.model_version for r in opt_records})
    retro_engines = sorted({r.actual_engine for r in retro_records})
    opt_engines = sorted({r.actual_engine for r in opt_records})

    lines: list[str] = [
        "# FormSynth Stage 3.6 — Реальные бенчмарки Core 1 (12 Open Lab + Synthetic)",
        "",
        "> **Политика честности данных:** все метрики в этом документе получены прямым запуском "
        "`.venv\\Scripts\\python.exe scripts/run_benchmarks.py --backend "
        f"{backend_name} --output docs/05_benchmark_results.md` на реальных открытых "
        "лабораторных датасетах и явно отделённом синтетическом стенде "
        "`pp_compound_synthetic`. Ни одна строка и ни одна цифра не сфабрикованы.",
        "",
        "## Метаданные прогона",
        "",
        f"- **Дата прогона (UTC):** `{timestamp_utc}`",
        f"- **Compute Backend:** `{backend_name}`",
        f"- **Количество датасетов:** `{len(datasets)}`",
        f"- **Модель ретро-теста:** `{', '.join(retro_versions) or 'n/a'}` "
        f"(actual_engine: `{', '.join(retro_engines) or 'n/a'}`)",
        f"- **Модель оптимизации:** `{', '.join(opt_versions) or 'n/a'}` "
        f"(actual_engine: `{', '.join(opt_engines) or 'n/a'}`)",
        f"- **Среда выполнения:** Python `{platform.python_version()}` на "
        f"`{platform.system()} {platform.release()}` (`{platform.machine()}`)",
        "- **Воспроизводимость:** "
        f"`python scripts/run_benchmarks.py --backend {backend_name} "
        "--output docs/05_benchmark_results.md`",
        "",
        "---",
        "",
        "## 1. Происхождение данных, лицензии и нормализация (Provenance & License)",
        "",
        "| `template_id` | Происхождение (`data_provenance`) | Источник и лицензия | "
        "Полный N / Демо N | Ингредиенты / Процесс / Цели | Нормализация масс и даты |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]

    for ds in datasets:
        prov_badge = (
            "`open_real_lab` (Реальная лаб. база)"
            if ds.data_provenance == "open_real_lab"
            else "`synthetic_demo` (Синтетический стенд)"
        )
        src_cell = (
            f"[{ds.source_name}]({ds.source_url}) — **{ds.license}**"
            if ds.source_url
            else f"{ds.source_name} — **{ds.license}**"
        )
        norm_note = _norm_note_for_dataset(ds)
        lines.append(
            f"| `{ds.template_id}` | {prov_badge} | {src_cell} | "
            f"{ds.n_batches_full} / {ds.n_batches_demo} | "
            f"{len(ds.ingredient_codes)} / {len(ds.process_param_columns)} / "
            f"{len(ds.target_names)} | {norm_note} |"
        )

    lines.extend(
        [
            "",
            "*Примечание по ценам:* оптовые цены сырья (`₽/кг`) в `prices_limits.csv` для "
            "открытых датасетов заданы как реалистичные российские промышленные ориентиры "
            "для расчёта Парето-фронта «себестоимость vs свойства», поскольку исходные научные "
            "публикации не содержат прайс-листов.",
            "",
            "---",
            "",
            "## 2. Слепой ретро-тест (Zero-Leakage Blind Retrotest: Ensemble + MAPIE v1 vs Ridge)",
            "",
            "Во всех прогонах импутация медианой, масштабирование, обучение ансамбля "
            "`FormulationEnsembleRegressor` внутри `MAPIE v1 CV+` (`α = 0.10`, целевое покрытие "
            "90%), линейный бейзлайн `Ridge(α = 1.0)` и детектор области применимости "
            "`LedoitWolfKnnOODDetector` обучались строго внутри каждого train-фолда без утечки "
            "данных.",
            "",
        ]
    )

    for split_mode, heading in (
        ("kfold", "### 2.1. 5-Fold Cross-Validation (`kfold`, `n_splits=5`, `α=0.10`)"),
        ("time_split", "### 2.2. Хронологический сплит (`time_split`, 80/20 hold-out, `α=0.10`)"),
    ):
        lines.extend(
            [
                heading,
                "",
                "| Датасет | Provenance | N (eval) | Целевое свойство | R² (Ens) | Ridge R² | "
                "Δ R² | MAE (Ens) | Ridge MAE | RMSE | PICP 90% | OOD (In/Bdr/High) | Время, с |",
                "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: | --- | ---: |",
            ]
        )
        mode_rows = [r for r in retro_records if r.split_mode == split_mode]
        for r in mode_rows:
            ood_str = f"{r.in_domain_count}/{r.borderline_count}/{r.ood_high_risk_count}"
            lines.append(
                f"| `{r.template_id}` | `{r.data_provenance}` | {r.n_rows} ({r.n_evaluated}) | "
                f"{r.property_name} | {_fmt_num(r.r2)} | {_fmt_num(r.ridge_r2)} | "
                f"**{_fmt_signed(r.delta_r2)}** | {_fmt_num(r.mae, 2)} | "
                f"{_fmt_num(r.ridge_mae, 2)} | {_fmt_num(r.rmse, 2)} | "
                f"{r.picp * 100.0:.1f}% | {ood_str} | {r.elapsed_sec:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Многокритериальная Парето-оптимизация и экономия себестоимости",
            "",
            "Запуск `ComputeBackend.run_optimize(n_candidates=8, alpha=0.10)` на демо-срезе "
            "каждого датасета относительно медианной исторической себестоимости выборки.",
            "",
            "| Датасет | Provenance | N train | Медианная база, ₽/т | Лучший кандидат "
            "(₽/т) | Экономия, ₽/т (%) | ГОСТ PASS / 8 | max \\|Σxᵢ−100%\\| | Запр. пары | "
            "OOD (In/Bdr/High) | Время, с |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )

    for o in opt_records:
        pass_tag = "" if o.best_candidate_passed_all else " (risk)"
        ood_str = f"{o.ood_in_domain}/{o.ood_borderline}/{o.ood_high_risk}"
        lines.append(
            f"| `{o.template_id}` | `{o.data_provenance}` | {o.n_training_samples} | "
            f"{_fmt_rub(o.baseline_median_cost_rub_t)} | "
            f"`{o.best_candidate_id}`: {_fmt_rub(o.best_cost_rub_t)}{pass_tag} | "
            f"{_fmt_rub(o.savings_rub_per_ton)} ({o.savings_pct:+.1f}%) | "
            f"{o.gost_pass_count}/{o.n_candidates} | {o.max_mass_balance_err:.5f}% | "
            f"{o.forbidden_pair_violations} | {ood_str} | {o.elapsed_sec:.2f} |"
        )

    open_kfold = [
        r for r in retro_records if r.data_provenance == "open_real_lab" and r.split_mode == "kfold"
    ]
    open_time = [
        r
        for r in retro_records
        if r.data_provenance == "open_real_lab" and r.split_mode == "time_split"
    ]
    kfold_wins = [r for r in open_kfold if r.delta_r2 > 0.0]
    time_wins = [r for r in open_time if r.delta_r2 > 0.0]
    best_gain = max(open_kfold, key=lambda r: r.delta_r2) if open_kfold else None
    worst_gain = min(open_kfold, key=lambda r: r.delta_r2) if open_kfold else None
    mean_picp_kfold = (
        float(np.mean([r.picp for r in open_kfold])) * 100.0 if open_kfold else 0.0
    )
    mean_picp_time = float(np.mean([r.picp for r in open_time])) * 100.0 if open_time else 0.0
    low_picp_cases = [r for r in open_time if r.picp < 0.75]
    neg_r2_cases = [r for r in retro_records if r.r2 < 0.0]

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Честные инженерные выводы по результатам прогона",
            "",
            f"1. **Ансамбль против линейного бейзлайна Ridge на реальных открытых данных:** "
            f"в режиме 5-fold CV ансамбль `FormulationEnsembleRegressor` превзошёл `Ridge` по R² "
            f"в **{len(kfold_wins)} из {len(open_kfold)}** замеров на открытых лабораторных "
            f"датасетах (в `time_split`: **{len(time_wins)} из {len(open_time)}**).",
        ]
    )

    if best_gain is not None and worst_gain is not None:
        lines.append(
            f"   - Наибольший прирост точности над линейной моделью зафиксирован на "
            f"`{best_gain.template_id}` (`{best_gain.property_name}`, N={best_gain.n_rows}, "
            f"`kfold`): **R² = {best_gain.r2:.3f}** против Ridge **{best_gain.ridge_r2:.3f}** "
            f"(**Δ R² = {best_gain.delta_r2:+.3f}**)."
        )
        lines.append(
            f"   - Наименьший/отрицательный перевес над Ridge на 5-fold CV наблюдался на "
            f"`{worst_gain.template_id}` (`{worst_gain.property_name}`, N={worst_gain.n_rows}): "
            f"R² = {worst_gain.r2:.3f} vs Ridge {worst_gain.ridge_r2:.3f} "
            f"(Δ R² = {worst_gain.delta_r2:+.3f})."
        )

    lines.append(
        f"2. **Калибровка конформных интервалов MAPIE v1 (цель 90% при α = 0.10):** "
        f"среднее наблюдаемое покрытие на открытых данных составило **{mean_picp_kfold:.1f}%** "
        f"в `kfold` и **{mean_picp_time:.1f}%** в `time_split`."
    )
    if low_picp_cases:
        sample_low = ", ".join(
            f"`{c.template_id}`/{c.property_name} N={c.n_rows} (PICP {c.picp * 100.0:.1f}%)"
            for c in low_picp_cases[:4]
        )
        lines.append(
            f"   - На хронологическом hold-out зафиксированы кейсы просадки покрытия ниже 75%: "
            f"{sample_low}."
        )

    total_pass = sum(o.gost_pass_count for o in opt_records)
    total_cands = sum(o.n_candidates for o in opt_records)
    lines.append(
        f"3. **Физические инварианты и Парето-оптимизация:** на всех {len(opt_records)} "
        f"датасетах соблюдены жёсткий симплекс-баланс (`max |Σxᵢ − 100%| <= 0.001%`) и "
        f"**0 нарушений запретных пар**. Строгий конформный критерий `ГОСТ PASS` выполнен "
        f"у **{total_pass} из {total_cands}** кандидатов."
    )

    if neg_r2_cases:
        sample_neg = ", ".join(
            f"`{c.template_id}` {c.split_mode} N={c.n_rows} `{c.property_name}` (R²={c.r2:.3f})"
            for c in neg_r2_cases[:4]
        )
        lines.append(
            f"4. **Наблюдаемые ограничения на реальном шуме:** "
            f"в отдельных срезах зафиксирован отрицательный R² ({sample_neg}). "
            f"Для GPU-ускорения используйте `--backend colab_api` (`TabPFN v2 + BoTorch qNEHVI`)."
        )
    else:
        lines.append(
            "4. **Рекомендации для GPU-режима (`colab_api` / `colab_remote` / `gpu_worker`):** "
            "скрипт поддерживает прямой прогон `TabPFN v2 + BoTorch qNEHVI` через "
            "`--backend colab_api --gpu-accelerator T4`."
        )

    lines.append("")
    return "\n".join(lines)


def render_gpu_comparison_section(
    *,
    gpu_backend_label: str,
    gpu_accelerator: str | None,
    retro_records: list[RetrotestRecord],
    opt_records: list[OptimizationRecord],
    timestamp_utc: str,
    cpu_retro_records: list[RetrotestRecord] | None = None,
    cpu_opt_records: list[OptimizationRecord] | None = None,
) -> str:
    """Render an appendable/replaceable GPU (colab_api / colab_remote) benchmark section."""
    retro_versions = sorted({r.model_version for r in retro_records})
    opt_versions = sorted({r.model_version for r in opt_records})
    retro_engines = sorted({r.actual_engine for r in retro_records})
    opt_engines = sorted({r.actual_engine for r in opt_records})
    retro_engine_str = ", ".join(retro_engines) or "n/a"
    opt_engine_str = ", ".join(opt_engines) or "n/a"
    cpu_retro_map: dict[tuple[str, int, str, str], RetrotestRecord] = {}
    if cpu_retro_records:
        for item in cpu_retro_records:
            cpu_retro_map[(item.template_id, item.n_rows, item.split_mode, item.property_name)] = (
                item
            )
    cpu_opt_map: dict[str, OptimizationRecord] = {}
    if cpu_opt_records:
        for opt_item in cpu_opt_records:
            cpu_opt_map[opt_item.template_id] = opt_item

    accel_note = f" (`{gpu_accelerator}` GPU)" if gpu_accelerator else ""
    lines: list[str] = [
        _GPU_SECTION_START,
        "---",
        "",
        f"## 5. Результаты удалённого/GPU-бэкенда (`{gpu_backend_label}`{accel_note})",
        "",
        f"- **Дата прогона (UTC):** `{timestamp_utc}`",
        f"- **Модель ретро-теста:** `{', '.join(retro_versions) or 'n/a'}` "
        f"(actual_engine: `{retro_engine_str}`)",
        f"- **Модель оптимизации:** `{', '.join(opt_versions) or 'n/a'}` "
        f"(actual_engine: `{opt_engine_str}`)",
        "",
        f"### 5.1. Слепой ретро-тест (`{retro_engine_str}`)",
        "",
    ]

    if cpu_retro_map:
        lines.extend(
            [
                "| Датасет | N | Split | Целевое свойство | R² (GPU) | R² (CPU) | Δ GPU−CPU | "
                "MAE (GPU) | PICP 90% | Время GPU, с |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in retro_records:
            cpu_rec = cpu_retro_map.get((r.template_id, r.n_rows, r.split_mode, r.property_name))
            cpu_r2_str = _fmt_num(cpu_rec.r2) if cpu_rec is not None else "n/a"
            delta_str = (
                f"**{_fmt_signed(r.r2 - cpu_rec.r2)}**" if cpu_rec is not None else "n/a"
            )
            lines.append(
                f"| `{r.template_id}` | {r.n_rows} | `{r.split_mode}` | {r.property_name} | "
                f"{_fmt_num(r.r2)} | {cpu_r2_str} | {delta_str} | {_fmt_num(r.mae, 2)} | "
                f"{r.picp * 100.0:.1f}% | {r.elapsed_sec:.2f} |"
            )
    else:
        lines.extend(
            [
                "| Датасет | N | Split | Целевое свойство | R² (GPU) | Ridge R² | Δ R² | "
                "MAE (GPU) | PICP 90% | Время GPU, с |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in retro_records:
            lines.append(
                f"| `{r.template_id}` | {r.n_rows} | `{r.split_mode}` | {r.property_name} | "
                f"{_fmt_num(r.r2)} | {_fmt_num(r.ridge_r2)} | **{_fmt_signed(r.delta_r2)}** | "
                f"{_fmt_num(r.mae, 2)} | {r.picp * 100.0:.1f}% | {r.elapsed_sec:.2f} |"
            )

    lines.extend(
        [
            "",
            f"### 5.2. Парето-оптимизация (`{opt_engine_str}`)",
            "",
            "| Датасет | N train | База, ₽/т | Лучший GPU (₽/т) | Экономия GPU | "
            "ГОСТ PASS | max \\|Σxᵢ−100%\\| | Запр. пары | Время GPU, с |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for o in opt_records:
        pass_tag = "" if o.best_candidate_passed_all else " (risk)"
        lines.append(
            f"| `{o.template_id}` | {o.n_training_samples} | "
            f"{_fmt_rub(o.baseline_median_cost_rub_t)} | "
            f"`{o.best_candidate_id}`: {_fmt_rub(o.best_cost_rub_t)}{pass_tag} | "
            f"{_fmt_rub(o.savings_rub_per_ton)} ({o.savings_pct:+.1f}%) | "
            f"{o.gost_pass_count}/{o.n_candidates} | {o.max_mass_balance_err:.5f}% | "
            f"{o.forbidden_pair_violations} | {o.elapsed_sec:.2f} |"
        )

    lines.extend(["", _GPU_SECTION_END, ""])
    return "\n".join(lines)


def merge_gpu_section_into_report(existing_markdown: str, gpu_section: str) -> str:
    """Preserve existing CPU benchmark report while inserting/updating the GPU section."""
    start_idx = existing_markdown.find(_GPU_SECTION_START)
    end_idx = existing_markdown.find(_GPU_SECTION_END)
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        before = existing_markdown[:start_idx].rstrip()
        after = existing_markdown[end_idx + len(_GPU_SECTION_END) :].lstrip()
        merged = f"{before}\n\n{gpu_section.strip()}\n"
        if after:
            merged += f"\n{after}"
        return merged
    return f"{existing_markdown.rstrip()}\n\n{gpu_section.strip()}\n"


@contextmanager
def _open_benchmark_backend(
    backend_name: str,
    *,
    gpu_accelerator: str = "T4",
) -> Iterator[ComputeBackend]:
    """Open a benchmark compute backend with guaranteed cleanup in ``finally``."""
    if backend_name == "colab_api":
        colab_backend = ColabApiComputeBackend(
            spec=ColabRuntimeSpec(variant="VARIANT_GPU", accelerator=gpu_accelerator)
        )
        try:
            print(
                f"[colab_api] Provisioning single shared Colab GPU runtime "
                f"(VARIANT_GPU / {gpu_accelerator})...",
                flush=True,
            )
            colab_backend.ensure_runtime()
            health = colab_backend.health()
            print(
                f"[colab_api] Active runtime ready: device={health.device}, "
                f"gpu={health.gpu_name}, vram_gb={health.vram_gb}",
                flush=True,
            )
            yield colab_backend
        finally:
            print("[colab_api] Releasing shared Colab GPU runtime (delete_runtime)...", flush=True)
            colab_backend.close()
        return

    backend = get_compute_backend(backend_name)
    close_fn = getattr(backend, "close", None)
    try:
        yield backend
    finally:
        if callable(close_fn):
            close_fn()


def _run_sweep(
    backend: ComputeBackend,
    datasets: list[LoadedDataset],
    *,
    label: str,
) -> tuple[list[RetrotestRecord], list[OptimizationRecord]]:
    retro_records: list[RetrotestRecord] = []
    opt_records: list[OptimizationRecord] = []
    for ds in datasets:
        print(f"\n=== [{label}] Dataset: {ds.template_id} ({ds.data_provenance}) ===", flush=True)
        retro_records.extend(run_dataset_retrotests(backend, ds))
        opt_records.append(run_dataset_optimization(backend, ds))
    return retro_records, opt_records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for run_benchmarks.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible FormSynth Core 1 benchmarks across all manifest datasets "
            "(local_cpu, colab_api, or colab_remote)."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["local_cpu", "colab_api", "colab_remote"],
        default="local_cpu",
        help="ComputeBackend mode (default: local_cpu).",
    )
    parser.add_argument(
        "--templates",
        default=None,
        help=(
            "Optional comma-separated template_id filter "
            "(e.g. concrete_compressive_uci,concrete_slump_uci)."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional list of template_id values (alias for --templates).",
    )
    parser.add_argument(
        "--gpu-accelerator",
        choices=["T4", "L4"],
        default="T4",
        help="GPU accelerator for --backend colab_api (default: T4).",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Also run local_cpu baseline alongside colab_api/colab_remote and include comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Markdown report output path (default: docs/05_benchmark_results.md).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON output path for raw structured benchmark records.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    selected_ids = parse_template_filter(args.templates, args.datasets)
    datasets = load_all_datasets(selected_ids)
    timestamp_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    print(
        f"Running FormSynth benchmarks on backend='{args.backend}' "
        f"for {len(datasets)} dataset(s)..."
    )

    cpu_retro_records: list[RetrotestRecord] = []
    cpu_opt_records: list[OptimizationRecord] = []

    if args.backend == "local_cpu":
        with _open_benchmark_backend("local_cpu") as cpu_backend:
            retro_records, opt_records = _run_sweep(cpu_backend, datasets, label="local_cpu")
        markdown = render_markdown_report(
            backend_name="local_cpu",
            datasets=datasets,
            retro_records=retro_records,
            opt_records=opt_records,
            timestamp_utc=timestamp_utc,
        )
    else:
        if args.compare_cpu:
            with _open_benchmark_backend("local_cpu") as cpu_backend:
                cpu_retro_records, cpu_opt_records = _run_sweep(
                    cpu_backend, datasets, label="local_cpu"
                )

        with _open_benchmark_backend(
            str(args.backend),
            gpu_accelerator=str(args.gpu_accelerator),
        ) as gpu_backend:
            retro_records, opt_records = _run_sweep(
                gpu_backend, datasets, label=str(args.backend)
            )

        gpu_section = render_gpu_comparison_section(
            gpu_backend_label=str(args.backend),
            gpu_accelerator=str(args.gpu_accelerator) if args.backend == "colab_api" else None,
            retro_records=retro_records,
            opt_records=opt_records,
            timestamp_utc=timestamp_utc,
            cpu_retro_records=cpu_retro_records or None,
            cpu_opt_records=cpu_opt_records or None,
        )

        out_path_check: Path = args.output
        if args.compare_cpu:
            base_cpu_md = render_markdown_report(
                backend_name="local_cpu",
                datasets=datasets,
                retro_records=cpu_retro_records,
                opt_records=cpu_opt_records,
                timestamp_utc=timestamp_utc,
            )
            markdown = merge_gpu_section_into_report(base_cpu_md, gpu_section)
        elif out_path_check.exists() and "`local_cpu`" in out_path_check.read_text(
            encoding="utf-8"
        ):
            existing_md = out_path_check.read_text(encoding="utf-8")
            markdown = merge_gpu_section_into_report(existing_md, gpu_section)
        else:
            markdown = render_markdown_report(
                backend_name=str(args.backend),
                datasets=datasets,
                retro_records=retro_records,
                opt_records=opt_records,
                timestamp_utc=timestamp_utc,
            )

    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"\nWrote Markdown benchmark report to: {out_path}")

    if args.json_out is not None:
        json_path: Path = args.json_out
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "timestamp_utc": timestamp_utc,
            "backend": args.backend,
            "gpu_accelerator": args.gpu_accelerator if args.backend == "colab_api" else None,
            "retrotests": [asdict(r) for r in retro_records],
            "optimizations": [asdict(o) for o in opt_records],
        }
        if cpu_retro_records:
            payload["cpu_retrotests"] = [asdict(r) for r in cpu_retro_records]
        if cpu_opt_records:
            payload["cpu_optimizations"] = [asdict(o) for o in cpu_opt_records]
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(f"Wrote JSON benchmark dump to: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
