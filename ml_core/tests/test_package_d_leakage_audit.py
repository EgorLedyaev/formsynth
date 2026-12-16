"""Package D: Adversarial ML leakage audit tests (zero mocks, real models & datasets)."""

from __future__ import annotations

import csv
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.ensemble import build_formulation_pipeline
from ml_core.formulation.retrotest import compute_formulation_groups, run_blind_retrotest
from ml_core.molecules.custom_qsar import CustomMolecularQsarPredictor
from ml_core.schemas.common import SplitMode
from ml_core.schemas.formulation import RetrotestRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
STEEL_CSV = (
    REPO_ROOT / "data" / "benchmarks" / "steel_mechanical_mendeley" / "normalized_batches.csv"
)


def test_adversarial_y_scrambling_with_5x_duplicated_formulations() -> None:
    """5x exact formulation replicates + random y must trigger GroupKFold and give R2 < 0.15."""
    rng = np.random.default_rng(2026)
    n_unique = 30
    reps = 5
    # Generate 30 unique simplex formulations across 5 ingredients
    raw = rng.dirichlet(np.ones(5), size=n_unique) * 100.0
    x_unique = np.round(raw, 4)
    x_unique[:, -1] = np.round(100.0 - np.sum(x_unique[:, :-1], axis=1), 4)

    # Repeat each formulation 5 times with varying process temperature & purely random target y
    x_rows: list[list[float | None]] = []
    y_vals: list[float | None] = []
    # Assign ONE random y per unique formulation + tiny measurement noise so naive KFold would
    # get R2 ~ 0.99 by memorizing replicates, whereas GroupKFold must collapse to R2 < 0.15!
    unique_random_y = rng.normal(loc=50.0, scale=15.0, size=n_unique)
    for idx in range(n_unique):
        for r in range(reps):
            temp = float(180.0 + 5.0 * r)
            row: list[float | None] = [*(float(v) for v in x_unique[idx]), temp]
            x_rows.append(row)
            y_vals.append(float(unique_random_y[idx] + rng.normal(0.0, 0.2)))

    req = RetrotestRequest(
        feature_names=["ing:A", "ing:B", "ing:C", "ing:D", "ing:E", "proc:Temp_C"],
        target_names=["Random_Target"],
        X=x_rows,
        y={"Random_Target": y_vals},
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )
    res = run_blind_retrotest(req)

    assert res.split_strategy_applied == "group_kfold_by_formulation"
    assert res.n_unique_formulations == n_unique
    assert res.duplicate_formulation_rows == n_unique * (reps - 1)
    assert res.overlap_formulations_pct == 0.0

    m = res.metrics[0]
    assert m.r2 < 0.15, f"Expected R2 < 0.15 under 5x-replicated Y-scrambling, got {m.r2:.4f}"


def test_canary_x_test_isolation_zero_divergence() -> None:
    """Corrupting one test row with extreme 1e6 outliers must cause 0.0 change on other rows."""
    rng = np.random.default_rng(77)
    n_train = 60
    x_tr = rng.dirichlet(np.ones(4), size=n_train) * 100.0
    y_tr = (
        0.5 * x_tr[:, 0]
        + 0.3 * x_tr[:, 1]
        - 0.01 * (x_tr[:, 2] ** 2)
        + rng.normal(0, 1.0, n_train)
    )

    x_test_clean = rng.dirichlet(np.ones(4), size=12) * 100.0
    x_test_canary = x_test_clean.copy()
    x_test_canary[0] = np.array([1e6, -1e6, 1e6, 1e6], dtype=np.float64)

    pipe = build_formulation_pipeline(use_tabpfn=False, device="cpu", random_state=42)
    conformal = MapieConformalPredictor(pipe, alpha=0.10, cv=5, random_state=42)
    conformal.fit(x_tr, y_tr, groups=compute_formulation_groups(x_tr))

    hat_clean, low_clean, high_clean = conformal.predict_interval(x_test_clean)
    hat_canary, low_canary, high_canary = conformal.predict_interval(x_test_canary)

    # Rows 1..11 MUST be bit-for-bit identical (0.0 absolute divergence)
    assert float(np.max(np.abs(hat_clean[1:] - hat_canary[1:]))) == 0.0
    assert float(np.max(np.abs(low_clean[1:] - low_canary[1:]))) == 0.0
    assert float(np.max(np.abs(high_clean[1:] - high_canary[1:]))) == 0.0


def test_core2_custom_qsar_inchikey_duplicate_smiles_zero_leakage() -> None:
    """3x duplicated molecules via non-canonical SMILES + random y must give cv_r2 < 0.20."""
    # 20 distinct real organic molecules, each encoded in 3 different valid non-canonical SMILES
    mol_variants: list[tuple[str, str, str]] = [
        ("CCO", "OCC", "C(O)C"),
        ("CCCO", "OCCC", "C(C)CO"),
        ("CCCCO", "OCCCC", "C(CC)CO"),
        ("CC(=O)O", "OC(=O)C", "CC(O)=O"),
        ("CCC(=O)O", "OC(=O)CC", "C(C)C(=O)O"),
        ("c1ccccc1O", "Oc1ccccc1", "c1cc(O)ccc1"),
        ("c1ccccc1C", "Cc1ccccc1", "c1ccc(C)cc1"),
        ("c1ccccc1Cl", "Clc1ccccc1", "c1cc(Cl)ccc1"),
        ("c1ccccc1N", "Nc1ccccc1", "c1ccc(N)cc1"),
        ("c1ccccc1C(=O)O", "O=C(O)c1ccccc1", "OC(=O)c1ccccc1"),
        ("CC(=O)Nc1ccc(O)cc1", "Oc1ccc(NC(C)=O)cc1", "CC(=O)Nc1ccc(cc1)O"),
        ("CCOC(=O)C", "CC(=O)OCC", "C(=O)(C)OCC"),
        ("CCOCC", "C(C)OCC", "C(OCC)C"),
        ("CC(C)O", "OC(C)C", "C(O)(C)C"),
        ("CC(C)CO", "OCC(C)C", "C(C)(C)CO"),
        ("CCCCN", "NCCCC", "C(CC)CN"),
        ("CCNCC", "C(C)NCC", "N(CC)CC"),
        ("CC(=O)C", "C(=O)(C)C", "CC(C)=O"),
        ("CCC(=O)C", "CC(=O)CC", "C(C)(=O)CC"),
        ("c1ccncc1", "n1ccccc1", "c1cnccc1"),
    ]

    rng = np.random.default_rng(1337)
    unique_y = rng.normal(loc=100.0, scale=25.0, size=len(mol_variants))

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["smiles", "scrambled_target"])
    for idx, variants in enumerate(mol_variants):
        for smi in variants:
            writer.writerow([smi, f"{unique_y[idx] + rng.normal(0.0, 0.1):.4f}"])

    predictor = CustomMolecularQsarPredictor.train_from_csv(
        buf.getvalue().encode("utf-8"),
        target_column="scrambled_target",
        property_name="Scrambled Prop",
        alpha=0.10,
        random_seed=42,
        iterations=120,
    )

    assert predictor.metadata.n_samples == 60
    assert predictor.metadata.n_unique_inchikeys == 20
    assert predictor.metadata.cv_r2 < 0.20, (
        f"Expected cv_r2 < 0.20 on 3x InChIKey-duplicated scrambled QSAR, "
        f"got {predictor.metadata.cv_r2:.4f}"
    )


def test_time_split_preserves_date_boundary_and_reports_overlap() -> None:
    """time_split must not split same-date replicates across boundary and must report overlap %."""
    x_rows: list[list[float | None]] = []
    y_vals: list[float | None] = []
    dates: list[date | None] = []
    base_d = date(2025, 1, 1)

    # 20 rows across 4 distinct dates (5 rows per date); last date repeats formulations from day 1
    for day_idx in range(4):
        d = base_d + timedelta(days=day_idx)
        for rep in range(5):
            # Day 3 intentionally reuses exact compositions from Day 0 -> 100% overlap in test
            comp_id = rep if day_idx in (0, 3) else (rep + 10 * day_idx)
            a = 50.0 + float(comp_id % 10) * 3.0
            b = 100.0 - a
            x_rows.append([a, b])
            y_vals.append(2.0 * a + 0.5 * b)
            dates.append(d)

    req = RetrotestRequest(
        feature_names=["ing:A", "ing:B"],
        target_names=["Y"],
        X=x_rows,
        y={"Y": y_vals},
        dates=dates,
        mode=SplitMode.TIME_SPLIT,
        alpha=0.10,
    )
    res = run_blind_retrotest(req)

    assert res.split_strategy_applied == "time_split"
    assert res.overlap_formulations_pct == pytest.approx(100.0)
    eval_dates = {dates[pt.row_index] for pt in res.predictions["Y"]}
    train_indices = set(range(len(x_rows))) - {pt.row_index for pt in res.predictions["Y"]}
    train_dates = {dates[i] for i in train_indices}
    # No date is sliced in half between train and test
    assert eval_dates.isdisjoint(train_dates)


def test_real_steel_mechanical_mendeley_forensic_group_kfold() -> None:
    """Real steel_mechanical_mendeley (3,234 rows / 346 unique alloys) uses honest GroupKFold."""
    if not STEEL_CSV.is_file():
        pytest.skip("steel_mechanical_mendeley normalized_batches.csv not present")

    manifest = json.loads(
        (REPO_ROOT / "data" / "benchmarks" / "manifest.json").read_text(encoding="utf-8")
    )
    steel_tpl = next(
        t for t in manifest["templates"] if t["template_id"] == "steel_mechanical_mendeley"
    )
    ing_cols: list[str] = list(steel_tpl["ingredient_codes"])
    proc_cols: list[str] = list(steel_tpl["process_param_columns"])
    target_col: str = str(steel_tpl["target_names"][0])

    with STEEL_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        all_rows = list(reader)

    feature_names = [f"ing:{c}" for c in ing_cols] + [f"proc:{p}" for p in proc_cols]
    x_rows: list[list[float | None]] = []
    y_vals: list[float | None] = []
    for row in all_rows:
        vec: list[float | None] = [float(row[c]) for c in ing_cols]
        for p in proc_cols:
            raw_p = (row.get(p) or "").strip()
            vec.append(float(raw_p) if raw_p else None)
        x_rows.append(vec)
        raw_t = (row.get(target_col) or "").strip()
        y_vals.append(float(raw_t) if raw_t else None)

    req = RetrotestRequest(
        feature_names=feature_names,
        target_names=[target_col],
        X=x_rows,
        y={target_col: y_vals},
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )
    res = run_blind_retrotest(req)

    assert res.split_strategy_applied == "group_kfold_by_formulation"
    assert res.n_unique_formulations == 346
    assert res.duplicate_formulation_rows == len(all_rows) - 346
    assert res.overlap_formulations_pct == 0.0

    uts_metric = res.metrics[0]
    # Honest GroupKFold UTS R2 must NOT be inflated to the leaky 0.86 KFold number
    assert uts_metric.r2 < 0.78, (
        f"Expected honest GroupKFold UTS R2 < 0.78 (non-leaky), got {uts_metric.r2:.4f}"
    )
    assert uts_metric.picp >= 0.80
