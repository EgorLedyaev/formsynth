"""Zero-mock tests for Package V ML Core upgrades.

Verifies:
1. Safe native ESOL disk cache (zero pickle in AST/source, cbm + npz + manifest.json,
   fresh-process reload < 1.5 s, prediction consistency < 1e-6, corruption recovery).
2. Specialized SMARTS template priority on BADGE epoxy resin
   (``Glycidyl ether synthesis (epichlorohydrin)`` beats generic Williamson ether cleavage).
3. ``RatioConstraintSchema`` enforcement across ``constraints.py`` and
   ``run_multi_objective_optimization`` (0 violations on all candidates, clean failure on
   infeasible ratios).
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml_core.contracts.errors import ComputeBackendError
from ml_core.formulation.constraints import (
    enumerate_feasible_active_subsets,
    sample_feasible_formulations,
    validate_candidate_constraints,
)
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.molecules.cheminformatics import parse_and_canonicalize
from ml_core.molecules.retrosynthesis import (
    estimate_precursor_cost_rub_per_kg,
    solve_retrosynthesis,
)
from ml_core.molecules.solubility_model import EsolSolubilityPredictor
from ml_core.schemas.common import OptimizationDirection
from ml_core.schemas.formulation import (
    FormulationSampleSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    RatioConstraintSchema,
    TargetSpecSchema,
)


def test_esol_native_disk_cache_zero_pickle_fast_exact_and_self_healing(tmp_path: Path) -> None:
    """solubility_model.py has zero pickle; native cache loads in <1.5s, <1e-6 diff, self-heals."""
    src_path = Path(__file__).resolve().parents[1] / "molecules" / "solubility_model.py"
    source_text = src_path.read_text(encoding="utf-8")
    assert "S301" not in source_text

    tree = ast.parse(source_text, filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "pickle"
        elif isinstance(node, ast.Name):
            assert node.id != "pickle"

    test_smiles = [
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    ]
    test_mols = [parse_and_canonicalize(s)[0] for s in test_smiles]

    # 1. Cold fit creates native directory bundle (manifest.json + calibration.npz + fold_*.cbm).
    cold_pred = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    cold_pred.fit(alpha=0.10)
    assert cold_pred.loaded_from_disk_cache is False

    bundle_dir = cold_pred.cache_path(alpha=0.10)
    assert bundle_dir.is_dir()
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "calibration.npz").is_file()
    assert (bundle_dir / "fold_0.cbm").is_file()
    assert not list(tmp_path.rglob("*.pkl"))

    cold_results = cold_pred.predict_with_ood_batch(test_mols, alpha=0.10)

    # 2. Warm reload in a fresh Python process: < 1.5s and max abs diff < 1e-6.
    probe = (
        "import json, time; from pathlib import Path; "
        "from ml_core.molecules.cheminformatics import parse_and_canonicalize; "
        "from ml_core.molecules.solubility_model import EsolSolubilityPredictor; "
        f"smiles = {test_smiles!r}; cdir = Path({str(tmp_path)!r}); "
        "t0 = time.perf_counter(); "
        "p = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=cdir); "
        "p.fit(alpha=0.10); elapsed = time.perf_counter() - t0; "
        "mols = [parse_and_canonicalize(s)[0] for s in smiles]; "
        "res = p.predict_with_ood_batch(mols, alpha=0.10); "
        "print(json.dumps({'elapsed': elapsed, 'from_cache': p.loaded_from_disk_cache, "
        "'rows': [[iv.y_hat, iv.y_low, iv.y_high, sim, st.value] for iv, sim, st in res]}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    warm = json.loads(proc.stdout.strip().splitlines()[-1])
    assert warm["from_cache"] is True
    assert warm["elapsed"] < 1.5, f"Warm native cache took {warm['elapsed']:.3f}s (>= 1.5s)"

    for (cold_iv, cold_sim, cold_st), warm_row in zip(cold_results, warm["rows"], strict=True):
        assert abs(cold_iv.y_hat - float(warm_row[0])) < 1e-6
        assert abs(cold_iv.y_low - float(warm_row[1])) < 1e-6
        assert abs(cold_iv.y_high - float(warm_row[2])) < 1e-6
        assert abs(cold_sim - float(warm_row[3])) < 1e-6
        assert cold_st.value == warm_row[4]

    # 3. Corrupted manifest.json triggers automatic retrain + clean atomic overwrite.
    (bundle_dir / "manifest.json").write_text("{BROKEN_MANIFEST", encoding="utf-8")
    healed = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    healed.fit(alpha=0.10)
    assert healed.loaded_from_disk_cache is False
    healed_results = healed.predict_with_ood_batch(test_mols, alpha=0.10)
    for (cold_iv, cold_sim, cold_st), (h_iv, h_sim, h_st) in zip(
        cold_results, healed_results, strict=True
    ):
        assert abs(cold_iv.y_hat - h_iv.y_hat) < 1e-6
        assert abs(cold_sim - h_sim) < 1e-6
        assert cold_st == h_st

    reloaded = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    reloaded.fit(alpha=0.10)
    assert reloaded.loaded_from_disk_cache is True


def test_badge_retrosynthesis_prefers_specialized_glycidyl_ether_template() -> None:
    """Specialized Glycidyl ether synthesis outranks generic Williamson ether cleavage on BADGE."""
    badge_smiles = "CC(C)(c1ccc(OCC2CO2)cc1)c1ccc(OCC2CO2)cc1"
    is_solved, steps, precursors, tree = solve_retrosynthesis(badge_smiles, max_depth=4)
    assert is_solved is True
    assert steps == 2
    assert tree.reaction_name == "Glycidyl ether synthesis (epichlorohydrin)"
    assert "ClCC1CO1" in precursors
    cost = estimate_precursor_cost_rub_per_kg(precursors)
    assert cost is not None and cost > 0.0


def test_ratio_constraints_sampling_optimization_and_infeasibility() -> None:
    """RatioConstraintSchema enforces A/B in [0.8, 1.2] with 0 violations and rejects infeasible."""
    ingredients = [
        IngredientConstraintSchema(
            canonical_code="COMP_A", price_rub_per_kg=180.0, min_pct=10.0, max_pct=60.0
        ),
        IngredientConstraintSchema(
            canonical_code="COMP_B", price_rub_per_kg=120.0, min_pct=10.0, max_pct=60.0
        ),
        IngredientConstraintSchema(
            canonical_code="COMP_C", price_rub_per_kg=75.0, min_pct=10.0, max_pct=80.0
        ),
    ]
    ratio_constraints = [
        RatioConstraintSchema(
            name="A/B stoichiometry",
            numerator_code="COMP_A",
            denominator_code="COMP_B",
            min_ratio=0.8,
            max_ratio=1.2,
        )
    ]

    # 1. Direct feasible polytope sampling
    sampled = sample_feasible_formulations(
        ingredients,
        ratio_constraints=ratio_constraints,
        n_samples=150,
        random_seed=42,
    )
    assert len(sampled) >= 100
    for shares in sampled:
        viols = validate_candidate_constraints(
            shares,
            ingredients=ingredients,
            ratio_constraints=ratio_constraints,
            simplex_tol=1e-4,
        )
        assert not viols
        ratio = shares["COMP_A"] / shares["COMP_B"]
        assert 0.8 - 1e-4 <= ratio <= 1.2 + 1e-4

    # 2. Full two-phase multi-objective optimization with ratio constraints
    rng = np.random.default_rng(7)
    samples: list[FormulationSampleSchema] = []
    for idx in range(24):
        a = float(rng.uniform(15.0, 45.0))
        b = float(rng.uniform(15.0, 45.0))
        c = 100.0 - a - b
        if c < 10.0:
            scale = 85.0 / (a + b)
            a *= scale
            b *= scale
            c = 100.0 - a - b
        strength = 20.0 + 0.65 * a + 0.35 * b - 0.15 * c + float(rng.normal(0.0, 0.4))
        samples.append(
            FormulationSampleSchema(
                sample_index=idx,
                ingredient_shares={"COMP_A": a, "COMP_B": b, "COMP_C": c},
                targets={"strength_mpa": strength},
                mass_sum_pct=100.0,
            )
        )

    opt_req = OptimizeRequest(
        ingredients=ingredients,
        ratio_constraints=ratio_constraints,
        targets=[
            TargetSpecSchema(
                property_name="strength_mpa",
                unit="MPa",
                min_limit=30.0,
                direction=OptimizationDirection.MAXIMIZE,
            )
        ],
        historical_samples=samples,
        baseline_cost_per_ton_rub=135_000.0,
        n_candidates=6,
        alpha=0.10,
        random_seed=42,
    )
    opt_resp = run_multi_objective_optimization(opt_req)
    assert len(opt_resp.candidates) == 6
    for cand in opt_resp.candidates:
        viols = validate_candidate_constraints(
            cand.ingredient_shares,
            ingredients=ingredients,
            ratio_constraints=ratio_constraints,
            simplex_tol=1e-4,
        )
        assert not viols
        ratio = cand.ingredient_shares["COMP_A"] / cand.ingredient_shares["COMP_B"]
        assert 0.8 - 1e-4 <= ratio <= 1.2 + 1e-4

    # 3. Incompatible ratio constraints must fail cleanly with ComputeBackendError
    infeasible_ratios = [
        RatioConstraintSchema(
            name="A/B >= 3",
            numerator_code="COMP_A",
            denominator_code="COMP_B",
            min_ratio=3.0,
            max_ratio=None,
        ),
        RatioConstraintSchema(
            name="B/A >= 1",
            numerator_code="COMP_B",
            denominator_code="COMP_A",
            min_ratio=1.0,
            max_ratio=None,
        ),
    ]
    with pytest.raises(ComputeBackendError):
        enumerate_feasible_active_subsets(ingredients, ratio_constraints=infeasible_ratios)
