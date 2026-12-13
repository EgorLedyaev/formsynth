"""Permanent zero-mock Y-scrambling & Red-Team regression suite for FormSynth ML Core.

STRICT INVARIANTS VERIFIED:
- Zero mocks, zero patching, zero fabricated stubs.
- Zero top-level imports of heavy GPU packages (PyTorch, TabPFN, BoTorch, Chemprop, REINVENT,
  AiZynthFinder).
- Y-scrambling permutation tests on Core 1 real open lab datasets (UCI Concrete, Zenodo WBM)
  and Core 2 MoleculeNet ESOL (InChIKey-grouped 5-fold GroupKFold CV).
- Replicated DOE OOD stability (med_knn=0 guard on liquisolid_tablets_zenodo).
- Core 1 Optimizer ALL_PASS Tier 0 selection on scm_microsilica_concrete_zenodo.
- Core 2 Retrosynthesis cyclic lactone (!@) & heavy-atom conservation regression guard.
- Honest actual_engine & model_version reporting on CPU fallback across Core 1 & Core 2.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
from scripts.run_benchmarks import (
    _evenly_spaced_indices,
    load_all_datasets,
    run_dataset_optimization,
)

from ml_core.compute.local_cpu import LocalCPUBackend
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.optimizer import (
    DEFAULT_CPU_OPT_MODEL_VERSION,
    DEFAULT_GPU_OPT_MODEL_VERSION,
    run_multi_objective_optimization,
)
from ml_core.formulation.retrotest import (
    DEFAULT_CPU_MODEL_VERSION,
    DEFAULT_GPU_MODEL_VERSION,
    run_blind_retrotest,
)
from ml_core.molecules._rdkit_loader import Chem
from ml_core.molecules.cheminformatics import validate_molecule
from ml_core.molecules.generator import (
    DEFAULT_CPU_MOLECULE_MODEL_VERSION,
    DEFAULT_GPU_MOLECULE_MODEL_VERSION,
    generate_molecular_candidates,
)
from ml_core.molecules.retrosynthesis import solve_retrosynthesis
from ml_core.molecules.solubility_model import EsolSolubilityPredictor
from ml_core.schemas.common import (
    ComputeBackendType,
    OODStatus,
    OptimizationDirection,
    SplitMode,
)
from ml_core.schemas.formulation import (
    FormulationSampleSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    RetrotestRequest,
    TargetSpecSchema,
)
from ml_core.schemas.molecules import (
    MoleculeGenerateRequest,
    MoleculeValidateRequest,
    RetrosynthesisNode,
)

ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
SDS_SMILES = "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"
EPSILON_CAPROLACTONE_SMILES = "O=C1CCCCCO1"


def _assert_tree_heavy_atom_conservation(node: RetrosynthesisNode) -> None:
    """Recursively verify heavy-atom conservation across every disconnection step."""
    parent_mol = Chem.MolFromSmiles(node.smiles)
    assert parent_mol is not None
    if not node.children:
        return

    parent_heavy = int(parent_mol.GetNumHeavyAtoms())
    child_heavies: list[int] = []
    for child in node.children:
        child_mol = Chem.MolFromSmiles(child.smiles)
        assert child_mol is not None
        child_heavies.append(int(child_mol.GetNumHeavyAtoms()))
        _assert_tree_heavy_atom_conservation(child)

    total_child_heavy = sum(child_heavies)
    assert parent_heavy - 2 <= total_child_heavy <= parent_heavy + 2, (
        f"Heavy-atom conservation violated at {node.smiles} ({parent_heavy} heavy atoms) "
        f"-> {[c.smiles for c in node.children]} (sum={total_child_heavy} heavy atoms)"
    )


def test_y_scrambling_no_leakage_core1_concrete_and_wbm() -> None:
    """Real y achieves strong R2 (>0.55) while randomly permuted y collapses to R2 <= 0.10."""
    backend = LocalCPUBackend()
    datasets = load_all_datasets(["concrete_compressive_uci", "wbm_drilling_fluids_zenodo"])
    assert len(datasets) == 2

    rng = np.random.default_rng(20260413)
    for ds in datasets:
        indices = _evenly_spaced_indices(len(ds.batch_codes), 80)
        feature_names = list(ds.ingredient_codes) + list(ds.process_param_columns)
        x_rows: list[list[float | None]] = []
        dates_slice: list[date | None] = []
        for idx in indices:
            row_vec: list[float | None] = [
                float(ds.ingredient_matrix[idx][code]) for code in ds.ingredient_codes
            ]
            row_vec.extend(ds.process_matrix[idx].get(col) for col in ds.process_param_columns)
            x_rows.append(row_vec)
            dates_slice.append(ds.dates[idx])

        y_real: dict[str, list[float | None]] = {
            t: [ds.target_matrix[t][idx] for idx in indices] for t in ds.target_names
        }
        y_scrambled: dict[str, list[float | None]] = {}
        for t_name, values in y_real.items():
            non_null_pairs = [
                (pos, float(val)) for pos, val in enumerate(values) if val is not None
            ]
            non_null_pos = [pos for pos, _ in non_null_pairs]
            non_null_vals = np.asarray([val for _, val in non_null_pairs], dtype=np.float64)
            permuted_vals = rng.permutation(non_null_vals).tolist()
            scrambled_col: list[float | None] = [None] * len(values)
            for pos, perm_val in zip(non_null_pos, permuted_vals, strict=True):
                scrambled_col[pos] = float(perm_val)
            y_scrambled[t_name] = scrambled_col

        req_real = RetrotestRequest(
            feature_names=feature_names,
            target_names=list(ds.target_names),
            X=x_rows,
            y=y_real,
            dates=dates_slice,
            mode=SplitMode.KFOLD,
            alpha=0.10,
            n_splits=5,
        )
        req_scrambled = req_real.model_copy(update={"y": y_scrambled})

        resp_real = backend.run_retrotest(req_real)
        resp_scrambled = backend.run_retrotest(req_scrambled)

        assert resp_real.actual_engine == "catboost_et_hgb_cpu"
        assert resp_scrambled.actual_engine == "catboost_et_hgb_cpu"

        for real_m, scr_m in zip(resp_real.metrics, resp_scrambled.metrics, strict=True):
            assert real_m.property_name == scr_m.property_name
            assert real_m.r2 > 0.55, (
                f"{ds.template_id}/{real_m.property_name}: expected real R2 > 0.55, "
                f"got {real_m.r2:.4f}"
            )
            assert scr_m.r2 <= 0.10, (
                f"{ds.template_id}/{scr_m.property_name}: Y-scrambling leakage suspected! "
                f"Expected scrambled R2 <= 0.10, got {scr_m.r2:.4f}"
            )


def test_y_scrambling_no_leakage_core2_esol() -> None:
    """ESOL 5-fold GroupKFold (InChIKey-grouped) CV has real R2 > 0.75 and scrambled R2 <= 0.10."""
    predictor = EsolSolubilityPredictor(alpha=0.10, random_seed=42)
    real_metrics = predictor.evaluate_5fold_cv(alpha=0.10)

    assert real_metrics["n_evaluated"] == 1128.0
    assert real_metrics["n_unique_inchikeys"] < real_metrics["n_evaluated"]
    assert real_metrics["r2"] > 0.75, f"Expected ESOL GroupKFold R2 > 0.75, got {real_metrics}"
    assert real_metrics["picp"] >= 0.80, f"Expected ESOL PICP >= 0.80, got {real_metrics}"

    _, y_true, _ = predictor._ensure_dataset_loaded()
    rng = np.random.default_rng(20260413)
    y_permuted = rng.permutation(y_true)
    scrambled_metrics = predictor.evaluate_5fold_cv(alpha=0.10, y_override=y_permuted)

    assert scrambled_metrics["r2"] <= 0.10, (
        f"ESOL Y-scrambling leakage suspected! Expected scrambled R2 <= 0.10, "
        f"got {scrambled_metrics['r2']:.4f}"
    )


def test_ood_detector_replicated_doe_med_knn_zero_does_not_explode() -> None:
    """Replicated DOE datasets (>=50% duplicate X rows) never explode OOD scores."""
    # 1. Direct unit test on heavily replicated DOE matrix (10 replicates of 6 distinct points).
    distinct_points = np.array(
        [
            [60.0, 25.0, 15.0, 200.0],
            [65.0, 20.0, 15.0, 205.0],
            [70.0, 20.0, 10.0, 210.0],
            [70.0, 15.0, 15.0, 215.0],
            [75.0, 15.0, 10.0, 220.0],
            [62.0, 23.0, 15.0, 208.0],
        ],
        dtype=np.float64,
    )
    replicated_x = np.repeat(distinct_points, repeats=10, axis=0)
    detector = LedoitWolfKnnOODDetector().fit(replicated_x)

    assert np.isfinite(detector.p90_threshold) and detector.p90_threshold > 0.0
    assert detector.p97_threshold >= detector.p90_threshold

    in_domain_query = np.vstack(
        [
            distinct_points[0],
            0.5 * (distinct_points[0] + distinct_points[2]),
            np.mean(distinct_points, axis=0),
        ]
    )
    extreme_query = np.array([[5.0, 90.0, 5.0, 450.0]], dtype=np.float64)

    scored_in = detector.score_points(in_domain_query)
    for status, dist in scored_in:
        assert status == OODStatus.IN_DOMAIN, f"Expected IN_DOMAIN, got {status} (dist={dist})"
        assert dist < 5.0

    scored_out = detector.score_points(extreme_query)
    assert scored_out[0][0] == OODStatus.OOD_HIGH_RISK
    assert scored_out[0][1] > detector.p97_threshold

    # 2. Live benchmark regression check on liquisolid_tablets_zenodo (N=80, 8 unique x 10 reps).
    ds = load_all_datasets(["liquisolid_tablets_zenodo"])[0]
    backend = LocalCPUBackend()
    rec = run_dataset_optimization(backend, ds)
    assert rec.ood_in_domain + rec.ood_borderline > 0, (
        "liquisolid_tablets_zenodo candidates regressed to 100% OOD_HIGH_RISK "
        f"(OOD={rec.ood_in_domain}/{rec.ood_borderline}/{rec.ood_high_risk})"
    )


def test_optimizer_selects_all_pass_tier_candidates() -> None:
    """Optimizer Tier-0 ALL_PASS hierarchy selects GOST-passing candidates on scm_microsilica."""
    ds = load_all_datasets(["scm_microsilica_concrete_zenodo"])[0]
    backend = LocalCPUBackend()
    rec = run_dataset_optimization(backend, ds)

    assert rec.gost_pass_count >= 1, (
        f"Expected ALL_PASS candidates on scm_microsilica_concrete_zenodo, "
        f"got {rec.gost_pass_count}/{rec.n_candidates}"
    )
    assert rec.best_candidate_passed_all is True
    assert rec.actual_engine == "catboost_pareto_cpu"


def test_retrosynthesis_rejects_cyclic_ring_duplication_and_conserves_atoms() -> None:
    """Cyclic lactone (epsilon-caprolactone) never duplicates ring atoms; real molecules solve."""
    # 1. Cyclic lactone must NOT falsely split into 13-heavy-atom valeric acid + 1-pentanol.
    capro_mol = Chem.MolFromSmiles(EPSILON_CAPROLACTONE_SMILES)
    assert capro_mol is not None
    capro_heavy = int(capro_mol.GetNumHeavyAtoms())  # 8 heavy atoms

    capro_solved, _capro_steps, capro_precursors, capro_tree = solve_retrosynthesis(
        EPSILON_CAPROLACTONE_SMILES,
        max_depth=4,
    )
    _assert_tree_heavy_atom_conservation(capro_tree)
    assert "CCCCC(=O)O" not in capro_precursors
    assert "CCCCCO" not in capro_precursors
    if capro_tree.children:
        total_child_heavy = sum(
            int(Chem.MolFromSmiles(c.smiles).GetNumHeavyAtoms()) for c in capro_tree.children
        )
        assert total_child_heavy <= capro_heavy + 2
    assert capro_solved is False

    # 2. Aspirin and SDS must still solve cleanly with strict heavy-atom conservation.
    for name, smi in (("Aspirin", ASPIRIN_SMILES), ("SDS", SDS_SMILES)):
        is_solved, steps, precursors, route_tree = solve_retrosynthesis(smi, max_depth=4)
        assert is_solved is True, f"Expected {name} to solve"
        assert steps is not None and steps >= 1
        assert len(precursors) >= 2
        _assert_tree_heavy_atom_conservation(route_tree)


def test_honest_actual_engine_never_claims_gpu_on_cpu_fallback() -> None:
    """CPU fallback in Core 1 retrotest/optimizer and Core 2 generator never claims GPU engines."""
    assert ComputeBackendType.COLAB_API.value == "colab_api"

    # 1. Core 1 Retrotest with use_tabpfn=True + allow_cpu_fallback=True + GPU model_version
    rng = np.random.default_rng(7)
    x_mat = rng.uniform(10.0, 50.0, size=(24, 3))
    x_mat = 100.0 * x_mat / np.sum(x_mat, axis=1, keepdims=True)
    y_vec = (2.0 * x_mat[:, 0] - 0.5 * x_mat[:, 1] + rng.normal(0.0, 0.2, size=24)).tolist()
    # Include undated rows alongside dated rows to verify TIME_SPLIT puts None into training.
    dates: list[date | None] = [
        None if idx < 4 else date(2025, 1, 1) + timedelta(days=idx * 5) for idx in range(24)
    ]
    retro_req = RetrotestRequest(
        feature_names=["A", "B", "C"],
        target_names=["strength"],
        X=x_mat.tolist(),
        y={"strength": y_vec},
        dates=dates,
        mode=SplitMode.TIME_SPLIT,
        alpha=0.10,
    )
    retro_resp = run_blind_retrotest(
        retro_req,
        use_tabpfn=True,
        device="cuda",
        model_version=DEFAULT_GPU_MODEL_VERSION,
        allow_cpu_fallback=True,
    )
    assert retro_resp.actual_engine == "catboost_et_hgb_cpu"
    assert retro_resp.model_version == DEFAULT_CPU_MODEL_VERSION
    assert "gpu" not in retro_resp.model_version.lower()
    assert "tabpfn" not in retro_resp.model_version.lower()
    assert len(retro_resp.warnings) >= 1
    # Verify undated rows (indices 0..3) went into training, NOT the held-out future test set.
    test_indices = [pt.row_index for pt in retro_resp.predictions["strength"]]
    assert all(idx >= 4 for idx in test_indices)

    # 2. Core 1 Optimizer with use_botorch=True, use_tabpfn=True, allow_cpu_fallback=True
    samples = [
        FormulationSampleSchema(
            sample_index=i,
            ingredient_shares={
                "A": float(x_mat[i, 0]),
                "B": float(x_mat[i, 1]),
                "C": float(x_mat[i, 2]),
            },
            targets={"strength": float(y_vec[i])},
            mass_sum_pct=100.0,
        )
        for i in range(24)
    ]
    opt_req = OptimizeRequest(
        ingredients=[
            IngredientConstraintSchema(
                canonical_code="A", price_rub_per_kg=100.0, min_pct=10.0, max_pct=80.0
            ),
            IngredientConstraintSchema(
                canonical_code="B", price_rub_per_kg=80.0, min_pct=10.0, max_pct=80.0
            ),
            IngredientConstraintSchema(
                canonical_code="C", price_rub_per_kg=120.0, min_pct=10.0, max_pct=80.0
            ),
        ],
        targets=[
            TargetSpecSchema(
                property_name="strength",
                min_limit=30.0,
                direction=OptimizationDirection.MAXIMIZE,
            )
        ],
        historical_samples=samples,
        n_candidates=6,
    )
    opt_resp = run_multi_objective_optimization(
        opt_req,
        use_botorch=True,
        use_tabpfn=True,
        device="cuda",
        model_version=DEFAULT_GPU_OPT_MODEL_VERSION,
        allow_cpu_fallback=True,
    )
    assert opt_resp.actual_engine == "catboost_pareto_cpu"
    assert opt_resp.model_version == DEFAULT_CPU_OPT_MODEL_VERSION
    assert "gpu" not in opt_resp.model_version.lower()
    assert "botorch" not in opt_resp.model_version.lower()
    assert any("catboost_pareto_cpu" in w for w in opt_resp.warnings)

    # 3. Core 2 Generator with use_gpu_models=True + GPU model_version
    mol_resp = generate_molecular_candidates(
        MoleculeGenerateRequest(
            seed_smiles=[ASPIRIN_SMILES],
            n_candidates=4,
            min_tanimoto=0.15,
            max_tanimoto=0.95,
        ),
        use_gpu_models=True,
        model_version=DEFAULT_GPU_MOLECULE_MODEL_VERSION,
    )
    assert mol_resp.actual_engine == "rdkit_brics_esol_catboost_cpu"
    assert mol_resp.model_version == DEFAULT_CPU_MOLECULE_MODEL_VERSION
    assert "gpu" not in mol_resp.model_version.lower()
    assert "chemprop" not in mol_resp.model_version.lower()
    assert any("rdkit_brics_esol_catboost_cpu" in w for w in mol_resp.warnings)

    # 4. Graceful invalid reference_smiles handling in validate_molecule (no unhandled ValueError)
    bad_ref = validate_molecule(
        MoleculeValidateRequest(
            smiles=ASPIRIN_SMILES,
            reference_smiles="INVALID_REF_SMILES_###",
            predict_properties=False,
        )
    )
    assert bad_ref.valid is False
    assert bad_ref.error_message is not None and "reference_smiles" in bad_ref.error_message

    # 5. Zero heavy ML imports on CPU path
    heavy_mods = (
        "torch",
        "torch.cuda",
        "tabpfn",
        "botorch",
        "chemprop",
        "reinvent",
        "aizynthfinder",
    )
    for mod in heavy_mods:
        assert mod not in sys.modules, f"Heavy GPU module '{mod}' must never be imported on CPU"
