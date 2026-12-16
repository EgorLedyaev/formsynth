"""Zero-mock tests for Package G ML Core deliverables.

Covers:
1. Cold-Start DoE (Maximin Space-Filling with box, group, forbidden-pair, ratio, process bounds).
2. Ingredient Passport Mixture Descriptors (math verification, <2 backward compat,
   retrotest integration, and zero-shot supplier transfer in What-If & Optimizer).
3. Project-specific Custom CSV QSAR Predictor (InChIKey GroupKFold CV, zero-pickle native
   bundle persistence with SHA-256 verification, <1e-6 reload consistency, Tanimoto OOD).
4. Large-N (N >= 800) scale-adapted ensemble + chunked conformal inference.
"""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.constraints import validate_candidate_constraints
from ml_core.formulation.descriptors import (
    augment_feature_matrix_with_descriptors,
    compute_mixture_descriptor_matrix,
    resolve_eligible_mixture_properties,
)
from ml_core.formulation.doe import generate_cold_start_doe
from ml_core.formulation.ensemble import build_formulation_pipeline
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.formulation.what_if import fit_what_if_model, predict_single_what_if
from ml_core.molecules.cheminformatics import parse_and_canonicalize
from ml_core.molecules.custom_qsar import (
    CustomMolecularQsarPredictor,
    list_project_custom_qsar_models,
    predict_project_custom_qsar,
)
from ml_core.molecules.solubility_model import DEFAULT_ESOL_CSV_PATH
from ml_core.schemas.common import OptimizationDirection, SplitMode
from ml_core.schemas.formulation import (
    DoeRequest,
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    ProcessParamBoundsSchema,
    RatioConstraintSchema,
    RetrotestRequest,
    TargetSpecSchema,
)
from ml_core.schemas.molecules import EsolOODStatus


def test_cold_start_doe_full_constraints_branches_and_determinism() -> None:
    """Cold-Start DoE satisfies all hard constraints, covers both branches, and is deterministic."""
    ingredients = [
        IngredientConstraintSchema(
            canonical_code="PP_BASE", price_rub_per_kg=120.0, min_pct=45.0, max_pct=70.0
        ),
        IngredientConstraintSchema(
            canonical_code="TALC_M15", price_rub_per_kg=45.0, min_pct=10.0, max_pct=30.0
        ),
        IngredientConstraintSchema(
            canonical_code="POE_IMPORT", price_rub_per_kg=290.0, min_pct=0.0, max_pct=25.0
        ),
        IngredientConstraintSchema(
            canonical_code="POE_LOCAL", price_rub_per_kg=210.0, min_pct=0.0, max_pct=25.0
        ),
        IngredientConstraintSchema(
            canonical_code="STAB_AO", price_rub_per_kg=550.0, min_pct=1.0, max_pct=5.0
        ),
    ]
    forbidden_pairs = [
        ForbiddenPairSchema(ingredient_a_code="POE_IMPORT", ingredient_b_code="POE_LOCAL")
    ]
    group_constraints = [
        GroupConstraintSchema(
            name="total_elastomer",
            ingredient_codes=["POE_IMPORT", "POE_LOCAL"],
            min_sum_pct=8.0,
            max_sum_pct=25.0,
        )
    ]
    ratio_constraints = [
        RatioConstraintSchema(
            name="pp_to_talc",
            numerator_code="PP_BASE",
            denominator_code="TALC_M15",
            min_ratio=1.8,
            max_ratio=6.0,
        )
    ]
    process_bounds = [
        ProcessParamBoundsSchema(name="extrusion_temp_c", min_value=190.0, max_value=230.0),
        ProcessParamBoundsSchema(name="screw_rpm", min_value=150.0, max_value=350.0),
    ]

    req = DoeRequest(
        ingredients=ingredients,
        forbidden_pairs=forbidden_pairs,
        group_constraints=group_constraints,
        ratio_constraints=ratio_constraints,
        process_param_bounds=process_bounds,
        n_experiments=12,
        random_seed=42,
        experiment_id_prefix="DOE-2026",
    )

    resp_a = generate_cold_start_doe(req)
    resp_b = generate_cold_start_doe(req)

    assert resp_a.n_experiments == 12
    assert len(resp_a.experiments) == 12
    assert resp_a.space_filling_score == resp_b.space_filling_score
    assert resp_a.min_pairwise_distance == resp_b.min_pairwise_distance
    assert 0.0 < resp_a.space_filling_score <= 1.0
    assert resp_a.min_pairwise_distance > 0.0
    assert resp_a.mean_nearest_neighbor_distance >= resp_a.min_pairwise_distance

    has_import_branch = False
    has_local_branch = False
    max_simplex_err = 0.0

    for idx, exp in enumerate(resp_a.experiments, start=1):
        assert exp.run_order == idx
        assert exp.experiment_code == f"DOE-2026-{idx:03d}"
        assert exp.cost_per_ton_rub > 0.0
        assert exp.min_dist_to_others > 0.0

        simplex_err = abs(sum(exp.ingredient_shares.values()) - 100.0)
        max_simplex_err = max(max_simplex_err, simplex_err)

        violations = validate_candidate_constraints(
            exp.ingredient_shares,
            ingredients=ingredients,
            forbidden_pairs=forbidden_pairs,
            group_constraints=group_constraints,
            ratio_constraints=ratio_constraints,
            process_params=exp.process_params,
            process_param_bounds=process_bounds,
            simplex_tol=1e-4,
        )
        assert not violations, f"Run {idx} violated constraints: {violations}"

        if exp.ingredient_shares["POE_IMPORT"] > 1e-4:
            has_import_branch = True
            assert exp.ingredient_shares["POE_LOCAL"] <= 1e-6
        if exp.ingredient_shares["POE_LOCAL"] > 1e-4:
            has_local_branch = True
            assert exp.ingredient_shares["POE_IMPORT"] <= 1e-6

    assert max_simplex_err <= 1e-4
    assert has_import_branch and has_local_branch


def test_mixture_descriptors_math_and_backward_compatibility() -> None:
    """Verify exact weighted mean/std math, NaN on zero active weight, and <2 backward compat."""
    codes = ["A", "B", "C"]
    props = {
        "A": {"mfi": 10.0, "density": 0.90, "only_a": 5.0},
        "B": {"mfi": 30.0, "density": 1.10},
        "C": {},
    }

    eligible = resolve_eligible_mixture_properties(codes, props)
    assert eligible == ["density", "mfi"]

    shares = np.array(
        [
            [50.0, 50.0, 0.0],  # equal weight -> density mean 1.0, std 0.1; mfi mean 20, std 10
            [20.0, 60.0, 20.0],  # C ignored -> weights 0.25, 0.75 -> mfi mean 25, std sqrt(75)
            [0.0, 0.0, 100.0],  # W = 0 for both props -> NaN
        ],
        dtype=np.float64,
    )
    desc, names = compute_mixture_descriptor_matrix(shares, codes, props)
    assert names == ["mix_wmean_density", "mix_wstd_density", "mix_wmean_mfi", "mix_wstd_mfi"]
    assert desc.shape == (3, 4)

    assert math.isclose(desc[0, 0], 1.0, abs_tol=1e-9)
    assert math.isclose(desc[0, 1], 0.1, abs_tol=1e-9)
    assert math.isclose(desc[0, 2], 20.0, abs_tol=1e-9)
    assert math.isclose(desc[0, 3], 10.0, abs_tol=1e-9)

    assert math.isclose(desc[1, 2], 25.0, abs_tol=1e-9)
    assert math.isclose(desc[1, 3], math.sqrt(75.0), abs_tol=1e-9)

    assert np.all(np.isnan(desc[2, :]))

    # Backward compatibility: <2 ingredients with properties leaves x_base completely untouched.
    x_base = np.hstack([shares, np.array([[200.0], [210.0], [220.0]])])
    x_same, names_empty = augment_feature_matrix_with_descriptors(
        x_base,
        [0, 1, 2],
        codes,
        {"A": {"mfi": 10.0}},
    )
    assert names_empty == []
    assert x_same is x_base


def test_mixture_descriptors_zero_shot_new_supplier_transfer_in_what_if_optimizer_and_retrotest(
) -> None:
    """New supplier ingredient with 0% historical share shifts target via shared passport props."""
    rng = np.random.default_rng(123)
    ingredients_with_props = [
        IngredientConstraintSchema(
            canonical_code="POLY_LOW",
            price_rub_per_kg=140.0,
            min_pct=0.0,
            max_pct=85.0,
            properties={"mfi": 2.0, "modulus": 1200.0},
        ),
        IngredientConstraintSchema(
            canonical_code="POLY_HIGH",
            price_rub_per_kg=160.0,
            min_pct=0.0,
            max_pct=85.0,
            properties={"mfi": 22.0, "modulus": 1800.0},
        ),
        IngredientConstraintSchema(
            canonical_code="POLY_NEW_SUPPLIER",
            price_rub_per_kg=145.0,
            min_pct=0.0,
            max_pct=85.0,
            properties={"mfi": 38.0, "modulus": 2200.0},
        ),
        IngredientConstraintSchema(
            canonical_code="FILLER_C",
            price_rub_per_kg=50.0,
            min_pct=15.0,
            max_pct=30.0,
        ),
    ]
    ingredients_no_props = [
        ing.model_copy(update={"properties": {}}) for ing in ingredients_with_props
    ]

    # Historical batches: POLY_NEW_SUPPLIER is strictly 0.0% in EVERY batch.
    # True physics depends strictly on polymer mixture weighted-mean MFI + extrusion temperature.
    samples: list[FormulationSampleSchema] = []
    for idx in range(32):
        filler = float(rng.uniform(15.0, 30.0))
        poly_total = 100.0 - filler
        frac_high = float(rng.uniform(0.05, 0.95))
        p_high = round(poly_total * frac_high, 4)
        p_low = round(poly_total - p_high, 4)
        temp_c = float(rng.uniform(195.0, 225.0))

        wmean_mfi = (p_low * 2.0 + p_high * 22.0) / (p_low + p_high)
        flow_target = 5.0 + 1.8 * wmean_mfi + 0.04 * (temp_c - 200.0) + float(rng.normal(0.0, 0.25))

        samples.append(
            FormulationSampleSchema(
                sample_index=idx,
                ingredient_shares={
                    "POLY_LOW": p_low,
                    "POLY_HIGH": p_high,
                    "POLY_NEW_SUPPLIER": 0.0,
                    "FILLER_C": round(filler, 4),
                },
                process_params={"temp_c": round(temp_c, 2)},
                targets={"flow_index": round(flow_target, 4)},
                mass_sum_pct=round(p_low + p_high + filler, 4),
            )
        )

    targets = [
        TargetSpecSchema(
            property_name="flow_index",
            unit="g/10min",
            min_limit=30.0,
            direction=OptimizationDirection.MAXIMIZE,
        )
    ]
    proc_bounds = [ProcessParamBoundsSchema(name="temp_c", min_value=195.0, max_value=225.0)]

    # 1. What-If transfer test: baseline (POLY_LOW=80) vs new supplier (POLY_NEW_SUPPLIER=80)
    wf_with = fit_what_if_model(
        ingredients=ingredients_with_props,
        targets=targets,
        historical_samples=samples,
        process_param_bounds=proc_bounds,
    )
    wf_without = fit_what_if_model(
        ingredients=ingredients_no_props,
        targets=targets,
        historical_samples=samples,
        process_param_bounds=proc_bounds,
    )

    base_shares = {
        "POLY_LOW": 80.0,
        "POLY_HIGH": 0.0,
        "POLY_NEW_SUPPLIER": 0.0,
        "FILLER_C": 20.0,
    }
    new_supplier_shares = {
        "POLY_LOW": 0.0,
        "POLY_HIGH": 0.0,
        "POLY_NEW_SUPPLIER": 80.0,
        "FILLER_C": 20.0,
    }

    res_with_base = predict_single_what_if(
        wf_with,
        ingredient_shares=base_shares,
        process_params={"temp_c": 210.0},
        ingredients=ingredients_with_props,
        process_param_bounds=proc_bounds,
        baseline_shares=base_shares,
        baseline_process_params={"temp_c": 210.0},
    )
    res_with_new = predict_single_what_if(
        wf_with,
        ingredient_shares=new_supplier_shares,
        process_params={"temp_c": 210.0},
        ingredients=ingredients_with_props,
        process_param_bounds=proc_bounds,
        baseline_shares=base_shares,
        baseline_process_params={"temp_c": 210.0},
    )
    res_without_new = predict_single_what_if(
        wf_without,
        ingredient_shares=new_supplier_shares,
        process_params={"temp_c": 210.0},
        ingredients=ingredients_no_props,
        process_param_bounds=proc_bounds,
        baseline_shares=base_shares,
        baseline_process_params={"temp_c": 210.0},
    )

    # With passport descriptors, substituting high-MFI new supplier (38 vs 2) produces a strong
    # positive upward shift in predicted flow_index and positive attribution on POLY_NEW_SUPPLIER.
    shift_with = (
        res_with_new.predictions["flow_index"].interval.y_hat
        - res_with_base.predictions["flow_index"].interval.y_hat
    )
    assert shift_with > 20.0, f"Expected large positive transfer shift, got {shift_with:.2f}"
    assert res_with_new.predictions["flow_index"].interval.y_hat > (
        res_without_new.predictions["flow_index"].interval.y_hat + 10.0
    )
    assert res_with_new.feature_contributions["flow_index"]["POLY_NEW_SUPPLIER"] > 0.0

    # 2. Optimizer import-substitution test: discontinue POLY_HIGH (max_pct=0) and introduce
    #    POLY_NEW_SUPPLIER (min_pct=25, 0% in history). Passport descriptors transfer high MFI.
    sub_ingredients_with = [
        ing.model_copy(
            update={"max_pct": 0.0}
            if ing.canonical_code == "POLY_HIGH"
            else ({"min_pct": 25.0} if ing.canonical_code == "POLY_NEW_SUPPLIER" else {})
        )
        for ing in ingredients_with_props
    ]
    sub_ingredients_without = [
        ing.model_copy(update={"properties": {}}) for ing in sub_ingredients_with
    ]

    opt_req_with = OptimizeRequest(
        ingredients=sub_ingredients_with,
        targets=targets,
        historical_samples=samples,
        baseline_cost_per_ton_rub=138_000.0,
        baseline_ingredient_shares=base_shares,
        baseline_process_params={"temp_c": 210.0},
        n_candidates=6,
        alpha=0.10,
        process_param_bounds=proc_bounds,
        random_seed=42,
    )
    opt_req_without = opt_req_with.model_copy(update={"ingredients": sub_ingredients_without})

    opt_resp_with = run_multi_objective_optimization(opt_req_with)
    opt_resp_without = run_multi_objective_optimization(opt_req_without)
    assert len(opt_resp_with.candidates) == 6
    assert all(
        c.ingredient_shares["POLY_NEW_SUPPLIER"] >= 25.0 - 1e-4
        for c in opt_resp_with.candidates
    )
    assert all(
        c.feature_contributions["flow_index"]["POLY_NEW_SUPPLIER"] > 0.0
        for c in opt_resp_with.candidates
    )
    best_with = max(c.predictions["flow_index"].y_hat for c in opt_resp_with.candidates)
    best_without = max(c.predictions["flow_index"].y_hat for c in opt_resp_without.candidates)
    assert best_with > best_without + 15.0, (
        f"Expected passport transfer in optimizer ({best_with:.2f} vs {best_without:.2f})"
    )

    # 3. Retrotest integration with ing:<code> feature names and ingredient_properties.
    retro_req = RetrotestRequest(
        feature_names=[
            "ing:POLY_LOW",
            "ing:POLY_HIGH",
            "ing:POLY_NEW_SUPPLIER",
            "ing:FILLER_C",
            "proc:temp_c",
        ],
        target_names=["flow_index"],
        X=[
            [
                s.ingredient_shares["POLY_LOW"],
                s.ingredient_shares["POLY_HIGH"],
                s.ingredient_shares["POLY_NEW_SUPPLIER"],
                s.ingredient_shares["FILLER_C"],
                s.process_params["temp_c"],
            ]
            for s in samples
        ],
        y={"flow_index": [s.targets["flow_index"] for s in samples]},
        mode=SplitMode.KFOLD,
        n_splits=4,
        alpha=0.10,
        ingredient_properties={
            ing.canonical_code: ing.properties
            for ing in ingredients_with_props
            if ing.properties
        },
    )
    retro_resp = run_blind_retrotest(retro_req)
    assert len(retro_resp.metrics) == 1
    assert retro_resp.metrics[0].r2 > 0.90


def test_custom_qsar_train_groupkfold_native_bundle_reload_and_ood(tmp_path: Path) -> None:
    """Train CustomMolecularQsarPredictor on 120 real ESOL molecules; verify zero-pickle & OOD."""
    # 1. Zero-pickle AST check on custom_qsar.py.
    src_path = Path(__file__).resolve().parents[1] / "molecules" / "custom_qsar.py"
    source_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "pickle"
        elif isinstance(node, ast.Name):
            assert node.id != "pickle"

    # 2. Extract 120 real molecules from MoleculeNet ESOL CSV and serialize with ';' delimiter.
    assert DEFAULT_ESOL_CSV_PATH.is_file()
    rows_out: list[str] = ["SMILES;logS_measured"]
    in_domain_smiles: list[str] = []
    with DEFAULT_ESOL_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            val = (row.get("measured log solubility in mols per litre") or "").strip()
            if not smi or not val:
                continue
            rows_out.append(f"{smi};{val}")
            if len(in_domain_smiles) < 3:
                in_domain_smiles.append(smi)
            if len(rows_out) - 1 >= 120:
                break

    # Inject one invalid SMILES row and one non-numeric target row to verify graceful skipping.
    rows_out.append("INVALID_SMILES_###;1.23")
    rows_out.append("CCO;not_a_number")
    csv_bytes = "\n".join(rows_out).encode("utf-8")

    # 3. Train + 5-fold InChIKey GroupKFold CV.
    predictor = CustomMolecularQsarPredictor.train_from_csv(
        csv_bytes,
        target_column="logS_measured",
        property_name="custom_logs",
        unit="log(mol/L)",
        smiles_column=None,  # test case-insensitive auto-detection
        alpha=0.10,
        random_seed=42,
        mapie_cv=3,
        iterations=160,
    )
    meta = predictor.metadata
    assert meta.property_name == "custom_logs"
    assert meta.smiles_column == "SMILES"
    assert meta.target_column == "logS_measured"
    assert meta.n_samples == 120
    assert meta.n_unique_inchikeys >= 100
    assert meta.cv_r2 > 0.50, f"Expected 5-fold GroupKFold CV R2 > 0.50, got {meta.cv_r2}"
    assert 0.70 <= meta.cv_picp <= 1.0, f"Expected calibrated PICP, got {meta.cv_picp}"

    # 4. Persist natively for project and verify zero .pkl files.
    project_id = "proj-test-qsar-01"
    bundle_dir = predictor.save_for_project(project_id, storage_dir=tmp_path)
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "calibration.npz").is_file()
    assert (bundle_dir / "fold_0.cbm").is_file()
    assert not list(tmp_path.rglob("*.pkl"))

    # 5. Reload from disk and verify < 1e-6 prediction deviation + OOD separation.
    ood_smiles = "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    query_mols = [parse_and_canonicalize(s)[0] for s in [*in_domain_smiles, ood_smiles]]

    preds_mem = predictor.predict_mols(query_mols)
    reloaded = CustomMolecularQsarPredictor.load_from_bundle_dir(bundle_dir)
    preds_disk = reloaded.predict_mols(query_mols)

    assert len(preds_mem) == len(preds_disk) == 4
    for p_mem, p_disk in zip(preds_mem, preds_disk, strict=True):
        assert abs(p_mem.interval.y_hat - p_disk.interval.y_hat) < 1e-6
        assert abs(p_mem.interval.y_low - p_disk.interval.y_low) < 1e-6
        assert abs(p_mem.interval.y_high - p_disk.interval.y_high) < 1e-6
        assert abs(p_mem.max_tanimoto - p_disk.max_tanimoto) < 1e-6
        assert p_mem.ood_status == p_disk.ood_status

    # In-domain molecules from training set vs perfluorinated PFOS OOD molecule.
    for p_in in preds_disk[:3]:
        assert p_in.ood_status == EsolOODStatus.IN_DOMAIN
        assert p_in.max_tanimoto >= 0.95
    assert preds_disk[3].ood_status == EsolOODStatus.OUT_OF_DOMAIN
    assert preds_disk[3].max_tanimoto < 0.25

    # 6. Project listing & batch prediction helpers.
    listed = list_project_custom_qsar_models(project_id, storage_dir=tmp_path)
    assert len(listed) == 1
    assert listed[0].model_id == meta.model_id

    batch_preds = predict_project_custom_qsar(project_id, query_mols, storage_dir=tmp_path)
    assert len(batch_preds) == 4
    assert "custom_logs" in batch_preds[0]
    assert abs(batch_preds[0]["custom_logs"].interval.y_hat - preds_mem[0].interval.y_hat) < 1e-6

    # 7. SHA-256 tamper detection must reject corrupted calibration.npz.
    cal_path = bundle_dir / "calibration.npz"
    cal_path.write_bytes(cal_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        CustomMolecularQsarPredictor.load_from_bundle_dir(bundle_dir)


def test_large_n_scale_ensemble_and_chunked_conformal() -> None:
    """Verify N >= 800 scale-adapted ensemble and conformal predictor stay fast and accurate."""
    rng = np.random.default_rng(99)
    n_train = 900
    n_test = 150
    x_all = rng.dirichlet(np.ones(4), size=n_train + n_test) * 100.0
    y_all = (
        10.0
        + 0.45 * x_all[:, 0]
        - 0.20 * x_all[:, 1]
        + 0.008 * x_all[:, 0] * x_all[:, 2]
        + rng.normal(0.0, 0.8, size=n_train + n_test)
    )

    pipe = build_formulation_pipeline(use_tabpfn=False, device="cpu", random_state=42)
    conformal = MapieConformalPredictor(pipe, alpha=0.10, cv=3, random_state=42)
    conformal.fit(x_all[:n_train], y_all[:n_train])
    y_hat, y_low, y_high = conformal.predict_interval(x_all[n_train:])

    assert np.all(np.isfinite(y_hat))
    assert np.all(y_low <= y_hat)
    assert np.all(y_hat <= y_high)

    ss_res = float(np.sum((y_all[n_train:] - y_hat) ** 2))
    ss_tot = float(np.sum((y_all[n_train:] - np.mean(y_all[n_train:])) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    picp = float(np.mean((y_all[n_train:] >= y_low) & (y_all[n_train:] <= y_high)))
    assert r2 > 0.90, f"Expected R2 > 0.90 on N=900 dataset, got {r2:.4f}"
    assert 0.80 <= picp <= 1.0, f"Expected calibrated PICP on N=900 dataset, got {picp:.4f}"
