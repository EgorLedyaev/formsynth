"""Permanent zero-mock tests for Package B Core 2 Molecular Design upgrades.

Verifies:
1. building_blocks_stock.csv has 600-800 RDKit-validated rows, 0 duplicate InChIKeys,
   positive prices, and preserves original BB-0001..BB-0177.
2. Retrosynthesis has 40-50 valid SMARTS templates covering surfactants, core organic
   synthesis, and heterocycles, plus cost/step/named-template route ranking.
3. ESOL Tanimoto OOD detector classifies known ESOL-like molecules as IN_DOMAIN and
   remote perfluorinated/siloxane structures as OUT_OF_DOMAIN, propagating fields through
   validate_molecule and generate_molecular_candidates.
4. ESOL atomic disk cache creates cache files, loads in < 1.5s in a fresh process with
   bit-consistent predictions (max abs diff < 1e-9), and self-heals on corrupted files.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from ml_core.molecules._rdkit_loader import Chem
from ml_core.molecules.cheminformatics import parse_and_canonicalize, validate_molecule
from ml_core.molecules.generator import generate_molecular_candidates
from ml_core.molecules.retrosynthesis import (
    _RETRO_REACTION_SPECS,
    DEFAULT_STOCK_CSV_PATH,
    BuildingBlockRecord,
    BuildingBlockStock,
    _compiled_retro_reactions,
    get_building_block_stock,
    solve_retrosynthesis,
)
from ml_core.molecules.solubility_model import (
    EsolSolubilityPredictor,
    classify_esol_ood_status,
)
from ml_core.schemas.molecules import (
    EsolOODStatus,
    MoleculeGenerateRequest,
    MoleculeValidateRequest,
    RetrosynthesisNode,
)


def _collect_reaction_names(node: RetrosynthesisNode) -> list[str]:
    names: list[str] = []
    if node.reaction_name:
        names.append(node.reaction_name)
    for child in node.children:
        names.extend(_collect_reaction_names(child))
    return names


def test_building_blocks_stock_csv_600_to_800_valid_and_preserves_original_177() -> None:
    """Stock rows are RDKit-canonical, unique by InChIKey, priced > 0, and keep BB-0001..0177."""
    assert DEFAULT_STOCK_CSV_PATH.is_file()
    with DEFAULT_STOCK_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "block_id",
            "name",
            "category",
            "canonical_smiles",
            "inchikey",
            "price_rub_per_kg",
        ]
        rows = list(reader)

    assert 600 <= len(rows) <= 800, f"Expected 600-800 stock blocks, got {len(rows)}"

    # Original BB-0001..BB-0177 anchor verification
    assert rows[0]["block_id"] == "BB-0001"
    assert rows[0]["name"] == "Methanol"
    assert rows[0]["canonical_smiles"] == "CO"
    assert rows[176]["block_id"] == "BB-0177"
    assert rows[176]["name"] == "1-Chlorotetradecane"
    assert rows[176]["canonical_smiles"] == "CCCCCCCCCCCCCCCl"

    seen_inchikeys: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        expected_id = f"BB-{idx:04d}"
        assert row["block_id"] == expected_id
        smi = row["canonical_smiles"].strip()
        ik = row["inchikey"].strip()
        price = float(row["price_rub_per_kg"])
        assert price > 0.0, f"Non-positive price at {expected_id}: {price}"

        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES at {expected_id}: {smi}"
        canonical = str(Chem.MolToSmiles(mol, canonical=True))
        computed_ik = str(Chem.MolToInchiKey(mol))
        assert canonical == smi, f"Non-canonical SMILES at {expected_id}: {smi} != {canonical}"
        assert computed_ik == ik, f"InChIKey mismatch at {expected_id}: {ik} != {computed_ik}"
        assert ik not in seen_inchikeys, f"Duplicate InChIKey at {expected_id}: {ik}"
        seen_inchikeys.add(ik)


def test_retrosynthesis_40_to_50_smarts_compile_fire_and_rank_routes() -> None:
    """40-50 SMARTS compile cleanly, solve industrial targets via named steps, and rank routes."""
    assert 40 <= len(_RETRO_REACTION_SPECS) <= 50
    compiled = _compiled_retro_reactions()
    assert len(compiled) == len(_RETRO_REACTION_SPECS)
    for name, rxn in compiled:
        assert rxn is not None, f"Template failed to compile: {name}"

    stock = get_building_block_stock()
    industrial_targets: list[tuple[str, str]] = [
        ("Cocamidopropyl betaine (C12 CAPB)", "CCCCCCCCCCCC(=O)NCCC[N+](C)(C)CC(=O)[O-]"),
        ("Benzalkonium chloride (C12 BAC)", "CCCCCCCCCCCC[N+](C)(C)Cc1ccccc1.[Cl-]"),
        ("2-Phenylbenzimidazole", "c1ccc(-c2nc3ccccc3[nH]2)cc1"),
        ("N,N'-Diphenylurea", "O=C(Nc1ccccc1)Nc1ccccc1"),
        ("Lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
        ("2,4-D", "O=C(O)COc1ccc(Cl)cc1Cl"),
        ("Propanil", "CCC(=O)Nc1ccc(Cl)c(Cl)c1"),
        ("Diuron", "CN(C)C(=O)Nc1ccc(Cl)c(Cl)c1"),
        ("BADGE epoxy", "CC(C)(c1ccc(OCC2CO2)cc1)c1ccc(OCC2CO2)cc1"),
        ("Tributyl phosphate", "CCCCOP(=O)(OCCCC)OCCCC"),
        ("1-Benzyl-4-phenyl-1,2,3-triazole (CuAAC)", "c1ccc(-c2cn(Cc3ccccc3)nn2)cc1"),
        ("2-Methyl-4-phenylthiazole (Hantzsch)", "Cc1nc(-c2ccccc2)cs1"),
        ("3,5-Dimethyl-1-phenylpyrazole (Knorr)", "Cc1cc(C)n(-c2ccccc2)n1"),
        ("4-Methoxybiphenyl (Suzuki)", "COc1ccc(-c2ccccc2)cc1"),
        ("Benzylideneaniline (Imine)", "c1ccc(/C=N/c2ccccc2)cc1"),
        ("Ethyl N-phenylcarbamate", "CCOC(=O)Nc1ccccc1"),
        ("N-Phenylbenzenesulfonamide", "O=S(=O)(Nc1ccccc1)c1ccccc1"),
    ]

    for label, smi in industrial_targets:
        is_solved, steps, precursors, tree = solve_retrosynthesis(smi, max_depth=4, stock=stock)
        assert is_solved is True, f"Expected '{label}' ({smi}) to be solved"
        assert steps is not None and steps >= 1
        assert len(precursors) >= 1
        rxns = _collect_reaction_names(tree)
        assert rxns and all("BRICS" not in r.upper() for r in rxns), (
            f"Expected named SMARTS route (no BRICS) for '{label}', got {rxns}"
        )

    # Cost-aware route ranking test: same amide solvable via cheap carboxylic acid (50 RUB/kg)
    # OR expensive acyl chloride (900 RUB/kg) -> planner must pick the cheaper acid route.
    def _rec(bid: str, name: str, raw_smi: str, price: float) -> BuildingBlockRecord:
        _, can, ik = parse_and_canonicalize(raw_smi)
        return BuildingBlockRecord(
            block_id=bid,
            name=name,
            category="test",
            canonical_smiles=can,
            inchikey=ik,
            price_rub_per_kg=price,
        )

    mini_stock = BuildingBlockStock(
        [
            _rec("T-1", "Acetic acid (cheap)", "CC(=O)O", 50.0),
            _rec("T-2", "Acetyl chloride (expensive)", "CC(=O)Cl", 900.0),
            _rec("T-3", "Aniline", "Nc1ccccc1", 150.0),
        ]
    )
    solved_cheap, steps_cheap, precs_cheap, tree_cheap = solve_retrosynthesis(
        "CC(=O)Nc1ccccc1", max_depth=2, stock=mini_stock
    )
    assert solved_cheap is True and steps_cheap == 1
    assert tree_cheap.reaction_name == "Amide bond disconnection (acid + amine)"
    assert "CC(=O)O" in precs_cheap


def test_esol_tanimoto_ood_status_classification_and_api_schema(tmp_path: Path) -> None:
    """ESOL Tanimoto OOD classifies in-domain vs out-of-domain molecules and populates schemas."""
    assert classify_esol_ood_status(0.80) == EsolOODStatus.IN_DOMAIN
    assert classify_esol_ood_status(0.45) == EsolOODStatus.IN_DOMAIN
    assert classify_esol_ood_status(0.4499) == EsolOODStatus.BORDERLINE
    assert classify_esol_ood_status(0.25) == EsolOODStatus.BORDERLINE
    assert classify_esol_ood_status(0.2499) == EsolOODStatus.OUT_OF_DOMAIN
    assert classify_esol_ood_status(0.0) == EsolOODStatus.OUT_OF_DOMAIN

    predictor = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    predictor.fit(alpha=0.10)

    # ESOL-like organic molecules must score IN_DOMAIN (max_tanimoto_esol >= 0.45).
    for smi in (
        "O=C(O)c1ccccc1",  # Benzoic acid (0.6471)
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # Ibuprofen (0.5000)
        "CC(=O)Nc1ccc(O)cc1",  # Paracetamol (1.0000)
        "Oc1ccccc1",  # Phenol (1.0000)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Caffeine (1.0000)
    ):
        mol, _, _ = parse_and_canonicalize(smi)
        max_sim, status = predictor.score_ood(mol)
        assert max_sim >= 0.45, f"Expected IN_DOMAIN for {smi}, got max_sim={max_sim}"
        assert status == EsolOODStatus.IN_DOMAIN

    # Molecules in the intermediate ECFP4 similarity band [0.25, 0.45) must score BORDERLINE.
    aspirin_mol, _, _ = parse_and_canonicalize("CC(=O)Oc1ccccc1C(=O)O")
    asp_sim, asp_status = predictor.score_ood(aspirin_mol)
    assert 0.25 <= asp_sim < 0.45, f"Expected BORDERLINE for Aspirin, got max_sim={asp_sim}"
    assert asp_status == EsolOODStatus.BORDERLINE

    # Remote exotic chemistries (perfluorinated chains & polysiloxanes) must score OUT_OF_DOMAIN.
    for exotic_smi in (
        "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",  # PFOS
        "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C",  # Polydimethylsiloxane oligomer
        "FC1(F)C(F)(F)C(F)(F)C2(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C2(F)C1(F)F",  # Perfluorodecalin
    ):
        mol, _, _ = parse_and_canonicalize(exotic_smi)
        max_sim, status = predictor.score_ood(mol)
        assert max_sim < 0.25, f"Expected OUT_OF_DOMAIN for {exotic_smi}, got max_sim={max_sim}"
        assert status == EsolOODStatus.OUT_OF_DOMAIN

    # Verify validate_molecule propagates max_tanimoto_esol and esol_ood_status across classes.
    val_in = validate_molecule(
        MoleculeValidateRequest(smiles="CC(=O)Nc1ccc(O)cc1", predict_properties=True),
        predictor=predictor,
    )
    assert val_in.valid is True
    assert val_in.max_tanimoto_esol is not None and val_in.max_tanimoto_esol >= 0.45
    assert val_in.esol_ood_status == EsolOODStatus.IN_DOMAIN

    val_ood = validate_molecule(
        MoleculeValidateRequest(
            smiles="O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
            predict_properties=True,
        ),
        predictor=predictor,
    )
    assert val_ood.valid is True
    assert val_ood.max_tanimoto_esol is not None and val_ood.max_tanimoto_esol < 0.25
    assert val_ood.esol_ood_status == EsolOODStatus.OUT_OF_DOMAIN

    # Verify generate_molecular_candidates populates max_tanimoto_esol and esol_ood_status.
    gen_resp = generate_molecular_candidates(
        MoleculeGenerateRequest(
            seed_smiles=["CC(=O)Oc1ccccc1C(=O)O"],
            n_candidates=3,
            min_tanimoto=0.20,
            max_tanimoto=0.90,
            random_seed=42,
        ),
        predictor=predictor,
    )
    assert len(gen_resp.candidates) >= 1
    for cand in gen_resp.candidates:
        assert cand.max_tanimoto_esol is not None
        assert 0.0 <= cand.max_tanimoto_esol <= 1.0
        assert cand.esol_ood_status in (
            EsolOODStatus.IN_DOMAIN,
            EsolOODStatus.BORDERLINE,
            EsolOODStatus.OUT_OF_DOMAIN,
        )


def test_esol_disk_cache_creation_speed_bit_exactness_and_corruption_recovery(
    tmp_path: Path,
) -> None:
    """Atomic disk cache accelerates fresh-process load (<1.5s), stays exact, and self-heals."""
    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
        "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    ]
    test_mols = [parse_and_canonicalize(s)[0] for s in test_smiles]

    # 1. Cold fit populates safe native disk cache directory (cbm + npz + manifest.json).
    cold_pred = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    cold_pred.fit(alpha=0.10)
    assert cold_pred.loaded_from_disk_cache is False
    cpath = cold_pred.cache_path(alpha=0.10)
    assert cpath.is_dir()
    assert (cpath / "manifest.json").is_file()
    assert (cpath / "calibration.npz").is_file()
    assert (cpath / "fold_0.cbm").is_file()

    cold_results = cold_pred.predict_with_ood_batch(test_mols, alpha=0.10)

    # 2. Warm load in a fresh subprocess must take < 1.5s and match predictions bit-for-bit.
    probe_script = (
        "import json, time; from pathlib import Path; "
        "from ml_core.molecules.cheminformatics import parse_and_canonicalize; "
        "from ml_core.molecules.solubility_model import EsolSolubilityPredictor; "
        f"smiles = {test_smiles!r}; "
        f"cdir = Path({str(tmp_path)!r}); "
        "t0 = time.perf_counter(); "
        "p = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=cdir); "
        "p.fit(alpha=0.10); "
        "elapsed = time.perf_counter() - t0; "
        "mols = [parse_and_canonicalize(s)[0] for s in smiles]; "
        "res = p.predict_with_ood_batch(mols, alpha=0.10); "
        "print(json.dumps({'elapsed': elapsed, 'from_cache': p.loaded_from_disk_cache, "
        "'rows': [[iv.y_hat, iv.y_low, iv.y_high, sim, st.value] for iv, sim, st in res]}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        check=True,
    )
    warm_payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert warm_payload["from_cache"] is True
    assert warm_payload["elapsed"] < 1.5, (
        f"Expected warm ESOL disk-cache load < 1.5s, got {warm_payload['elapsed']:.3f}s"
    )

    for (cold_iv, cold_sim, cold_st), warm_row in zip(
        cold_results, warm_payload["rows"], strict=True
    ):
        assert abs(cold_iv.y_hat - float(warm_row[0])) < 1e-9
        assert abs(cold_iv.y_low - float(warm_row[1])) < 1e-9
        assert abs(cold_iv.y_high - float(warm_row[2])) < 1e-9
        assert abs(cold_sim - float(warm_row[3])) < 1e-9
        assert cold_st.value == warm_row[4]

    # 3. Corrupted manifest triggers automatic retrain + clean atomic overwrite.
    (cpath / "manifest.json").write_bytes(b"CORRUPTED_TRUNCATED_MANIFEST_12345")
    healed_pred = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    healed_pred.fit(alpha=0.10)
    assert healed_pred.loaded_from_disk_cache is False
    healed_results = healed_pred.predict_with_ood_batch(test_mols, alpha=0.10)
    for (cold_iv, cold_sim, cold_st), (h_iv, h_sim, h_st) in zip(
        cold_results, healed_results, strict=True
    ):
        assert abs(cold_iv.y_hat - h_iv.y_hat) < 1e-9
        assert abs(cold_sim - h_sim) < 1e-9
        assert cold_st == h_st

    # Subsequent load after recovery succeeds from the freshly repaired cache file.
    reloaded = EsolSolubilityPredictor(alpha=0.10, random_seed=42, cache_dir=tmp_path)
    reloaded.fit(alpha=0.10)
    assert reloaded.loaded_from_disk_cache is True

    # Invariant 4.1: zero GPU / heavy ML imports on CPU runtime.
    for forbidden in ("torch", "torch.cuda", "chemprop", "reinvent", "aizynthfinder"):
        assert forbidden not in sys.modules
