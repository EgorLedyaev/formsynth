"""Zero-mock unit and integration tests for FormSynth Molecular Design Engine (Core 2).

STRICT INVARIANTS VERIFIED:
- Zero unittest.mock, zero monkeypatch, zero fabricated data.
- Zero top-level or CPU-path imports of torch, torch.cuda, chemprop, reinvent, aizynthfinder.
- Air-gapped local RDKit SVG rendering (no external HTTP/HTTPS URLs).
- Genuine 5-fold CV on MoleculeNet ESOL (data/benchmarks/esol_solubility/delaney-processed.csv).
- Real multi-step retrosynthesis against data/benchmarks/building_blocks_stock.csv.
"""

from __future__ import annotations

import base64
import io
import re
import sys
import tarfile

import pytest

from ml_core.compute.colab_api import _archive_ml_core_b64, validate_no_pii_in_payload
from ml_core.compute.gpu_worker import GPUWorkerBackend
from ml_core.compute.local_cpu import LocalCPUBackend
from ml_core.contracts.errors import ComputeBackendUnavailableError
from ml_core.molecules import (
    DEFAULT_CPU_MOLECULE_MODEL_VERSION,
    DEFAULT_ESOL_CSV_PATH,
    DEFAULT_STOCK_CSV_PATH,
    compute_descriptors,
    compute_tanimoto,
    get_building_block_stock,
    get_esol_predictor,
    parse_and_canonicalize,
    render_molecule_svg,
    screen_structural_alerts,
    solve_retrosynthesis,
    validate_molecule,
)
from ml_core.molecules._rdkit_loader import Chem
from ml_core.schemas.molecules import (
    MoleculeGenerateRequest,
    MoleculeValidateRequest,
    RetrosynthesisNode,
)

SDS_SMILES = "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"
LAURYL_ETHOXYLATE_SMILES = "CCCCCCCCCCCCOCCOCCO"
BHT_SMILES = "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1"
IBUPROFEN_SMILES = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
ETHYL_DODECANOATE_SMILES = "CCCCCCCCCCCC(=O)OCC"
RHODANINE_PAINS_SMILES = "O=C1NC(=S)SC1=Cc2ccccc2"

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", flags=re.IGNORECASE)
_ALLOWED_SVG_NAMESPACES = frozenset({"http://www.w3.org/2000/svg"})


def _find_external_urls_in_svg(svg_markup: str) -> list[str]:
    return [
        url
        for url in _URL_RE.findall(svg_markup)
        if url.rstrip("/") not in _ALLOWED_SVG_NAMESPACES
    ]


def _assert_valid_route_tree(
    node: RetrosynthesisNode,
    *,
    expected_depth: int,
    expect_solved: bool,
) -> None:
    assert node.depth == expected_depth
    assert Chem.MolFromSmiles(node.smiles) is not None
    assert len(node.inchikey) >= 14
    if not node.children:
        if expect_solved:
            assert node.in_stock is True
            assert node.building_block_name is not None and len(node.building_block_name) > 0
    else:
        assert node.in_stock is False
        assert node.reaction_name is not None and len(node.reaction_name) > 0
        for child in node.children:
            _assert_valid_route_tree(
                child,
                expected_depth=expected_depth + 1,
                expect_solved=expect_solved,
            )


def test_local_benchmark_files_exist() -> None:
    assert DEFAULT_ESOL_CSV_PATH.is_file()
    assert DEFAULT_STOCK_CSV_PATH.is_file()
    stock = get_building_block_stock()
    assert len(stock) >= 150


@pytest.mark.parametrize(
    ("name", "raw_smiles"),
    [
        ("SDS", SDS_SMILES),
        ("Ibuprofen", IBUPROFEN_SMILES),
        ("Aspirin", ASPIRIN_SMILES),
        ("BHT", BHT_SMILES),
        ("Lauryl ethoxylate", LAURYL_ETHOXYLATE_SMILES),
    ],
)
def test_canonicalization_inchikey_and_descriptors(name: str, raw_smiles: str) -> None:
    mol, can, ik = parse_and_canonicalize(raw_smiles)
    assert mol is not None, f"Failed to parse {name}"
    assert Chem.MolFromSmiles(can) is not None
    assert len(ik) == 27 and ik.count("-") == 2

    # Idempotence of canonicalization
    _, can2, ik2 = parse_and_canonicalize(can)
    assert can2 == can
    assert ik2 == ik

    desc = compute_descriptors(mol)
    assert desc.mw > 50.0
    assert 0.0 <= desc.qed <= 1.0
    assert 1.0 <= desc.sa_score <= 10.0
    assert desc.tpsa >= 0.0
    assert desc.hbd >= 0
    assert desc.hba >= 0


def test_canonicalization_equivalence_and_invalid_smiles_rejection() -> None:
    # Different SMILES encodings of aspirin must yield identical canonical SMILES and InChIKey.
    _, can_a, ik_a = parse_and_canonicalize(ASPIRIN_SMILES)
    _, can_b, ik_b = parse_and_canonicalize("O=C(O)c1ccccc1OC(C)=O")
    assert can_a == can_b
    assert ik_a == ik_b

    for bad_smiles in ("", "   ", "NOT_A_MOLECULE_123", "C(C)(C)(C)(C)C", "c1ccc"):
        with pytest.raises(ValueError):
            parse_and_canonicalize(bad_smiles)

    invalid_resp = validate_molecule(
        MoleculeValidateRequest(smiles="INVALID_SMILES_XYZ", predict_properties=False)
    )
    assert invalid_resp.valid is False
    assert invalid_resp.error_message is not None
    assert invalid_resp.canonical_smiles is None
    assert invalid_resp.inchikey is None


def test_pains_catches_real_pains_and_passes_clean_molecules() -> None:
    pains_mol, _, _ = parse_and_canonicalize(RHODANINE_PAINS_SMILES)
    pains_alerts, _ = screen_structural_alerts(pains_mol)
    assert len(pains_alerts) >= 1

    for clean_smiles in (
        SDS_SMILES,
        IBUPROFEN_SMILES,
        ASPIRIN_SMILES,
        BHT_SMILES,
        LAURYL_ETHOXYLATE_SMILES,
    ):
        mol, _, _ = parse_and_canonicalize(clean_smiles)
        alerts, _ = screen_structural_alerts(mol)
        assert alerts == [], f"Unexpected PAINS alert on {clean_smiles}: {alerts}"


def test_air_gapped_svg_rendering_has_no_external_urls() -> None:
    for smi in (SDS_SMILES, IBUPROFEN_SMILES, ASPIRIN_SMILES, BHT_SMILES, LAURYL_ETHOXYLATE_SMILES):
        mol, _, _ = parse_and_canonicalize(smi)
        svg = render_molecule_svg(mol)
        assert "<svg" in svg
        assert "</svg>" in svg
        assert _find_external_urls_in_svg(svg) == []


def test_esol_5fold_cv_and_conformal_intervals() -> None:
    predictor = get_esol_predictor(alpha=0.10)
    metrics = predictor.evaluate_5fold_cv(alpha=0.10)

    assert metrics["n_evaluated"] == 1128.0
    assert metrics["r2"] > 0.75
    assert metrics["mae"] > 0.0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["picp"] >= 0.80
    assert predictor.cv_r2 == metrics["r2"]

    for smi in (IBUPROFEN_SMILES, ASPIRIN_SMILES, SDS_SMILES, BHT_SMILES, LAURYL_ETHOXYLATE_SMILES):
        mol, _, _ = parse_and_canonicalize(smi)
        iv = predictor.predict_interval(mol, alpha=0.10)
        assert iv.y_low < iv.y_hat < iv.y_high
        assert iv.alpha == pytest.approx(0.10)

    val_resp = validate_molecule(
        MoleculeValidateRequest(
            smiles=IBUPROFEN_SMILES,
            reference_smiles=ASPIRIN_SMILES,
            excluded_smiles=[ASPIRIN_SMILES],
            predict_properties=True,
            alpha=0.10,
        ),
        predictor=predictor,
    )
    assert val_resp.valid is True
    assert val_resp.svg_markup is not None and "<svg" in val_resp.svg_markup
    assert _find_external_urls_in_svg(val_resp.svg_markup) == []
    assert "logS" in val_resp.predicted_properties
    assert val_resp.predicted_properties["logS"].y_low < val_resp.predicted_properties["logS"].y_hat
    assert (
        val_resp.predicted_properties["logS"].y_hat < val_resp.predicted_properties["logS"].y_high
    )
    assert val_resp.tanimoto_to_reference is not None
    assert 0.0 <= val_resp.tanimoto_to_reference <= 1.0
    assert val_resp.max_tanimoto_excluded == val_resp.tanimoto_to_reference


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("Aspirin", ASPIRIN_SMILES),
        ("SDS", SDS_SMILES),
        ("Ethyl dodecanoate", ETHYL_DODECANOATE_SMILES),
        ("Ibuprofen", IBUPROFEN_SMILES),
        ("Lauryl ethoxylate", LAURYL_ETHOXYLATE_SMILES),
    ],
)
def test_retrosynthesis_solves_real_molecules(name: str, smiles: str) -> None:
    is_solved, steps, precursors, route_tree = solve_retrosynthesis(smiles, max_depth=4)
    assert is_solved is True, f"Expected {name} to be retrosynthetically solved"
    assert steps is not None and steps >= 1
    assert len(precursors) >= 2
    for prec in precursors:
        assert Chem.MolFromSmiles(prec) is not None
    _assert_valid_route_tree(route_tree, expected_depth=0, expect_solved=True)


@pytest.mark.parametrize(
    ("seed_name", "seed_smiles"),
    [
        ("Ibuprofen", IBUPROFEN_SMILES),
        ("Aspirin", ASPIRIN_SMILES),
        ("SDS", SDS_SMILES),
        ("BHT", BHT_SMILES),
        ("Lauryl ethoxylate", LAURYL_ETHOXYLATE_SMILES),
    ],
)
def test_local_cpu_generate_molecular_candidates(seed_name: str, seed_smiles: str) -> None:
    backend = LocalCPUBackend()
    seed_mol, _, seed_ik = parse_and_canonicalize(seed_smiles)

    req = MoleculeGenerateRequest(
        seed_smiles=[seed_smiles],
        n_candidates=8,
        apply_pains_filter=True,
        min_tanimoto=0.20,
        max_tanimoto=0.90,
        max_sa_score=6.0,
        alpha=0.10,
        random_seed=42,
    )
    resp = backend.run_molecules_generate(req)

    assert resp.model_version == DEFAULT_CPU_MOLECULE_MODEL_VERSION
    assert resp.esol_cv_r2 is not None and resp.esol_cv_r2 > 0.75
    assert len(resp.candidates) >= 5, f"Too few candidates generated for {seed_name}"
    assert len(resp.candidates) <= req.n_candidates

    seen_inchikeys: set[str] = set()
    prev_score: float | None = None

    for idx, cand in enumerate(resp.candidates, start=1):
        assert cand.rank == idx
        assert cand.candidate_code == f"MOL-{idx:03d}"

        cand_mol = Chem.MolFromSmiles(cand.canonical_smiles)
        assert cand_mol is not None
        assert cand.inchikey != seed_ik
        assert cand.inchikey not in seen_inchikeys
        seen_inchikeys.add(cand.inchikey)

        assert cand.pains_alerts == []
        assert cand.tanimoto_similarity is not None
        assert req.min_tanimoto <= cand.tanimoto_similarity <= req.max_tanimoto
        recomputed_sim = round(compute_tanimoto(cand_mol, seed_mol), 4)
        assert cand.tanimoto_similarity == pytest.approx(recomputed_sim, abs=1e-4)

        assert cand.descriptors is not None
        assert 1.0 <= cand.descriptors.sa_score <= req.max_sa_score

        assert cand.route_tree is not None
        _assert_valid_route_tree(
            cand.route_tree,
            expected_depth=0,
            expect_solved=cand.is_solved,
        )
        if cand.is_solved:
            assert cand.synthesis_steps is not None and cand.synthesis_steps >= 0
            assert len(cand.precursors) >= 1

        assert "<svg" in cand.svg_markup and "</svg>" in cand.svg_markup
        assert _find_external_urls_in_svg(cand.svg_markup) == []

        assert "logS" in cand.predicted_intervals
        iv = cand.predicted_intervals["logS"]
        assert iv.y_low < iv.y_hat < iv.y_high
        assert cand.predicted_properties["logS"] == pytest.approx(iv.y_hat)

        if prev_score is not None:
            assert cand.composite_score <= prev_score + 1e-9
        prev_score = cand.composite_score


def test_generation_respects_excluded_smiles_novelty_and_target_constraints() -> None:
    backend = LocalCPUBackend()
    baseline = backend.run_molecules_generate(
        MoleculeGenerateRequest(
            seed_smiles=[IBUPROFEN_SMILES],
            n_candidates=6,
            min_tanimoto=0.20,
            max_tanimoto=0.90,
            random_seed=42,
        )
    )
    assert len(baseline.candidates) >= 3
    blocked_smiles = baseline.candidates[0].canonical_smiles
    blocked_ik = baseline.candidates[0].inchikey

    # Determinism check with identical seed
    repeat = backend.run_molecules_generate(
        MoleculeGenerateRequest(
            seed_smiles=[IBUPROFEN_SMILES],
            n_candidates=6,
            min_tanimoto=0.20,
            max_tanimoto=0.90,
            random_seed=42,
        )
    )
    assert [c.canonical_smiles for c in baseline.candidates] == [
        c.canonical_smiles for c in repeat.candidates
    ]

    # Novelty exclusion check + target property constraints
    novel_req = MoleculeGenerateRequest(
        seed_smiles=[IBUPROFEN_SMILES],
        n_candidates=6,
        excluded_smiles=[blocked_smiles],
        novelty_tanimoto_threshold=0.80,
        target_constraints={"logS": (-4.5, -1.0), "mw": (140.0, 320.0)},
        min_tanimoto=0.20,
        max_tanimoto=0.90,
        random_seed=42,
    )
    novel_resp = backend.run_molecules_generate(novel_req)
    assert len(novel_resp.candidates) >= 1
    for cand in novel_resp.candidates:
        assert cand.inchikey != blocked_ik
        assert cand.novelty_passed is True
        assert cand.max_tanimoto_excluded is not None
        assert cand.max_tanimoto_excluded < novel_req.novelty_tanimoto_threshold


def test_generation_rejects_invalid_seed_smiles() -> None:
    backend = LocalCPUBackend()
    with pytest.raises(ValueError):
        backend.run_molecules_generate(
            MoleculeGenerateRequest(seed_smiles=["DEFINITELY_NOT_SMILES_###"])
        )


def test_colab_api_payload_pii_free_and_archive_contains_benchmarks() -> None:
    req = MoleculeGenerateRequest(seed_smiles=[IBUPROFEN_SMILES], n_candidates=5)
    assert validate_no_pii_in_payload(req.model_dump(mode="json")) == []

    archive_bytes = base64.b64decode(_archive_ml_core_b64())
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        names = set(tar.getnames())
    assert "data/benchmarks/esol_solubility/delaney-processed.csv" in names
    assert "data/benchmarks/esol_solubility/manifest.json" in names
    assert "data/benchmarks/building_blocks_stock.csv" in names
    assert "ml_core/molecules/generator.py" in names


def test_gpu_worker_molecules_requires_cuda_runtime_without_importing_torch() -> None:
    gpu_backend = GPUWorkerBackend()
    with pytest.raises(ComputeBackendUnavailableError):
        gpu_backend.run_molecules_generate(
            MoleculeGenerateRequest(seed_smiles=[ASPIRIN_SMILES], n_candidates=3)
        )


def test_zero_heavy_ml_imports_in_cpu_runtime() -> None:
    """Invariant 4.1: CPU path must never import torch, torch.cuda, chemprop, reinvent, aizynth."""
    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules
    assert "chemprop" not in sys.modules
    assert "reinvent" not in sys.modules
    assert "aizynthfinder" not in sys.modules
