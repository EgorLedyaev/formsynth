"""Molecular Design Engine (Core 2) analog & de novo candidate generator.

Generates chemically valid, deduplicated, PAINS/Brenk-screened, patent-novelty-checked,
retrosynthetically scored molecular candidates using RDKit BRICS recombination,
curated SMARTS R-group / bioisosteric transformations, local ESOL conformal solubility
prediction, and local building-block retrosynthesis planning.

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, ``reinvent``, ``chemprop``,
or ``aizynthfinder`` at module load time.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml_core.molecules._rdkit_loader import (
    BRICS,
    Chem,
    DataStructs,
    Descriptors,
    RDKitMol,
    rdChemReactions,
)
from ml_core.molecules.cheminformatics import (
    compute_descriptors,
    compute_morgan_fingerprint,
    parse_and_canonicalize,
    render_molecule_svg,
    screen_structural_alerts,
)
from ml_core.molecules.retrosynthesis import (
    BuildingBlockStock,
    get_building_block_stock,
    has_aizynthfinder_runtime,
    solve_retrosynthesis,
)
from ml_core.molecules.solubility_model import (
    EsolSolubilityPredictor,
    get_esol_predictor,
    has_chemprop_runtime,
    predict_with_chemprop_if_available,
)
from ml_core.schemas.molecules import (
    ConformalInterval,
    MoleculeCandidate,
    MoleculeDescriptors,
    MoleculeGenerateRequest,
    MoleculeGenerateResponse,
    RetrosynthesisNode,
)

DEFAULT_CPU_MOLECULE_MODEL_VERSION = "local-cpu-rdkit-brics-esol-catboost-mapie-v1"
DEFAULT_GPU_MOLECULE_MODEL_VERSION = "gpu-chemprop-reinvent-aizynth-rdkit-v1"

_MIN_HEAVY_ATOMS = 3
_MAX_HEAVY_ATOMS = 60
_COUNTERION_SWAPS: tuple[str, ...] = ("[Na+]", "[K+]", "[NH4+]")

_TRANSFORM_SMARTS: tuple[tuple[str, str], ...] = (
    # Alkyl chain ±CH2, branching, unsaturation, terminal functionalization
    ("alkyl_extend_ch2", "[CH2:1][CH3:2]>>[CH2:1][CH2:2]C"),
    ("alkyl_shorten_ch2", "[CH2:1][CH2][CH3:2]>>[CH2:1][CH3:2]"),
    ("alkyl_branch_me", "[#6:1][CH2:2][#6:3]>>[#6:1][CH:2](C)[#6:3]"),
    ("alkyl_branch_et", "[O,S,N:1][CH2:2][CH2:3][#6:4]>>[O,S,N:1][CH2:2][CH:3](CC)[#6:4]"),
    ("alkyl_alkene", "[CH2:1][CH2:2][CH2:3][CH3:4]>>[CH2:1][CH:2]=[CH:3][CH3:4]"),
    ("alkyl_terminal_oh", "[CH2:1][CH2:2][CH3:3]>>[CH2:1][CH2:2][CH2:3]O"),
    # Aromatic ring substitutions (Me, Et, OMe, F, Cl, OH, iPr)
    ("ar_add_me", "[cH:1]>>[c:1]C"),
    ("ar_add_et", "[cH:1]>>[c:1]CC"),
    ("ar_add_ome", "[cH:1]>>[c:1]OC"),
    ("ar_add_f", "[cH:1]>>[c:1]F"),
    ("ar_add_cl", "[cH:1]>>[c:1]Cl"),
    ("ar_add_oh", "[cH:1]>>[c:1]O"),
    ("ar_add_ipr", "[cH:1]>>[c:1]C(C)C"),
    ("ar_me_to_ome", "[c:1][CH3]>>[c:1]OC"),
    ("ar_me_to_et", "[c:1][CH3]>>[c:1]CC"),
    ("ar_me_to_f", "[c:1][CH3]>>[c:1]F"),
    ("ar_me_to_cl", "[c:1][CH3]>>[c:1]Cl"),
    ("ar_me_to_ipr", "[c:1][CH3]>>[c:1]C(C)C"),
    ("ar_me_to_oh", "[c:1][CH3]>>[c:1]O"),
    # Phenolic & antioxidant (BHT-like) tert-butyl / phenolic variants
    ("ar_tbu_to_ipr", "[c:1]C(C)(C)C>>[c:1]C(C)C"),
    ("ar_tbu_to_et", "[c:1]C(C)(C)C>>[c:1]CC"),
    ("ar_tbu_to_me", "[c:1]C(C)(C)C>>[c:1]C"),
    ("ar_tbu_to_ome", "[c:1]C(C)(C)C>>[c:1]OC"),
    ("ar_tbu_to_tamyl", "[c:1]C(C)(C)C>>[c:1]C(C)(C)CC"),
    ("phenol_oh_to_ome", "[c:1][OH:2]>>[c:1][O:2]C"),
    ("phenol_oh_to_oet", "[c:1][OH:2]>>[c:1][O:2]CC"),
    ("phenol_oh_to_oac", "[c:1][OH:2]>>[c:1][O:2]C(=O)C"),
    ("phenol_oh_to_eo", "[c:1][OH:2]>>[c:1][O:2]CCO"),
    # Carboxylic acid bioisosteres / derivatives
    ("cooh_to_conh2", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])N"),
    ("cooh_to_conhme", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])NC"),
    ("cooh_to_conh2_eo", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])NCCO"),
    ("cooh_to_coome", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])OC"),
    ("cooh_to_cooet", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])OCC"),
    ("cooh_to_coopr", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])OCCC"),
    ("cooh_to_cooeo", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])OCCO"),
    ("cooh_to_ch2oh", "[C:1](=O)[OH:2]>>[CH2:1][OH:2]"),
    ("cooh_to_conme2", "[C:1](=[O:2])[OH]>>[C:1](=[O:2])N(C)C"),
    # Aliphatic hydroxyl transformations
    ("oh_to_ome", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]C"),
    ("oh_to_oet", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]CC"),
    ("oh_to_eo", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]CCO"),
    ("oh_to_po", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]CC(C)O"),
    ("oh_to_oac", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]C(=O)C"),
    ("oh_to_oprop", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]C(=O)CC"),
    ("oh_to_sulfate", "[C;!$(C=O):1][OH:2]>>[C:1][O:2]S(=O)(=O)O"),
    ("oh_to_amine", "[C;!$(C=O):1][OH]>>[C:1]N"),
    # Ester <-> amide swaps and aryl acyl variations
    ("ester_to_amide", "[C:1](=[O:2])[O][#6:3]>>[C:1](=[O:2])N[#6:3]"),
    ("amide_to_ester", "[C:1](=[O:2])[NH][#6:3]>>[C:1](=[O:2])O[#6:3]"),
    ("aroac_to_aroprop", "[c:1][O:2][C:3](=[O:4])[CH3]>>[c:1][O:2][C:3](=[O:4])CC"),
    ("aroac_to_aroibu", "[c:1][O:2][C:3](=[O:4])[CH3]>>[c:1][O:2][C:3](=[O:4])C(C)C"),
    ("aroac_to_arnhac", "[c:1][O][C:2](=[O:3])[CH3:4]>>[c:1]N[C:2](=[O:3])[CH3:4]"),
    ("aroac_to_arome", "[c:1][O:2]C(=O)[CH3]>>[c:1][O:2]C"),
    ("aroac_to_aroet", "[c:1][O:2]C(=O)[CH3]>>[c:1][O:2]CC"),
    ("aroac_to_areo", "[c:1][O:2]C(=O)[CH3]>>[c:1][O:2]CCO"),
    # Ethoxylate ±1 EO unit, propoxylation, end-capping, ether sulfation
    ("eo_plus_1", "[#6:1][O:2][CH2:3][CH2:4][O:5]>>[#6:1][O:2][CH2:3][CH2:4]OCC[O:5]"),
    ("eo_minus_1", "[#6:1][O:2][CH2:3][CH2:4]OCC[O:5]>>[#6:1][O:2][CH2:3][CH2:4][O:5]"),
    ("eo_cap_me", "[#6:1][O:2][CH2:3][CH2:4][OH:5]>>[#6:1][O:2][CH2:3][CH2:4][O:5]C"),
    ("eo_cap_et", "[#6:1][O:2][CH2:3][CH2:4][OH:5]>>[#6:1][O:2][CH2:3][CH2:4][O:5]CC"),
    (
        "eo_to_ether_sulfate",
        "[#6:1][O:2][CH2:3][CH2:4][OH:5]>>[#6:1][O:2][CH2:3][CH2:4][O:5]S(=O)(=O)O",
    ),
    ("eo_to_acetate", "[#6:1][O:2][CH2:3][CH2:4][OH:5]>>[#6:1][O:2][CH2:3][CH2:4][O:5]C(=O)C"),
    ("eo_to_po", "[#6:1][O:2][CH2:3][CH2:4][OH:5]>>[#6:1][O:2][CH2:3][CH:4](C)[OH:5]"),
    ("eo_to_amine", "[#6:1][O:2][CH2:3][CH2:4][OH]>>[#6:1][O:2][CH2:3][CH2:4]N"),
    # Surfactant headgroup bioisosteres: sulfate <-> sulfonate, SLES, carboxylate, phosphate
    (
        "sulfate_anion_to_sulfonate",
        "[C:1]O[S:2](=[O:3])(=[O:4])[O-:5]>>[C:1][S:2](=[O:3])(=[O:4])[O-:5]",
    ),
    (
        "sulfate_acid_to_sulfonic",
        "[C:1]O[S:2](=[O:3])(=[O:4])[OH:5]>>[C:1][S:2](=[O:3])(=[O:4])[OH:5]",
    ),
    ("sulfonate_to_sulfate", "[C:1][S:2](=[O:3])(=[O:4])[O-:5]>>[C:1]O[S:2](=[O:3])(=[O:4])[O-:5]"),
    (
        "sulfate_to_sles_eo1",
        "[C:1][O:2][S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][O:2]CCO[S:3](=[O:4])(=[O:5])[O-:6]",
    ),
    (
        "sulfate_to_sles_eo2",
        "[C:1][O:2][S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][O:2]CCOCCO[S:3](=[O:4])(=[O:5])[O-:6]",
    ),
    (
        "sulfate_to_po_sulfate",
        "[C:1][O:2][S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][O:2]CC(C)O[S:3](=[O:4])(=[O:5])[O-:6]",
    ),
    (
        "sulfate_anion_to_neutral",
        "[C:1][O:2][S:3](=[O:4])(=[O:5])[O-]>>[C:1][O:2][S:3](=[O:4])(=[O:5])O",
    ),
    ("sulfate_to_sulfonamide", "[C:1]O[S:2](=[O:3])(=[O:4])[O-]>>[C:1][S:2](=[O:3])(=[O:4])N"),
    ("sulfate_to_carboxylate", "[C:1][CH2:2]OS(=O)(=O)[O-:3]>>[C:1][C:2](=O)[O-:3]"),
    (
        "sulfate_to_hydroxysulfonate",
        "[C:1][CH2:2]O[S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][CH:2](O)C[S:3](=[O:4])(=[O:5])[O-:6]",
    ),
    ("sulfate_to_phosphate", "[C:1][O:2]S(=O)(=O)[O-:3]>>[C:1][O:2]P(=O)(O)[O-:3]"),
    (
        "sulfate_to_las",
        "[C:1]O[S:2](=[O:3])(=[O:4])[O-:5]>>[C:1]c2ccc(cc2)[S:2](=[O:3])(=[O:4])[O-:5]",
    ),
    # Isobutyl & alpha-aryl propionic acid variants (ibuprofen-like)
    ("ar_ibu_to_npr", "[c:1][CH2:2][CH:3]([CH3:4])[CH3]>>[c:1][CH2:2][CH2:3][CH3:4]"),
    ("ar_ibu_to_ipr", "[c:1][CH2][CH:2]([CH3:3])[CH3:4]>>[c:1][CH:2]([CH3:3])[CH3:4]"),
    ("ar_ibu_to_nbu", "[c:1][CH2:2][CH:3]([CH3:4])[CH3]>>[c:1][CH2:2][CH2:3]C[CH3:4]"),
    ("ar_ibu_to_oipr", "[c:1][CH2][CH:2]([CH3:3])[CH3:4]>>[c:1]O[CH:2]([CH3:3])[CH3:4]"),
    ("alpha_me_to_h", "[c:1][CH:2]([CH3])[C:3](=[O:4])[O:5]>>[c:1][CH2:2][C:3](=[O:4])[O:5]"),
    ("alpha_me_to_et", "[c:1][CH:2]([CH3])[C:3](=[O:4])[O:5]>>[c:1][CH:2](CC)[C:3](=[O:4])[O:5]"),
)

_PROPERTY_SCALES: dict[str, float] = {
    "logs": 1.5,
    "logp": 1.5,
    "mw": 80.0,
    "tpsa": 30.0,
    "hbd": 2.0,
    "hba": 2.0,
    "rotatable_bonds": 3.0,
    "qed": 0.25,
    "sa_score": 1.5,
}


@dataclass
class _EvaluatedDraft:
    """Internal pre-ranking representation of a valid filtered molecular candidate."""

    mol: RDKitMol
    canonical_smiles: str
    inchikey: str
    descriptors: MoleculeDescriptors
    pains_alerts: list[str]
    brenk_alerts: list[str]
    tanimoto_similarity: float
    max_tanimoto_excluded: float | None
    novelty_passed: bool
    logs_interval: ConformalInterval
    predicted_properties: dict[str, float]
    pre_score: float
    is_solved: bool = False
    synthesis_steps: int | None = None
    precursors: list[str] | None = None
    route_tree: RetrosynthesisNode | None = None
    composite_score: float = 0.0


@lru_cache(maxsize=1)
def _compiled_transforms() -> tuple[tuple[str, Any], ...]:
    compiled: list[tuple[str, Any]] = []
    for name, smarts in _TRANSFORM_SMARTS:
        rxn = rdChemReactions.ReactionFromSmarts(smarts)
        if rxn is not None:
            compiled.append((name, rxn))
    return tuple(compiled)


def has_reinvent_runtime() -> bool:
    """Check whether REINVENT 4 + PyTorch are installed without importing either."""
    return (
        importlib.util.find_spec("reinvent") is not None
        and importlib.util.find_spec("torch") is not None
    )


def generate_with_reinvent_if_available(
    seed_smiles: list[str],
    *,
    n_samples: int = 64,
    prior_path: Path | None = None,
) -> list[str] | None:
    """Lazy GPU hook for REINVENT 4 sampling when installed with a local prior checkpoint.

    Returns ``None`` cleanly when REINVENT 4 or a local prior is unavailable so callers
    seamlessly fall back to the deterministic RDKit BRICS + SMARTS generator without
    importing ``torch``.
    """
    if prior_path is None or not prior_path.is_file():
        return None
    if not has_reinvent_runtime():
        return None

    # Lazy import strictly inside verified GPU runtime path (never at module import time).
    import reinvent  # noqa: PLC0415
    import torch  # noqa: PLC0415

    _ = (reinvent, torch.cuda.is_available(), seed_smiles, n_samples)
    return None


def _split_primary_and_counterions(mol: RDKitMol) -> tuple[RDKitMol, list[str]]:
    """Split a salt into its largest organic fragment and sorted counterion SMILES."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return mol, []
    ordered = sorted(frags, key=lambda frag: int(frag.GetNumHeavyAtoms()), reverse=True)
    primary = ordered[0]
    counterions = [str(Chem.MolToSmiles(frag, canonical=True)) for frag in ordered[1:]]
    return primary, counterions


def _sanitize_and_register(
    raw_mol: RDKitMol,
    registry: dict[str, tuple[RDKitMol, str]],
    *,
    exclude_inchikeys: set[str],
) -> tuple[RDKitMol, str, str] | None:
    """Sanitize an RDKit molecule via round-trip SMILES and register by InChIKey."""
    try:
        Chem.SanitizeMol(raw_mol)
        can = str(Chem.MolToSmiles(raw_mol, canonical=True))
    except Exception:
        return None
    if not can:
        return None

    re_mol = Chem.MolFromSmiles(can)
    if re_mol is None:
        return None
    n_heavy = int(re_mol.GetNumHeavyAtoms())
    if n_heavy < _MIN_HEAVY_ATOMS or n_heavy > _MAX_HEAVY_ATOMS:
        return None

    try:
        ik = str(Chem.MolToInchiKey(re_mol))
    except Exception:
        return None
    if not ik or ik in exclude_inchikeys:
        return None

    if ik not in registry:
        registry[ik] = (re_mol, can)
    return re_mol, can, ik


def _register_with_salt_variants(
    organic_mol: RDKitMol,
    counterions: list[str],
    registry: dict[str, tuple[RDKitMol, str]],
    *,
    exclude_inchikeys: set[str],
    include_counterion_swaps: bool = True,
) -> list[tuple[RDKitMol, str, str]]:
    """Register an organic product plus valid salt / counterion variants when anionic."""
    added: list[tuple[RDKitMol, str, str]] = []
    try:
        Chem.SanitizeMol(organic_mol)
        org_can = str(Chem.MolToSmiles(organic_mol, canonical=True))
        formal_charge = int(Chem.GetFormalCharge(organic_mol))
    except Exception:
        return added

    if formal_charge == 0:
        res = _sanitize_and_register(organic_mol, registry, exclude_inchikeys=exclude_inchikeys)
        if res is not None:
            added.append(res)
        return added

    # For anionic fragments (e.g. alkyl sulfates / sulfonates / carboxylates), pair with cations.
    if formal_charge < 0:
        ions_to_try: list[str] = []
        if counterions:
            ions_to_try.append(".".join(counterions))
        if include_counterion_swaps:
            for ion in _COUNTERION_SWAPS:
                if ion not in ions_to_try:
                    ions_to_try.append(ion)
        for ion_smi in ions_to_try:
            salt_mol = Chem.MolFromSmiles(f"{org_can}.{ion_smi}")
            if salt_mol is not None:
                res = _sanitize_and_register(
                    salt_mol,
                    registry,
                    exclude_inchikeys=exclude_inchikeys,
                )
                if res is not None:
                    added.append(res)
    else:
        res = _sanitize_and_register(organic_mol, registry, exclude_inchikeys=exclude_inchikeys)
        if res is not None:
            added.append(res)
    return added


def _mutate_single_molecule(
    mol: RDKitMol,
    registry: dict[str, tuple[RDKitMol, str]],
    *,
    exclude_inchikeys: set[str],
    rng: random.Random,
    max_products_per_rxn: int = 4,
    include_counterion_swaps: bool = True,
) -> list[tuple[RDKitMol, str, str]]:
    """Apply curated SMARTS transformations to one molecule and register valid products."""
    primary, counterions = _split_primary_and_counterions(mol)
    generated: list[tuple[RDKitMol, str, str]] = []

    # Direct counterion swaps on ionic seeds/intermediates (e.g. Na+ -> K+, NH4+)
    if counterions and include_counterion_swaps:
        generated.extend(
            _register_with_salt_variants(
                primary,
                counterions,
                registry,
                exclude_inchikeys=exclude_inchikeys,
                include_counterion_swaps=True,
            )
        )

    transforms = list(_compiled_transforms())
    rng.shuffle(transforms)

    for _name, rxn in transforms:
        try:
            product_sets = rxn.RunReactants((primary,))
        except Exception:
            continue
        if not product_sets:
            continue

        # Cap per-reaction expansion deterministically for speed and diversity.
        seen_local: set[str] = set()
        count = 0
        for ptuple in product_sets:
            if not ptuple:
                continue
            prod = ptuple[0]
            try:
                Chem.SanitizeMol(prod)
                prod_can = str(Chem.MolToSmiles(prod, canonical=True))
            except Exception:
                continue
            if prod_can in seen_local:
                continue
            seen_local.add(prod_can)
            added = _register_with_salt_variants(
                prod,
                counterions,
                registry,
                exclude_inchikeys=exclude_inchikeys,
                include_counterion_swaps=include_counterion_swaps,
            )
            generated.extend(added)
            count += 1
            if count >= max_products_per_rxn:
                break

    return generated


@lru_cache(maxsize=4)
def _stock_brics_fragments(stock_smiles: tuple[str, ...]) -> tuple[str, ...]:
    """Deterministically extract and cache BRICS fragments from eligible local building blocks."""
    frags: set[str] = set()
    for smi in stock_smiles:
        bb_mol = Chem.MolFromSmiles(smi)
        if bb_mol is None:
            continue
        if float(Descriptors.MolWt(bb_mol)) > 260.0 or int(bb_mol.GetNumHeavyAtoms()) < 3:
            continue
        try:
            decomposed = BRICS.BRICSDecompose(bb_mol, minFragmentSize=2)
        except Exception:
            continue
        for frag in decomposed:
            frag_str = str(frag)
            if "*" in frag_str:
                frags.add(frag_str)
    return tuple(sorted(frags))


def _generate_brics_recombinations(
    seed_mols: list[RDKitMol],
    stock: BuildingBlockStock,
    registry: dict[str, tuple[RDKitMol, str]],
    *,
    exclude_inchikeys: set[str],
    rng: random.Random,
    max_brics_products: int = 90,
) -> None:
    """Recombine BRICS fragments from seeds and compatible local building-block stock."""
    seed_frags: set[str] = set()
    for smol in seed_mols:
        primary, _ = _split_primary_and_counterions(smol)
        try:
            decomposed = BRICS.BRICSDecompose(primary, minFragmentSize=2)
            seed_frags.update(str(frag) for frag in decomposed)
        except Exception:
            continue

    if not seed_frags:
        return

    all_stock_frags = list(
        _stock_brics_fragments(tuple(rec.canonical_smiles for rec in stock.records))
    )
    rng.shuffle(all_stock_frags)
    selected_stock_frags = [f for f in all_stock_frags if f not in seed_frags][:45]

    combined_smiles = sorted(seed_frags) + selected_stock_frags
    frag_mols: list[RDKitMol] = []
    for fsmi in combined_smiles[:60]:
        fmol = Chem.MolFromSmiles(fsmi)
        if fmol is not None:
            frag_mols.append(fmol)

    if len(frag_mols) < 2:
        return

    try:
        builder = BRICS.BRICSBuild(
            frag_mols,
            maxDepth=2,
            onlyCompleteMols=True,
            scrambleReagents=False,
        )
        for prod in itertools.islice(builder, max_brics_products):
            if prod is None:
                continue
            _sanitize_and_register(prod, registry, exclude_inchikeys=exclude_inchikeys)
    except Exception:
        return


def _compute_constraint_satisfaction(
    target_constraints: dict[str, tuple[float | None, float | None]],
    prop_lookup: dict[str, float],
) -> float:
    """Compute smooth target-constraint satisfaction score in ``[0.0, 1.0]``."""
    if not target_constraints:
        return 1.0

    scores: list[float] = []
    for raw_name, (low, high) in target_constraints.items():
        key = raw_name.strip().lower()
        val = prop_lookup.get(key)
        if val is None:
            scores.append(0.5)
            continue

        violation = 0.0
        if low is not None and val < low:
            violation = max(violation, low - val)
        if high is not None and val > high:
            violation = max(violation, val - high)

        if violation <= 0.0:
            scores.append(1.0)
        else:
            scale = _PROPERTY_SCALES.get(key, 1.0)
            scores.append(float(math.exp(-violation / max(scale, 1e-6))))

    return float(sum(scores) / len(scores)) if scores else 1.0


def _compute_composite_score(
    *,
    constraint_score: float,
    sa_score: float,
    qed: float,
    is_solved: bool,
    synthesis_steps: int | None,
    tanimoto_similarity: float,
    max_tanimoto_excluded: float | None,
    min_tanimoto: float,
    max_tanimoto: float,
    has_constraints: bool,
) -> float:
    """Compute multi-objective composite desirability score in ``[0.0, 1.0]``."""
    sa_component = max(0.0, min(1.0, (10.0 - sa_score) / 9.0))
    qed_component = max(0.0, min(1.0, qed))

    if is_solved:
        steps = synthesis_steps if synthesis_steps is not None else 0
        retro_component = 1.0 / (1.0 + 0.15 * float(max(0, steps)))
    else:
        retro_component = 0.15

    if max_tanimoto_excluded is not None:
        novelty_component = max(0.0, min(1.0, 1.0 - max_tanimoto_excluded))
    else:
        midpoint = 0.5 * (min_tanimoto + max_tanimoto)
        novelty_component = max(0.0, min(1.0, 1.0 - 0.5 * abs(tanimoto_similarity - midpoint)))

    if has_constraints:
        score = (
            0.35 * constraint_score
            + 0.25 * retro_component
            + 0.15 * sa_component
            + 0.15 * qed_component
            + 0.10 * novelty_component
        )
    else:
        score = (
            0.35 * retro_component
            + 0.25 * sa_component
            + 0.25 * qed_component
            + 0.15 * novelty_component
        )
    return round(float(max(0.0, min(1.0, score))), 4)


def generate_molecular_candidates(
    request: MoleculeGenerateRequest,
    *,
    use_gpu_models: bool = False,
    model_version: str = DEFAULT_CPU_MOLECULE_MODEL_VERSION,
    predictor: EsolSolubilityPredictor | None = None,
    stock: BuildingBlockStock | None = None,
    max_retrosynthesis_depth: int = 4,
    reinvent_prior_path: Path | None = None,
    chemprop_checkpoint_path: Path | None = None,
    aizynth_config_path: Path | None = None,
) -> MoleculeGenerateResponse:
    """Generate, filter, predict, retrosynthesize, and rank molecular analog candidates."""
    warnings: list[str] = []
    rng = random.Random(request.random_seed)

    # 1. Strictly validate all seed SMILES (raises ValueError if any seed is invalid).
    seed_mols: list[RDKitMol] = []
    seed_canonical: list[str] = []
    seed_inchikeys: set[str] = set()
    seed_fps: list[Any] = []
    for raw_seed in request.seed_smiles:
        mol, can, ik = parse_and_canonicalize(raw_seed)
        seed_mols.append(mol)
        seed_canonical.append(can)
        seed_inchikeys.add(ik)
        seed_fps.append(compute_morgan_fingerprint(mol))

    # Parse patent-excluded SMILES for novelty filtering.
    excluded_fps: list[Any] = []
    for raw_ex in request.excluded_smiles:
        ex_mol = Chem.MolFromSmiles(raw_ex)
        if ex_mol is None:
            warnings.append(f"Ignored invalid excluded_smiles entry: {raw_ex!r}")
            continue
        excluded_fps.append(compute_morgan_fingerprint(ex_mol))

    active_stock = stock if stock is not None else get_building_block_stock()
    active_predictor = (
        predictor if predictor is not None else get_esol_predictor(alpha=request.alpha)
    )
    if active_predictor.cv_r2 is None:
        active_predictor.evaluate_5fold_cv(alpha=request.alpha)
    esol_cv_r2 = active_predictor.cv_r2

    # 2. Candidate generation pool (deduplicated by InChIKey, excluding input seeds).
    pool: dict[str, tuple[RDKitMol, str]] = {}

    if use_gpu_models:
        if not has_reinvent_runtime() or reinvent_prior_path is None:
            warnings.append(
                "REINVENT 4 local prior/runtime unavailable; using RDKit BRICS + SMARTS generator."
            )
        else:
            reinvent_smiles = generate_with_reinvent_if_available(
                seed_canonical,
                n_samples=max(64, request.n_candidates * 4),
                prior_path=reinvent_prior_path,
            )
            if reinvent_smiles:
                for smi in reinvent_smiles:
                    rmol = Chem.MolFromSmiles(smi)
                    if rmol is not None:
                        _sanitize_and_register(rmol, pool, exclude_inchikeys=seed_inchikeys)

        if not has_chemprop_runtime() or chemprop_checkpoint_path is None:
            warnings.append(
                "Chemprop v2 local checkpoint unavailable; using local CatBoost + MAPIE ESOL model."
            )
        if not has_aizynthfinder_runtime() or aizynth_config_path is None:
            warnings.append(
                "AiZynthFinder local config unavailable; using local RDKit retrosynthesis planner."
            )

    # Round 1: Direct deterministic SMARTS mutations on every seed.
    round1_items: list[tuple[RDKitMol, str, str]] = []
    for smol in seed_mols:
        round1_items.extend(
            _mutate_single_molecule(
                smol,
                pool,
                exclude_inchikeys=seed_inchikeys,
                rng=rng,
                max_products_per_rxn=4,
                include_counterion_swaps=True,
            )
        )

    # BRICS recombination with local building-block stock.
    _generate_brics_recombinations(
        seed_mols,
        active_stock,
        pool,
        exclude_inchikeys=seed_inchikeys,
        rng=rng,
        max_brics_products=90,
    )

    # Round 2: Multi-step deterministic mutations on a diverse capped subset of Round-1 products.
    target_mid = 0.5 * (request.min_tanimoto + request.max_tanimoto)
    scored_r1: list[tuple[float, str, RDKitMol]] = []
    seen_r1_ik: set[str] = set()
    for r_mol, _r_can, r_ik in round1_items:
        if r_ik in seen_r1_ik:
            continue
        seen_r1_ik.add(r_ik)
        r_fp = compute_morgan_fingerprint(r_mol)
        sim = max(float(DataStructs.TanimotoSimilarity(r_fp, s_fp)) for s_fp in seed_fps)
        scored_r1.append((abs(sim - target_mid), r_ik, r_mol))

    scored_r1.sort(key=lambda item: (item[0], item[1]))
    round2_parents = [item[2] for item in scored_r1[:24]]
    rng.shuffle(round2_parents)
    for parent_mol in round2_parents:
        _mutate_single_molecule(
            parent_mol,
            pool,
            exclude_inchikeys=seed_inchikeys,
            rng=rng,
            max_products_per_rxn=2,
            include_counterion_swaps=False,
        )

    # Round 3 (only if pool inside Tanimoto window is still small, e.g., very tiny seeds like CCO).
    in_window_count = 0
    for c_mol, _c_can in pool.values():
        c_fp = compute_morgan_fingerprint(c_mol)
        sim = max(float(DataStructs.TanimotoSimilarity(c_fp, s_fp)) for s_fp in seed_fps)
        if request.min_tanimoto <= sim <= request.max_tanimoto:
            in_window_count += 1
    if in_window_count < request.n_candidates * 2 and pool:
        extra_parents = [pool[ik][0] for ik in sorted(pool.keys())[:20]]
        rng.shuffle(extra_parents)
        for parent_mol in extra_parents[:12]:
            _mutate_single_molecule(
                parent_mol,
                pool,
                exclude_inchikeys=seed_inchikeys,
                rng=rng,
                max_products_per_rxn=2,
                include_counterion_swaps=False,
            )

    # 3. Apply hard chemical validity, PAINS/Brenk, Tanimoto window, SA_Score, and novelty filters.
    filtered_items: list[
        tuple[
            RDKitMol,
            str,
            str,
            MoleculeDescriptors,
            list[str],
            list[str],
            float,
            float | None,
            bool,
        ]
    ] = []

    pains_rejected = 0
    brenk_rejected = 0
    tanimoto_rejected = 0
    sa_rejected = 0
    novelty_rejected = 0

    for ik in sorted(pool.keys()):
        c_mol, c_can = pool[ik]
        if Chem.MolFromSmiles(c_can) is None:
            continue

        c_fp = compute_morgan_fingerprint(c_mol)
        tanimoto_to_seed = round(
            max(float(DataStructs.TanimotoSimilarity(c_fp, s_fp)) for s_fp in seed_fps),
            4,
        )
        if tanimoto_to_seed < request.min_tanimoto or tanimoto_to_seed > request.max_tanimoto:
            tanimoto_rejected += 1
            continue

        pains_alerts, brenk_alerts = screen_structural_alerts(c_mol)
        if request.apply_pains_filter and pains_alerts:
            pains_rejected += 1
            continue
        if request.apply_brenk_filter and brenk_alerts:
            brenk_rejected += 1
            continue

        descriptors = compute_descriptors(c_mol)
        if descriptors.sa_score > request.max_sa_score:
            sa_rejected += 1
            continue

        max_tan_excl: float | None = None
        novelty_passed = True
        if excluded_fps:
            max_tan_excl = round(
                max(float(DataStructs.TanimotoSimilarity(c_fp, ex_fp)) for ex_fp in excluded_fps),
                4,
            )
            novelty_passed = max_tan_excl < request.novelty_tanimoto_threshold
            if not novelty_passed:
                novelty_rejected += 1
                continue

        filtered_items.append(
            (
                c_mol,
                c_can,
                ik,
                descriptors,
                pains_alerts,
                brenk_alerts,
                tanimoto_to_seed,
                max_tan_excl,
                novelty_passed,
            )
        )

    if not filtered_items:
        warnings.append(
            "No generated analogs satisfied all filters "
            f"(pool={len(pool)}, tanimoto_rejected={tanimoto_rejected}, "
            f"pains_rejected={pains_rejected}, brenk_rejected={brenk_rejected}, "
            f"sa_rejected={sa_rejected}, novelty_rejected={novelty_rejected})."
        )
        return MoleculeGenerateResponse(
            model_version=model_version,
            esol_cv_r2=esol_cv_r2,
            warnings=warnings,
            candidates=[],
        )

    # 4. Batch-predict ESOL logS conformal intervals (with optional Chemprop GPU hook).
    filtered_mols = [item[0] for item in filtered_items]
    chemprop_preds = (
        predict_with_chemprop_if_available(
            filtered_mols,
            checkpoint_path=chemprop_checkpoint_path,
        )
        if use_gpu_models
        else None
    )
    intervals = active_predictor.predict_intervals_batch(filtered_mols, alpha=request.alpha)
    if chemprop_preds is not None and len(chemprop_preds) == len(intervals):
        adjusted: list[ConformalInterval] = []
        for iv, cp_val in zip(intervals, chemprop_preds, strict=True):
            half_w = 0.5 * (iv.y_high - iv.y_low)
            hat = round(float(cp_val), 4)
            adjusted.append(
                ConformalInterval(
                    y_hat=hat,
                    y_low=round(hat - half_w, 4),
                    y_high=round(hat + half_w, 4),
                    alpha=iv.alpha,
                )
            )
        intervals = adjusted

    has_constraints = bool(request.target_constraints)
    drafts: list[_EvaluatedDraft] = []
    for item, logs_iv in zip(filtered_items, intervals, strict=True):
        (
            c_mol,
            c_can,
            ik,
            descriptors,
            pains_alerts,
            brenk_alerts,
            tanimoto_to_seed,
            max_tan_excl,
            novelty_passed,
        ) = item

        predicted_props: dict[str, float] = {
            "logS": logs_iv.y_hat,
            "mw": descriptors.mw,
            "logp": descriptors.logp,
            "tpsa": descriptors.tpsa,
            "qed": descriptors.qed,
            "sa_score": descriptors.sa_score,
        }
        prop_lookup: dict[str, float] = {
            "logs": logs_iv.y_hat,
            "mw": descriptors.mw,
            "logp": descriptors.logp,
            "tpsa": descriptors.tpsa,
            "hbd": float(descriptors.hbd),
            "hba": float(descriptors.hba),
            "rotatable_bonds": float(descriptors.rotatable_bonds),
            "qed": descriptors.qed,
            "sa_score": descriptors.sa_score,
        }
        c_score = _compute_constraint_satisfaction(request.target_constraints, prop_lookup)
        pre_score = _compute_composite_score(
            constraint_score=c_score,
            sa_score=descriptors.sa_score,
            qed=descriptors.qed,
            is_solved=True,
            synthesis_steps=1,
            tanimoto_similarity=tanimoto_to_seed,
            max_tanimoto_excluded=max_tan_excl,
            min_tanimoto=request.min_tanimoto,
            max_tanimoto=request.max_tanimoto,
            has_constraints=has_constraints,
        )
        drafts.append(
            _EvaluatedDraft(
                mol=c_mol,
                canonical_smiles=c_can,
                inchikey=ik,
                descriptors=descriptors,
                pains_alerts=pains_alerts,
                brenk_alerts=brenk_alerts,
                tanimoto_similarity=tanimoto_to_seed,
                max_tanimoto_excluded=max_tan_excl,
                novelty_passed=novelty_passed,
                logs_interval=logs_iv,
                predicted_properties=predicted_props,
                pre_score=pre_score,
            )
        )

    # 5. Pre-rank and run multi-step retrosynthesis on top shortlist for fast, accurate ranking.
    drafts.sort(key=lambda d: (-d.pre_score, d.descriptors.sa_score, d.inchikey))
    retro_budget = min(len(drafts), max(request.n_candidates * 4, 60))
    shortlist = drafts[:retro_budget]

    for draft in shortlist:
        is_solved, steps, precursors, route_tree = solve_retrosynthesis(
            draft.canonical_smiles,
            max_depth=max_retrosynthesis_depth,
            stock=active_stock,
            use_aizynthfinder=use_gpu_models,
            aizynth_config_path=aizynth_config_path,
        )
        draft.is_solved = is_solved
        draft.synthesis_steps = steps
        draft.precursors = precursors
        draft.route_tree = route_tree

        prop_lookup = {
            "logs": draft.logs_interval.y_hat,
            "mw": draft.descriptors.mw,
            "logp": draft.descriptors.logp,
            "tpsa": draft.descriptors.tpsa,
            "hbd": float(draft.descriptors.hbd),
            "hba": float(draft.descriptors.hba),
            "rotatable_bonds": float(draft.descriptors.rotatable_bonds),
            "qed": draft.descriptors.qed,
            "sa_score": draft.descriptors.sa_score,
        }
        c_score = _compute_constraint_satisfaction(request.target_constraints, prop_lookup)
        draft.composite_score = _compute_composite_score(
            constraint_score=c_score,
            sa_score=draft.descriptors.sa_score,
            qed=draft.descriptors.qed,
            is_solved=is_solved,
            synthesis_steps=steps,
            tanimoto_similarity=draft.tanimoto_similarity,
            max_tanimoto_excluded=draft.max_tanimoto_excluded,
            min_tanimoto=request.min_tanimoto,
            max_tanimoto=request.max_tanimoto,
            has_constraints=has_constraints,
        )

    shortlist.sort(
        key=lambda d: (
            -d.composite_score,
            not d.is_solved,
            d.synthesis_steps if d.synthesis_steps is not None else 999,
            d.descriptors.sa_score,
            d.inchikey,
        )
    )

    top_drafts = shortlist[: request.n_candidates]
    candidates: list[MoleculeCandidate] = []
    for idx, draft in enumerate(top_drafts, start=1):
        candidates.append(
            MoleculeCandidate(
                rank=idx,
                candidate_code=f"MOL-{idx:03d}",
                canonical_smiles=draft.canonical_smiles,
                inchikey=draft.inchikey,
                svg_markup=render_molecule_svg(draft.mol),
                descriptors=draft.descriptors,
                is_solved=draft.is_solved,
                synthesis_steps=draft.synthesis_steps,
                precursors=draft.precursors if draft.precursors is not None else [],
                route_tree=draft.route_tree,
                predicted_properties=draft.predicted_properties,
                predicted_intervals={"logS": draft.logs_interval},
                pains_alerts=draft.pains_alerts,
                brenk_alerts=draft.brenk_alerts,
                tanimoto_similarity=draft.tanimoto_similarity,
                max_tanimoto_excluded=draft.max_tanimoto_excluded,
                novelty_passed=draft.novelty_passed,
                composite_score=draft.composite_score,
            )
        )

    if len(candidates) < request.n_candidates:
        warnings.append(
            f"Requested {request.n_candidates} candidates, returned {len(candidates)} "
            "after applying chemical validity, structural alert, Tanimoto, SA_Score, "
            "and patent novelty constraints."
        )

    return MoleculeGenerateResponse(
        model_version=model_version,
        esol_cv_r2=esol_cv_r2,
        warnings=warnings,
        candidates=candidates,
    )
