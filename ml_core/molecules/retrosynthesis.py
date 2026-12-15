"""Multi-step industrial retrosynthesis planner backed by local building-block stock.

Uses 48 curated RDKit ``rdChemReactions`` industrial SMARTS reaction templates across
surfactants/oilfield chemistry, core organic synthesis, and industrial heterocycles,
salt/counterion dissociation, ``BRICS.BRICSDecompose`` fallback disconnections, and
strictly local lookup against ``data/benchmarks/building_blocks_stock.csv``.

Routes are ranked lexicographically by:
1. Solved status (``is_solved=True`` strictly preferred)
2. Named SMARTS templates over ``BRICS`` fallback steps
3. Fewer total synthesis steps
4. Lower total leaf precursor cost (``price_rub_per_kg``)

CRITICAL INVARIANT: Never imports ``torch``, ``torch.cuda``, or ``aizynthfinder`` at module load.
"""

from __future__ import annotations

import csv
import importlib.util
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml_core.molecules._rdkit_loader import BRICS, Chem, RDKitMol, rdChemReactions
from ml_core.molecules.cheminformatics import parse_and_canonicalize
from ml_core.schemas.molecules import RetrosynthesisNode

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STOCK_CSV_PATH: Path = _REPO_ROOT / "data" / "benchmarks" / "building_blocks_stock.csv"

_BRICS_DUMMY_RE = re.compile(r"\[\d+\*\]")
_CARBONYL_BRICS_RE = re.compile(r"\[1\*\]")
_UNKNOWN_COST = 1e9
_MAX_PROPOSALS_PER_NODE = 20

# Curated industrial retrosynthesis SMARTS templates (48 templates): (name, reaction_smarts).
# Single-product FGIs are marked in _FGI_TEMPLATE_NAMES and only accepted when in local stock.
_RETRO_REACTION_SPECS: tuple[tuple[str, str], ...] = (
    # --- 1. Surfactants & Oilfield Specialty Chemistry (14 templates) ---
    (
        "Sulfate ester hydrolysis",
        "[C:1]-!@[O:2]-!@[S:3](=[O:4])(=[O:5])[OH:6]>>[C:1][O:2].[O:6][S:3](=[O:4])(=[O:5])O",
    ),
    (
        "Anionic sulfate ester hydrolysis",
        "[C:1]-!@[O:2]-!@[S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][O:2].[S:3](=[O:4])(=[O:5])([O+0H:6])O",
    ),
    (
        "Alkanesulfonate disconnection (chlorosulfonation)",
        "[C;H2,H1:1]-!@[S:2](=[O:3])(=[O:4])[OH,O-:5]>>[C:1]Cl.[S:2](=[O:3])(=[O:4])([O+0H:5])O",
    ),
    (
        "Aromatic sulfonation disconnection",
        "[c:1]-!@[S:2](=[O:3])(=[O:4])[OH,O-:5]>>[c:1].[S:2](=[O:3])(=[O:4])([O+0H:5])O",
    ),
    (
        "Ethoxylate ether cleavage",
        "[#6:1]-!@[O:2]-!@[CH2:3]-!@[CH2:4]-!@[O:5]>>[#6:1][O:2].[O:5][CH2:4][CH2:3]O",
    ),
    (
        "Propoxylate ether cleavage",
        "[#6:1]-!@[O:2]-!@[CH2:3]-!@[CH:4]([CH3:5])-!@[O:6]"
        ">>[#6:1][O:2].[O:6][CH:4]([CH3:5])[CH2:3]O",
    ),
    (
        "Ethoxylation disconnection (ethylene oxide)",
        "[#6:1]-!@[O:2]-!@[CH2:3][CH2:4][OH:5]>>[#6:1][O:2].[CH2:3]1[CH2:4][O:5]1",
    ),
    (
        "Amidoamine disconnection (fatty acid + diamine)",
        "[C:1](=[O:2])-!@[NH:3][CH2:4][CH2:5][CH2:6][N:7]"
        ">>[C:1](=[O:2])O.[NH2:3][CH2:4][CH2:5][CH2:6][N:7]",
    ),
    (
        "Quaternary ammonium N-benzylation disconnection",
        "[#6:1][N+:2]([#6:3])([#6:4])-!@[CH2:5][c:6]>>[#6:1][N+0:2]([#6:3])[#6:4].Cl[CH2:5][c:6]",
    ),
    (
        "Quaternary ammonium N-alkylation disconnection",
        "[#6:1][N+:2]([#6:3])([#6:4])-!@[C;H2,H3;!$(C[c]):5]"
        ">>[#6:1][N+0:2]([#6:3])[#6:4].Cl[C:5]",
    ),
    (
        "Carboxymethyl betaine disconnection (chloroacetic acid)",
        "[#6:1][N+:2]([#6:3])([#6:4])-!@[CH2:5][C:6](=[O:7])[O-:8]"
        ">>[#6:1][N+0:2]([#6:3])[#6:4].Cl[CH2:5][C:6](=[O:7])[O+0H:8]",
    ),
    (
        "Sulfobetaine disconnection (1,3-propanesultone)",
        "[#6:1][N+:2]([#6:3])([#6:4])-!@[CH2:5][CH2:6][CH2:7][S:8](=[O:9])(=[O:10])[O-:11]"
        ">>[#6:1][N+0:2]([#6:3])[#6:4].[O+0:11]1[S:8](=[O:9])(=[O:10])[CH2:7][CH2:6][CH2:5]1",
    ),
    (
        "Phosphate ester hydrolysis",
        "[P:1](=[O:2])([O:3])([O:4])-!@[O:5]-!@[#6:6]>>[P:1](=[O:2])([O:3])([O:4])O.[#6:6][O:5]",
    ),
    (
        "Phosphonate ester hydrolysis",
        "[#6:1][P:2](=[O:3])([O:4])-!@[O:5]-!@[#6:6]>>[#6:1][P:2](=[O:3])([O:4])O.[#6:6][O:5]",
    ),
    # --- 2. Core Organic Synthesis (26 templates) ---
    (
        "Carboxylic ester hydrolysis",
        "[C:1](=[O:2])-!@[O:3]-!@[#6:4]>>[C:1](=[O:2])O.[#6:4][O:3]",
    ),
    (
        "Transesterification (methyl ester + alcohol)",
        "[C:1](=[O:2])-!@[O:3]-!@[C;!$([CH3]);!$(C=O):4]>>[C:1](=[O:2])OC.[C:4][O:3]",
    ),
    (
        "Amide bond disconnection (acid + amine)",
        "[C;!$(C(=O)(N)N);!$(C(=O)(N)O):1](=[O:2])-!@[N:3]>>[C:1](=[O:2])O.[N:3]",
    ),
    (
        "Acyl chloride amidation disconnection",
        "[C;!$(C(=O)(N)N);!$(C(=O)(N)O):1](=[O:2])-!@[N:3]>>[C:1](=[O:2])Cl.[N:3]",
    ),
    (
        "Urea disconnection (isocyanate + amine)",
        "[#6:1][NH:2][C:3](=[O:4])-!@[N:5]>>[#6:1][N:2]=[C:3]=[O:4].[N:5]",
    ),
    (
        "Urea disconnection (carbamoyl chloride + amine)",
        "[N:1][C:2](=[O:3])-!@[NH:4][#6:5]>>[N:1][C:2](=[O:3])Cl.[NH2:4][#6:5]",
    ),
    (
        "Carbamate disconnection (isocyanate + alcohol)",
        "[#6:1][NH:2][C:3](=[O:4])-!@[O:5][#6:6]>>[#6:1][N:2]=[C:3]=[O:4].[#6:6][O:5]",
    ),
    (
        "Carbamate disconnection (chloroformate + amine)",
        "[#6:1][O:2][C:3](=[O:4])-!@[N:5]>>[#6:1][O:2][C:3](=[O:4])Cl.[N:5]",
    ),
    (
        "Sulfonamide disconnection (sulfonic acid + amine)",
        "[S:1](=[O:2])(=[O:3])-!@[N:4]>>[S:1](=[O:2])(=[O:3])O.[N:4]",
    ),
    (
        "Sulfonamide disconnection (sulfonyl chloride + amine)",
        "[S:1](=[O:2])(=[O:3])-!@[N:4]>>[S:1](=[O:2])(=[O:3])Cl.[N:4]",
    ),
    (
        "Sulfonate ester hydrolysis",
        "[#6:1][S:2](=[O:3])(=[O:4])-!@[O:5]-!@[#6:6]>>[#6:1][S:2](=[O:3])(=[O:4])O.[#6:6][O:5]",
    ),
    (
        "Glycidyl ether synthesis (epichlorohydrin)",
        "[#6:1]-!@[O:2]-!@[CH2:3][CH:4]1[CH2:5][O:6]1>>[#6:1][O:2].Cl[CH2:3][CH:4]1[CH2:5][O:6]1",
    ),
    (
        "Aryl-alkyl ether cleavage (Williamson, alcohol)",
        "[c:1]-!@[O:2]-!@[C;!$(C=O):3]>>[c:1][O:2].[C:3]O",
    ),
    (
        "Aryl-alkyl ether cleavage (Williamson, halide)",
        "[c:1]-!@[O:2]-!@[C;!$(C=O):3]>>[c:1][O:2].[C:3]Cl",
    ),
    (
        "Aliphatic ether cleavage (Williamson, alcohol)",
        "[C;!$(C=O):1]-!@[O:2]-!@[C;!$(C=O):3]>>[C:1][O:2].[C:3]O",
    ),
    (
        "Imine condensation disconnection",
        "[#6:1][C:2]=[N:3][#6:4]>>[#6:1][C:2]=O.[N:3][#6:4]",
    ),
    (
        "Epoxide ring opening by amine",
        "[N:1]-!@[CH2:2][CH:3]([OH:4])[#6:5]>>[N:1].[CH2:2]1[CH:3]([#6:5])[O:4]1",
    ),
    (
        "Epoxide ring opening by alcohol/phenol",
        "[#6:1][O:2]-!@[CH2:3][CH:4]([OH:5])[#6:6]>>[#6:1][O:2].[CH2:3]1[CH:4]([#6:6])[O:5]1",
    ),
    (
        "Reductive amination (aldehyde + amine)",
        "[N;!$(NC=O);!$(NS=O):1]-!@[CH2:2][#6:3]>>[N:1].O=[CH:2][#6:3]",
    ),
    (
        "Amine N-alkylation disconnection (alkyl/alpha-halo)",
        "[N;!$(NC=O);!$(NS=O):1]-!@[CH2:2][#6:3]>>[N:1].Cl[CH2:2][#6:3]",
    ),
    (
        "Friedel-Crafts aromatic acylation",
        "[c:1]-!@[C:2](=[O:3])[#6:4]>>[c:1].[#6:4][C:2](=[O:3])O",
    ),
    (
        "Aromatic tert-butylation (Friedel-Crafts)",
        "[c:1]-!@[C:2]([CH3:3])([CH3:4])[CH3:5]>>[c:1].[CH2:5]=[C:2]([CH3:3])[CH3:4]",
    ),
    (
        "Alpha-aryl propionic acid disconnection",
        "[c:1]-!@[CH:2]([C:3])[C:4](=[O:5])[O:6]>>[c:1].[CH:2](Cl)([C:3])[C:4](=[O:5])[O:6]",
    ),
    (
        "Aza-Michael addition disconnection",
        "[N;!$(NC=O):1]-!@[CH2:2][CH2:3][C:4](=[O:5])>>[N:1].[CH2:2]=[CH:3][C:4](=[O:5])",
    ),
    (
        "Suzuki-Miyaura cross-coupling",
        "[c:1]-!@[c:2]>>[c:1]Br.[c:2]B(O)O",
    ),
    (
        "Buchwald-Hartwig C-N cross-coupling",
        "[c:1]-!@[N;!$(NC=O);!$(NS=O):2][#6:3]>>[c:1]Br.[N:2][#6:3]",
    ),
    # --- 3. Functional Group Interconversions (FGI, stock-gated) (3 templates) ---
    (
        "Nitro group reduction (FGI)",
        "[c:1][NH2:2]>>[c:1][N+:2](=O)[O-]",
    ),
    (
        "Nitrile reduction to primary amine (FGI)",
        "[#6:1][CH2:2][NH2:3]>>[#6:1][C:2]#[N:3]",
    ),
    (
        "Nitrile hydrolysis to carboxylic acid (FGI)",
        "[#6:1][C:2](=O)[OH]>>[#6:1][C:2]#N",
    ),
    # --- 4. Industrial Heterocycle Syntheses (5 templates) ---
    (
        "Benzimidazole synthesis (o-phenylenediamine + acid)",
        "[c:1]1[c:2][c:3][c:4][c:5]2[n:6][c:7]([#6:8])[nH:9][c:10]12"
        ">>[NH2:9][c:10]1[c:1][c:2][c:3][c:4][c:5]1[NH2:6].[#6:8][C:7](=O)O",
    ),
    (
        "1,2,3-Triazole synthesis (CuAAC azide + alkyne)",
        "[#6:1][n:2]1[n:3][n:4][c:5]([#6:6])[cH:7]1"
        ">>[#6:1][N:2]=[N+:3]=[N-:4].[#6:6][C:5]#[CH:7]",
    ),
    (
        "Thiazole synthesis (Hantzsch: thioamide + alpha-haloketone)",
        "[#6:1][c:2]1[n:3][c:4]([#6:5])[cH:6][s:7]1"
        ">>[#6:1][C:2](=[S:7])[NH2:3].[#6:5][C:4](=O)[CH2:6]Br",
    ),
    (
        "N-Substituted pyrazole synthesis (Knorr: 1,3-diketone + hydrazine)",
        "[#6:1][c:2]1[cH:3][c:4]([#6:5])[n:6]([#6:7])[n:8]1"
        ">>[#6:1][C:2](=O)[CH2:3][C:4](=O)[#6:5].[#6:7][NH:6][NH2:8]",
    ),
    (
        "Pyrazole synthesis (1,3-diketone + hydrazine)",
        "[#6:1][c:2]1[cH:3][c:4]([#6:5])[nH:6][n:7]1"
        ">>[#6:1][C:2](=O)[CH2:3][C:4](=O)[#6:5].[NH2:6][NH2:7]",
    ),
)

_FGI_TEMPLATE_NAMES: frozenset[str] = frozenset(
    {
        "Nitro group reduction (FGI)",
        "Nitrile reduction to primary amine (FGI)",
        "Nitrile hydrolysis to carboxylic acid (FGI)",
    }
)

# Explicit template specificity priority (lower number = more specific industrial motif).
# Ensures specialized disconnections (e.g., glycidyl ether, betaine, amidoamine, heterocycles)
# always outrank generic ether/amide/alkylation templates on ties in solved status, steps & cost.
_TEMPLATE_SPECIFICITY_PRIORITY: dict[str, int] = {
    # Tier 0: Highly specialized industrial motifs & named heterocycle syntheses
    "Glycidyl ether synthesis (epichlorohydrin)": 0,
    "Carboxymethyl betaine disconnection (chloroacetic acid)": 0,
    "Sulfobetaine disconnection (1,3-propanesultone)": 0,
    "Amidoamine disconnection (fatty acid + diamine)": 0,
    "Quaternary ammonium N-benzylation disconnection": 0,
    "Quaternary ammonium N-alkylation disconnection": 0,
    "Ethoxylation disconnection (ethylene oxide)": 0,
    "Ethoxylate ether cleavage": 0,
    "Propoxylate ether cleavage": 0,
    "Epoxide ring opening by amine": 0,
    "Epoxide ring opening by alcohol/phenol": 0,
    "Benzimidazole synthesis (o-phenylenediamine + acid)": 0,
    "1,2,3-Triazole synthesis (CuAAC azide + alkyne)": 0,
    "Thiazole synthesis (Hantzsch: thioamide + alpha-haloketone)": 0,
    "N-Substituted pyrazole synthesis (Knorr: 1,3-diketone + hydrazine)": 0,
    "Pyrazole synthesis (1,3-diketone + hydrazine)": 0,
    "Alpha-aryl propionic acid disconnection": 0,
    "Aza-Michael addition disconnection": 0,
    # Tier 1: Dedicated functional-group & coupling templates
    "Sulfate ester hydrolysis": 1,
    "Anionic sulfate ester hydrolysis": 1,
    "Alkanesulfonate disconnection (chlorosulfonation)": 1,
    "Aromatic sulfonation disconnection": 1,
    "Phosphate ester hydrolysis": 1,
    "Phosphonate ester hydrolysis": 1,
    "Urea disconnection (isocyanate + amine)": 1,
    "Urea disconnection (carbamoyl chloride + amine)": 1,
    "Carbamate disconnection (isocyanate + alcohol)": 1,
    "Carbamate disconnection (chloroformate + amine)": 1,
    "Sulfonamide disconnection (sulfonic acid + amine)": 1,
    "Sulfonamide disconnection (sulfonyl chloride + amine)": 1,
    "Sulfonate ester hydrolysis": 1,
    "Imine condensation disconnection": 1,
    "Suzuki-Miyaura cross-coupling": 1,
    "Buchwald-Hartwig C-N cross-coupling": 1,
    "Friedel-Crafts aromatic acylation": 1,
    "Aromatic tert-butylation (Friedel-Crafts)": 1,
    "Carboxylic ester hydrolysis": 1,
    "Transesterification (methyl ester + alcohol)": 1,
    "Amide bond disconnection (acid + amine)": 1,
    "Acyl chloride amidation disconnection": 1,
    # Tier 2: Generic ether cleavage & amine alkylation
    "Aryl-alkyl ether cleavage (Williamson, alcohol)": 2,
    "Aryl-alkyl ether cleavage (Williamson, halide)": 2,
    "Aliphatic ether cleavage (Williamson, alcohol)": 2,
    "Reductive amination (aldehyde + amine)": 2,
    "Amine N-alkylation disconnection (alkyl/alpha-halo)": 2,
    # Tier 3: Functional Group Interconversions (stock-gated)
    "Nitro group reduction (FGI)": 3,
    "Nitrile reduction to primary amine (FGI)": 3,
    "Nitrile hydrolysis to carboxylic acid (FGI)": 3,
}


def _template_specificity(rxn_name: str, *, is_brics: bool = False) -> int:
    """Return specificity tier (0 = most specific industrial template, 4 = BRICS fallback)."""
    if is_brics:
        return 4
    return _TEMPLATE_SPECIFICITY_PRIORITY.get(rxn_name, 2)


def estimate_precursor_cost_rub_per_kg(
    precursors: list[str],
    *,
    stock: BuildingBlockStock | None = None,
) -> float | None:
    """Estimate total catalog cost (RUB/kg) of leaf precursors present in local stock."""
    if not precursors:
        return None
    active_stock = stock if stock is not None else get_building_block_stock()
    total = 0.0
    matched = 0
    for smi in precursors:
        try:
            _, can, ik = parse_and_canonicalize(smi)
        except ValueError:
            continue
        rec = active_stock.lookup(can, ik)
        if rec is not None and rec.price_rub_per_kg > 0.0:
            total += float(rec.price_rub_per_kg)
            matched += 1
    if matched == 0:
        return None
    return round(total, 2)

_SALT_NEUTRALIZATION_RULES: tuple[str, ...] = (
    "[O-:1][S:2](=[O:3])(=[O:4])>>[O+0H:1][S:2](=[O:3])(=[O:4])",
    "[O-:1][C:2](=[O:3])>>[O+0H:1][C:2](=[O:3])",
    "[O-:1][c:2]>>[O+0H:1][c:2]",
    "[O-:1][P:2](=[O:3])>>[O+0H:1][P:2](=[O:3])",
)


@dataclass(frozen=True)
class BuildingBlockRecord:
    """Single commercial chemical building block from local stock catalog."""

    block_id: str
    name: str
    category: str
    canonical_smiles: str
    inchikey: str
    price_rub_per_kg: float


class BuildingBlockStock:
    """Indexed lookup over ``data/benchmarks/building_blocks_stock.csv``."""

    def __init__(self, records: list[BuildingBlockRecord]) -> None:
        self._records = records
        self._by_inchikey: dict[str, BuildingBlockRecord] = {
            rec.inchikey: rec for rec in records
        }
        self._by_smiles: dict[str, BuildingBlockRecord] = {
            rec.canonical_smiles: rec for rec in records
        }

    @property
    def records(self) -> list[BuildingBlockRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def lookup(self, canonical_smiles: str, inchikey: str) -> BuildingBlockRecord | None:
        """Look up a molecule in stock by exact InChIKey or canonical SMILES."""
        rec = self._by_inchikey.get(inchikey)
        if rec is not None:
            return rec
        return self._by_smiles.get(canonical_smiles)


@lru_cache(maxsize=4)
def get_building_block_stock(csv_path: str | None = None) -> BuildingBlockStock:
    """Load and cache local commercial building-block stock CSV."""
    resolved = Path(csv_path) if csv_path is not None else DEFAULT_STOCK_CSV_PATH
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Local building blocks stock CSV not found at '{resolved}'. "
            "Air-gapped runtime requires data/benchmarks/building_blocks_stock.csv."
        )

    records: list[BuildingBlockRecord] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            smi = (row.get("canonical_smiles") or "").strip()
            ik = (row.get("inchikey") or "").strip()
            if not smi or not ik:
                continue
            records.append(
                BuildingBlockRecord(
                    block_id=(row.get("block_id") or "").strip(),
                    name=(row.get("name") or "").strip(),
                    category=(row.get("category") or "").strip(),
                    canonical_smiles=smi,
                    inchikey=ik,
                    price_rub_per_kg=float(row.get("price_rub_per_kg") or 0.0),
                )
            )
    return BuildingBlockStock(records)


@lru_cache(maxsize=1)
def _compiled_retro_reactions() -> tuple[tuple[str, Any], ...]:
    compiled: list[tuple[str, Any]] = []
    for name, smarts in _RETRO_REACTION_SPECS:
        rxn = rdChemReactions.ReactionFromSmarts(smarts)
        if rxn is None:
            raise RuntimeError(f"Failed to compile retrosynthesis SMARTS template '{name}'.")
        compiled.append((name, rxn))
    return tuple(compiled)


@lru_cache(maxsize=1)
def _compiled_neutralization_reactions() -> tuple[Any, ...]:
    return tuple(
        rdChemReactions.ReactionFromSmarts(smarts) for smarts in _SALT_NEUTRALIZATION_RULES
    )


def _neutralize_organic_fragment(mol: RDKitMol) -> RDKitMol:
    """Neutralize simple anionic oxygen functional groups (sulfate/carboxylate/phenolate)."""
    current = Chem.Mol(mol)
    for rxn in _compiled_neutralization_reactions():
        for _ in range(4):
            products = rxn.RunReactants((current,))
            if not products:
                break
            candidate = products[0][0]
            try:
                Chem.SanitizeMol(candidate)
                current = candidate
            except Exception:
                break
    return current


def _split_salt_fragments(
    mol: RDKitMol,
) -> list[tuple[str, list[tuple[RDKitMol, str, str]], bool]]:
    """Split multi-component ionic salts (e.g. sodium alkyl sulfates) into acid + counterion."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return []

    parsed_children: list[tuple[RDKitMol, str, str]] = []
    for frag in frags:
        if frag.GetNumHeavyAtoms() > 1:
            frag = _neutralize_organic_fragment(frag)
        can = str(Chem.MolToSmiles(frag, canonical=True))
        ik = str(Chem.MolToInchiKey(frag))
        parsed_children.append((frag, can, ik))
    return [("Salt neutralization / ion dissociation", parsed_children, False)]


def _apply_template_disconnections(
    mol: RDKitMol,
    parent_heavy: int,
    parent_ik: str,
    stock: BuildingBlockStock,
) -> list[tuple[str, list[tuple[RDKitMol, str, str]], bool]]:
    """Apply curated industrial reaction templates to generate chemically valid precursor sets."""
    proposals: list[tuple[str, list[tuple[RDKitMol, str, str]], bool]] = []
    seen_sets: set[tuple[str, tuple[str, ...]]] = set()

    for rxn_name, rxn in _compiled_retro_reactions():
        is_fgi = rxn_name in _FGI_TEMPLATE_NAMES
        try:
            product_sets = rxn.RunReactants((mol,))
        except Exception:
            continue

        for ptuple in product_sets[:6]:
            children: list[tuple[RDKitMol, str, str]] = []
            valid_set = True
            for prod in ptuple:
                try:
                    Chem.SanitizeMol(prod)
                    can = str(Chem.MolToSmiles(prod, canonical=True))
                    re_mol = Chem.MolFromSmiles(can)
                    if re_mol is None:
                        valid_set = False
                        break
                    ik = str(Chem.MolToInchiKey(re_mol))
                except Exception:
                    valid_set = False
                    break

                if ik == parent_ik:
                    valid_set = False
                    break
                if not is_fgi and int(re_mol.GetNumHeavyAtoms()) >= parent_heavy:
                    valid_set = False
                    break
                children.append((re_mol, can, ik))

            if not valid_set:
                continue

            if is_fgi:
                if len(children) != 1:
                    continue
                # Stock-gate FGI steps so they resolve commercially available feedstocks
                # without ever looping or expanding unproductive FGI chains.
                _, fgi_can, fgi_ik = children[0]
                if stock.lookup(fgi_can, fgi_ik) is None:
                    continue
            elif len(children) < 2:
                continue

            # Heavy-atom conservation guard: allow up to +4 heavy atoms for standard leaving
            # groups eliminated in forward synthesis (e.g. Suzuki Br + B(OH)2 = +4, H2O/HCl = +1)
            # while rejecting broken ring-duplicating disconnections.
            total_child_heavy = sum(int(c_mol.GetNumHeavyAtoms()) for c_mol, _, _ in children)
            if total_child_heavy > parent_heavy + 4 or total_child_heavy < parent_heavy - 3:
                continue

            key = (rxn_name, tuple(sorted(item[2] for item in children)))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            proposals.append((rxn_name, children, False))

    return proposals


def _cap_brics_fragment(frag_smiles: str) -> tuple[RDKitMol, str, str] | None:
    """Cap BRICS dummy attachment points with chemically valid H/OH termini."""
    # Replace carbonyl attachment [1*] with OH (forming carboxylic acid) and others with H.
    capped = _CARBONYL_BRICS_RE.sub("O", frag_smiles)
    capped = _BRICS_DUMMY_RE.sub("", capped)
    capped = capped.replace("()", "")
    mol = Chem.MolFromSmiles(capped)
    if mol is None or int(mol.GetNumHeavyAtoms()) < 1:
        # Fallback: replace dummy labels with explicit [H] then RemoveHs.
        alt = _BRICS_DUMMY_RE.sub("[H]", frag_smiles)
        mol = Chem.MolFromSmiles(alt)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
    try:
        Chem.SanitizeMol(mol)
        can = str(Chem.MolToSmiles(mol, canonical=True))
        ik = str(Chem.MolToInchiKey(mol))
    except Exception:
        return None
    if not can or not ik:
        return None
    return mol, can, ik


def _apply_brics_fallback(
    mol: RDKitMol,
    parent_heavy: int,
    parent_ik: str,
) -> list[tuple[str, list[tuple[RDKitMol, str, str]], bool]]:
    """Fallback disconnection via deterministic RDKit BRICS bond cleavage."""
    try:
        raw_frags = sorted(str(frag) for frag in BRICS.BRICSDecompose(mol, minFragmentSize=2))
    except Exception:
        return []
    if len(raw_frags) < 2 or len(raw_frags) > 6:
        return []

    capped_all: list[tuple[RDKitMol, str, str]] = []
    children: list[tuple[RDKitMol, str, str]] = []
    seen_ik: set[str] = set()
    for raw in raw_frags:
        capped = _cap_brics_fragment(raw)
        if capped is None:
            # Abort entire disconnection if any fragment fails chemical capping.
            return []
        c_mol, c_can, c_ik = capped
        if c_ik == parent_ik or int(c_mol.GetNumHeavyAtoms()) >= parent_heavy:
            return []
        capped_all.append(capped)
        if c_ik not in seen_ik:
            seen_ik.add(c_ik)
            children.append((c_mol, c_can, c_ik))

    total_heavy = sum(int(c_mol.GetNumHeavyAtoms()) for c_mol, _, _ in capped_all)
    if total_heavy > parent_heavy + 2 or total_heavy < parent_heavy - 2:
        return []

    if len(children) < 2:
        return []
    return [("BRICS retrosynthetic disconnection", children, True)]


def _collect_leaf_precursors(node: RetrosynthesisNode) -> list[str]:
    """Collect deduplicated leaf precursor SMILES preserving traversal order."""
    if not node.children:
        return [node.smiles]
    leaves: list[str] = []
    seen: set[str] = set()
    for child in node.children:
        for smi in _collect_leaf_precursors(child):
            if smi not in seen:
                seen.add(smi)
                leaves.append(smi)
    return leaves


def _count_reaction_steps(node: RetrosynthesisNode) -> int:
    """Count total synthetic reaction steps in a solved retrosynthesis tree."""
    if node.in_stock or not node.children:
        return 0
    return 1 + sum(_count_reaction_steps(child) for child in node.children)


def _rank_proposal_priority(
    proposal: tuple[str, list[tuple[RDKitMol, str, str]], bool],
    stock: BuildingBlockStock,
) -> tuple[int, int, int, int, float, str]:
    """Sort proposals so immediate all-in-stock specialized cheap named templates go first."""
    rxn_name, children, is_brics = proposal
    n_missing = 0
    known_cost = 0.0
    for _, c_smi, c_ik in children:
        rec = stock.lookup(c_smi, c_ik)
        if rec is None:
            n_missing += 1
        else:
            known_cost += rec.price_rub_per_kg
    spec_rank = _template_specificity(rxn_name, is_brics=is_brics)
    return (
        1 if is_brics else 0,
        n_missing,
        spec_rank,
        len(children),
        round(known_cost, 2),
        rxn_name,
    )


def is_aizynthfinder_available() -> bool:
    """Capability probe checking whether AiZynthFinder is installed without importing it."""
    return importlib.util.find_spec("aizynthfinder") is not None


def solve_retrosynthesis(
    smiles: str,
    *,
    max_depth: int = 4,
    stock: BuildingBlockStock | None = None,
    use_aizynthfinder: bool = False,
    aizynth_config_path: Path | None = None,
) -> tuple[bool, int | None, list[str], RetrosynthesisNode]:
    """Solve multi-step retrosynthesis against local commercial building-block stock.

    Ranks routes by:
    ``is_solved=True`` > fewer ``BRICS`` fallback steps > fewer synthesis steps >
    lower sum of precursor ``price_rub_per_kg`` > fewer precursors.

    Returns ``(is_solved, synthesis_steps, precursors, route_tree)``.
    """
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}.")

    # Capability probe parameters reserved for configured AiZynthFinder workers;
    # this planner executes the deterministic local RDKit template + BRICS engine.
    _ = (use_aizynthfinder, aizynth_config_path)

    mol, canonical_smiles, inchikey = parse_and_canonicalize(smiles)

    active_stock = stock if stock is not None else get_building_block_stock()
    # memo[(ik, depth)] = (solved, brics, steps, cost, spec_sum, solved_leaves, node)
    memo: dict[
        tuple[str, int], tuple[bool, int, int, float, int, int, RetrosynthesisNode]
    ] = {}

    def _search(
        curr_mol: RDKitMol,
        curr_smiles: str,
        curr_ik: str,
        depth: int,
        visited: frozenset[str],
    ) -> tuple[bool, int, int, float, int, int, RetrosynthesisNode, bool]:
        """Return ``(solved, brics, steps, cost, spec_sum, solved_leaves, node, hit_cycle)``."""
        stock_hit = active_stock.lookup(curr_smiles, curr_ik)
        if stock_hit is not None:
            leaf = RetrosynthesisNode(
                smiles=curr_smiles,
                inchikey=curr_ik,
                in_stock=True,
                building_block_name=stock_hit.name,
                reaction_name=None,
                depth=depth,
                children=[],
            )
            return True, 0, 0, stock_hit.price_rub_per_kg, 0, 1, leaf, False

        cache_key = (curr_ik, depth)
        if cache_key in memo:
            c_solved, c_brics, c_steps, c_cost, c_spec, c_leaves, c_node = memo[cache_key]
            return c_solved, c_brics, c_steps, c_cost, c_spec, c_leaves, c_node, False

        if depth >= max_depth:
            unsolved_leaf = RetrosynthesisNode(
                smiles=curr_smiles,
                inchikey=curr_ik,
                in_stock=False,
                building_block_name=None,
                reaction_name=None,
                depth=depth,
                children=[],
            )
            result = (False, 999, 999, _UNKNOWN_COST, 999, 0, unsolved_leaf)
            memo[cache_key] = result
            return False, 999, 999, _UNKNOWN_COST, 999, 0, unsolved_leaf, False

        parent_heavy = int(curr_mol.GetNumHeavyAtoms())
        next_visited = visited | {curr_ik}

        proposals = _split_salt_fragments(curr_mol)
        if not proposals:
            named_proposals = _apply_template_disconnections(
                curr_mol, parent_heavy, curr_ik, active_stock
            )
            named_proposals.sort(key=lambda p: _rank_proposal_priority(p, active_stock))
            proposals = named_proposals[:_MAX_PROPOSALS_PER_NODE]

        best_solved: tuple[int, int, float, int, int, RetrosynthesisNode] | None = None
        best_partial: tuple[int, int, int, int, RetrosynthesisNode] | None = None
        hit_cycle = False

        def _evaluate_proposals(
            prop_list: list[tuple[str, list[tuple[RDKitMol, str, str]], bool]],
        ) -> None:
            nonlocal best_solved, best_partial, hit_cycle

            for rxn_name, child_tuples, is_brics in prop_list:
                if any(c_ik in next_visited for _, _, c_ik in child_tuples):
                    hit_cycle = True
                    continue

                # Branch-and-bound pruning: once we have a 1-step named SMARTS solution,
                # only evaluate other 1-step all-in-stock named proposals (cost/specificity).
                if best_solved is not None and best_solved[0] == 0 and best_solved[1] == 1:
                    if is_brics:
                        continue
                    if any(active_stock.lookup(s, ik) is None for _, s, ik in child_tuples):
                        continue

                child_nodes: list[RetrosynthesisNode] = []
                all_children_solved = True
                total_brics = 1 if is_brics else 0
                total_steps = 1
                total_cost = 0.0
                total_spec = _template_specificity(rxn_name, is_brics=is_brics)
                solved_leaves = 0

                for c_mol, c_smi, c_ik in child_tuples:
                    (
                        c_solved,
                        c_brics,
                        c_steps,
                        c_cost,
                        c_spec,
                        c_leaves,
                        c_node,
                        c_hit_cycle,
                    ) = _search(
                        c_mol,
                        c_smi,
                        c_ik,
                        depth + 1,
                        next_visited,
                    )
                    if c_hit_cycle:
                        hit_cycle = True
                    child_nodes.append(c_node)
                    solved_leaves += c_leaves
                    if not c_solved:
                        all_children_solved = False
                    else:
                        total_brics += c_brics
                        total_steps += c_steps
                        total_cost += c_cost
                        total_spec += c_spec

                node = RetrosynthesisNode(
                    smiles=curr_smiles,
                    inchikey=curr_ik,
                    in_stock=False,
                    building_block_name=None,
                    reaction_name=rxn_name,
                    depth=depth,
                    children=child_nodes,
                )

                if all_children_solved:
                    cand_rank = (
                        total_brics,
                        total_steps,
                        round(total_cost, 2),
                        total_spec,
                        len(child_nodes),
                    )
                    if best_solved is None or cand_rank < best_solved[:5]:
                        best_solved = (
                            total_brics,
                            total_steps,
                            round(total_cost, 2),
                            total_spec,
                            len(child_nodes),
                            node,
                        )
                else:
                    step_spec = _template_specificity(rxn_name, is_brics=is_brics)
                    partial_rank = (
                        -solved_leaves,
                        1 if is_brics else 0,
                        step_spec,
                        len(child_nodes),
                    )
                    if best_partial is None or partial_rank < best_partial[:4]:
                        best_partial = (
                            partial_rank[0],
                            partial_rank[1],
                            partial_rank[2],
                            partial_rank[3],
                            node,
                        )

        _evaluate_proposals(proposals)

        # Only invoke BRICS fallback when no named SMARTS / salt route solved this node.
        if best_solved is None:
            brics_proposals = _apply_brics_fallback(curr_mol, parent_heavy, curr_ik)
            if brics_proposals:
                _evaluate_proposals(brics_proposals)

        if best_solved is not None:
            b_brics, _b_steps, b_cost, b_spec, _n_ch, solved_node = best_solved
            steps_count = _count_reaction_steps(solved_node)
            final_res = (
                True,
                b_brics,
                steps_count,
                b_cost,
                b_spec,
                len(_collect_leaf_precursors(solved_node)),
                solved_node,
            )
            if not hit_cycle:
                memo[cache_key] = final_res
            return (
                final_res[0],
                final_res[1],
                final_res[2],
                final_res[3],
                final_res[4],
                final_res[5],
                final_res[6],
                hit_cycle,
            )

        if best_partial is not None:
            partial_node = best_partial[4]
            partial_res = (
                False,
                999,
                999,
                _UNKNOWN_COST,
                999,
                -best_partial[0],
                partial_node,
            )
            if not hit_cycle:
                memo[cache_key] = partial_res
            return (
                partial_res[0],
                partial_res[1],
                partial_res[2],
                partial_res[3],
                partial_res[4],
                partial_res[5],
                partial_res[6],
                hit_cycle,
            )

        dead_end = RetrosynthesisNode(
            smiles=curr_smiles,
            inchikey=curr_ik,
            in_stock=False,
            building_block_name=None,
            reaction_name=None,
            depth=depth,
            children=[],
        )
        dead_res = (False, 999, 999, _UNKNOWN_COST, 999, 0, dead_end)
        if not hit_cycle:
            memo[cache_key] = dead_res
        return (
            dead_res[0],
            dead_res[1],
            dead_res[2],
            dead_res[3],
            dead_res[4],
            dead_res[5],
            dead_res[6],
            hit_cycle,
        )

    is_solved, _brics, steps, _cost, _spec, _, root_node, _ = _search(
        mol,
        canonical_smiles,
        inchikey,
        depth=0,
        visited=frozenset(),
    )
    precursors = _collect_leaf_precursors(root_node)
    return is_solved, (steps if is_solved else None), precursors, root_node
