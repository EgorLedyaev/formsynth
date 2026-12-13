"""Multi-step industrial retrosynthesis planner backed by local building-block stock.

Uses RDKit ``rdChemReactions`` industrial reaction templates, salt/counterion dissociation,
``BRICS.BRICSDecompose`` fallback disconnections, and strictly local lookup against
``data/benchmarks/building_blocks_stock.csv``.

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

_RETRO_REACTION_SPECS: tuple[tuple[str, str], ...] = (
    (
        "Sulfate ester hydrolysis",
        "[C:1]-!@[O:2]-!@[S:3](=[O:4])(=[O:5])[O:6]>>[C:1][O:2].[O:6][S:3](=[O:4])(=[O:5])O",
    ),
    (
        "Anionic sulfate ester hydrolysis",
        "[C:1]-!@[O:2]-!@[S:3](=[O:4])(=[O:5])[O-:6]>>[C:1][O:2].[S:3](=[O:4])(=[O:5])([O+0H:6])O",
    ),
    (
        "Carboxylic ester hydrolysis",
        "[C:1](=[O:2])-!@[O:3]-!@[#6:4]>>[C:1](=[O:2])O.[#6:4][O:3]",
    ),
    (
        "Amide bond disconnection",
        "[C:1](=[O:2])-!@[N:3]>>[C:1](=[O:2])O.[N:3]",
    ),
    (
        "Sulfonamide disconnection",
        "[S:1](=[O:2])(=[O:3])-!@[N:4]>>[S:1](=[O:2])(=[O:3])O.[N:4]",
    ),
    (
        "Sulfonate ester hydrolysis",
        "[#6:1][S:2](=[O:3])(=[O:4])-!@[O:5]-!@[#6:6]>>[#6:1][S:2](=[O:3])(=[O:4])O.[#6:6][O:5]",
    ),
    (
        "Ethoxylate ether cleavage",
        "[#6:1]-!@[O:2]-!@[CH2:3]-!@[CH2:4]-!@[O:5]>>[#6:1][O:2].[O:5][CH2:4][CH2:3]O",
    ),
    (
        "Aryl-alkyl ether cleavage (Williamson)",
        "[c:1]-!@[O:2]-!@[C;!$(C=O):3]>>[c:1][O:2].[C:3]O",
    ),
    (
        "Aliphatic ether cleavage (Williamson)",
        "[C;!$(C=O):1]-!@[O:2]-!@[C;!$(C=O):3]>>[C:1][O:2].[C:3]O",
    ),
    (
        "Alpha-aryl propionic acid disconnection",
        "[c:1]-!@[CH:2]([C:3])[C:4](=[O:5])[O:6]>>[c:1].[CH:2](Cl)([C:3])[C:4](=[O:5])[O:6]",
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
        "Aromatic sulfonation disconnection",
        "[c:1]-!@[S:2](=[O:3])(=[O:4])[O:5]>>[c:1].[S:2](=[O:3])(=[O:4])([O+0H:5])O",
    ),
    (
        "Aromatic alkylation disconnection",
        "[c:1]-!@[CH2:2]-!@[C:3]>>[c:1].Cl[CH2:2][C:3]",
    ),
)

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
    return tuple(
        (name, rdChemReactions.ReactionFromSmarts(smarts))
        for name, smarts in _RETRO_REACTION_SPECS
    )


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


def _split_salt_fragments(mol: RDKitMol) -> list[tuple[str, list[tuple[RDKitMol, str, str]]]]:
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
    return [("Salt neutralization / ion dissociation", parsed_children)]


def _apply_template_disconnections(
    mol: RDKitMol,
    parent_heavy: int,
    parent_ik: str,
) -> list[tuple[str, list[tuple[RDKitMol, str, str]]]]:
    """Apply curated industrial reaction templates to generate chemically valid precursor sets."""
    proposals: list[tuple[str, list[tuple[RDKitMol, str, str]]]] = []
    seen_sets: set[tuple[str, tuple[str, ...]]] = set()

    for rxn_name, rxn in _compiled_retro_reactions():
        try:
            product_sets = rxn.RunReactants((mol,))
        except Exception:
            continue

        for ptuple in product_sets[:8]:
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

                if ik == parent_ik or int(re_mol.GetNumHeavyAtoms()) >= parent_heavy:
                    valid_set = False
                    break
                children.append((re_mol, can, ik))

            if not valid_set or len(children) < 2:
                continue

            # Heavy-atom conservation guard: allow at most +/-2 heavy atoms (e.g. H2O/HCl
            # addition on hydrolysis/cleavage) and strictly reject ring-duplication inflation
            # or silent atom loss.
            total_child_heavy = sum(int(c_mol.GetNumHeavyAtoms()) for c_mol, _, _ in children)
            if total_child_heavy > parent_heavy + 2 or total_child_heavy < parent_heavy - 2:
                continue

            key = (rxn_name, tuple(sorted(item[2] for item in children)))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            proposals.append((rxn_name, children))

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
) -> list[tuple[str, list[tuple[RDKitMol, str, str]]]]:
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
    return [("BRICS retrosynthetic disconnection", children)]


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

    Returns ``(is_solved, synthesis_steps, precursors, route_tree)``.
    """
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}.")

    # Capability probe parameters reserved for configured AiZynthFinder workers;
    # this planner executes the deterministic local RDKit template + BRICS engine.
    _ = (use_aizynthfinder, aizynth_config_path)

    mol, canonical_smiles, inchikey = parse_and_canonicalize(smiles)

    active_stock = stock if stock is not None else get_building_block_stock()
    memo: dict[tuple[str, int], tuple[bool, int, int, RetrosynthesisNode]] = {}

    def _search(
        curr_mol: RDKitMol,
        curr_smiles: str,
        curr_ik: str,
        depth: int,
        visited: frozenset[str],
    ) -> tuple[bool, int, int, RetrosynthesisNode, bool]:
        """Return ``(solved, steps, solved_leaf_count, node, hit_cycle)``."""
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
            return True, 0, 1, leaf, False

        cache_key = (curr_ik, depth)
        if cache_key in memo:
            cached_solved, cached_steps, cached_leaves, cached_node = memo[cache_key]
            return cached_solved, cached_steps, cached_leaves, cached_node, False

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
            result = (False, 999, 0, unsolved_leaf)
            memo[cache_key] = result
            return False, 999, 0, unsolved_leaf, False

        parent_heavy = int(curr_mol.GetNumHeavyAtoms())
        next_visited = visited | {curr_ik}

        proposals = _split_salt_fragments(curr_mol)
        if not proposals:
            proposals = _apply_template_disconnections(curr_mol, parent_heavy, curr_ik)
        if not proposals:
            proposals = _apply_brics_fallback(curr_mol, parent_heavy, curr_ik)

        best_solved: tuple[int, int, RetrosynthesisNode] | None = None
        best_partial: tuple[int, int, RetrosynthesisNode] | None = None
        hit_cycle = False

        for rxn_name, child_tuples in proposals:
            if any(c_ik in next_visited for _, _, c_ik in child_tuples):
                hit_cycle = True
                continue

            child_nodes: list[RetrosynthesisNode] = []
            all_children_solved = True
            total_steps = 1
            solved_leaves = 0

            for c_mol, c_smi, c_ik in child_tuples:
                c_solved, c_steps, c_leaves, c_node, c_hit_cycle = _search(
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
                    total_steps += c_steps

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
                candidate_rank = (total_steps, len(child_nodes))
                if best_solved is None or candidate_rank < (best_solved[0], best_solved[1]):
                    best_solved = (total_steps, len(child_nodes), node)
                    if total_steps == 1:
                        break
            else:
                partial_rank = (-solved_leaves, len(child_nodes))
                if best_partial is None or partial_rank < (best_partial[0], best_partial[1]):
                    best_partial = (partial_rank[0], partial_rank[1], node)

        if best_solved is not None:
            solved_node = best_solved[2]
            steps_count = _count_reaction_steps(solved_node)
            final_res = (True, steps_count, len(_collect_leaf_precursors(solved_node)), solved_node)
            if not hit_cycle:
                memo[cache_key] = final_res
            return final_res[0], final_res[1], final_res[2], final_res[3], hit_cycle

        if best_partial is not None:
            partial_node = best_partial[2]
            partial_res = (False, 999, -best_partial[0], partial_node)
            if not hit_cycle:
                memo[cache_key] = partial_res
            return partial_res[0], partial_res[1], partial_res[2], partial_res[3], hit_cycle

        dead_end = RetrosynthesisNode(
            smiles=curr_smiles,
            inchikey=curr_ik,
            in_stock=False,
            building_block_name=None,
            reaction_name=None,
            depth=depth,
            children=[],
        )
        dead_res = (False, 999, 0, dead_end)
        if not hit_cycle:
            memo[cache_key] = dead_res
        return dead_res[0], dead_res[1], dead_res[2], dead_res[3], hit_cycle

    is_solved, steps, _, root_node, _ = _search(
        mol,
        canonical_smiles,
        inchikey,
        depth=0,
        visited=frozenset(),
    )
    precursors = _collect_leaf_precursors(root_node)
    return is_solved, (steps if is_solved else None), precursors, root_node
