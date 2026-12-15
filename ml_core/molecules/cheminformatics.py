"""RDKit cheminformatics primitives: canonicalization, descriptors, SA_Score, alerts, ECFP4, SVG."""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ml_core.molecules._rdkit_loader import (
    QED,
    Chem,
    Crippen,
    DataStructs,
    Descriptors,
    FilterCatalog,
    Lipinski,
    RDConfig,
    RDKitMol,
    RDLogger,
    rdDepictor,
    rdFingerprintGenerator,
    rdMolDescriptors,
    rdMolDraw2D,
)
from ml_core.schemas.molecules import (
    ConformalInterval,
    EsolOODStatus,
    MoleculeDescriptors,
    MoleculeValidateRequest,
    MoleculeValidateResponse,
)

if TYPE_CHECKING:
    from ml_core.molecules.solubility_model import EsolSolubilityPredictor

# Silence noisy RDKit stderr warnings during invalid-SMILES parsing in production/tests.
RDLogger.DisableLog("rdApp.error")

logger = logging.getLogger(__name__)

_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>\s*", flags=re.IGNORECASE)
_RDKIT_XMLNS_RE = re.compile(r"\s+xmlns:rdkit=['\"][^'\"]*['\"]")
_XLINK_XMLNS_RE = re.compile(r"\s+xmlns:xlink=['\"][^'\"]*['\"]")


@lru_cache(maxsize=1)
def _load_sascorer_module() -> Any | None:
    """Lazily load RDKit Contrib Ertl SA_Score module from local installation."""
    contrib_dir = getattr(RDConfig, "RDContribDir", "")
    if not contrib_dir:
        return None
    sa_path = os.path.join(contrib_dir, "SA_Score", "sascorer.py")
    if not os.path.isfile(sa_path):
        return None
    spec = importlib.util.spec_from_file_location("_formsynth_rdkit_sascorer", sa_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _get_pains_catalog() -> Any:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


@lru_cache(maxsize=1)
def _get_brenk_catalog() -> Any:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


@lru_cache(maxsize=8)
def _get_morgan_generator(radius: int = 2, n_bits: int = 2048) -> Any:
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def parse_and_canonicalize(smiles: str) -> tuple[RDKitMol, str, str]:
    """Parse SMILES via RDKit and return ``(mol, canonical_smiles, inchikey)``.

    Raises ``ValueError`` for blank or chemically invalid SMILES.
    """
    cleaned = smiles.strip()
    if not cleaned:
        raise ValueError("SMILES string must not be empty.")

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    canonical_smiles = str(Chem.MolToSmiles(mol, canonical=True))
    inchikey = str(Chem.MolToInchiKey(mol))
    if not canonical_smiles or not inchikey:
        raise ValueError(f"Failed to canonicalize SMILES or generate InChIKey for {smiles!r}")
    return mol, canonical_smiles, inchikey


def compute_sa_score(mol: RDKitMol) -> float:
    """Compute Ertl Synthetic Accessibility Score in ``[1.0, 10.0]`` (lower is easier)."""
    sascorer = _load_sascorer_module()
    if sascorer is not None:
        try:
            raw = float(sascorer.calculateScore(mol))
            if math.isfinite(raw):
                return float(min(10.0, max(1.0, raw)))
        except Exception as exc:
            logger.warning(
                "RDKit Contrib sascorer failed; falling back to heuristic SA_Score: %s",
                exc,
            )

    # Deterministic complexity fallback if Contrib SA_Score is unavailable.
    n_heavy = max(1, int(mol.GetNumHeavyAtoms()))
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_bridge = int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    n_spiro = int(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    approx = (
        1.5
        + 0.04 * n_heavy
        + 0.45 * n_chiral
        + 0.25 * n_rings
        + 0.7 * n_bridge
        + 0.6 * n_spiro
    )
    return float(min(10.0, max(1.0, approx)))


def compute_descriptors(mol: RDKitMol) -> MoleculeDescriptors:
    """Compute RDKit physicochemical descriptors, QED, and Ertl SA_Score."""
    mw = round(float(Descriptors.MolWt(mol)), 4)
    logp = round(float(Crippen.MolLogP(mol)), 4)
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 4)
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rotatable_bonds = int(Lipinski.NumRotatableBonds(mol))
    qed = round(float(QED.qed(mol)), 4)
    sa_score = round(compute_sa_score(mol), 4)
    return MoleculeDescriptors(
        mw=mw,
        logp=logp,
        tpsa=tpsa,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rotatable_bonds,
        qed=qed,
        sa_score=sa_score,
    )


def compute_ml_descriptor_vector(mol: RDKitMol) -> NDArray[np.float64]:
    """Compute 12-dim RDKit physicochemical feature vector for QSAR/ESOL modeling."""
    return np.array(
        [
            float(Descriptors.MolWt(mol)),
            float(Crippen.MolLogP(mol)),
            float(rdMolDescriptors.CalcTPSA(mol)),
            float(Lipinski.NumHDonors(mol)),
            float(Lipinski.NumHAcceptors(mol)),
            float(Lipinski.NumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(Descriptors.HeavyAtomCount(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(Descriptors.MolMR(mol)),
            float(Descriptors.LabuteASA(mol)),
        ],
        dtype=np.float64,
    )


def screen_structural_alerts(mol: RDKitMol) -> tuple[list[str], list[str]]:
    """Screen a molecule against RDKit PAINS and Brenk structural alert catalogs."""
    pains_cat = _get_pains_catalog()
    brenk_cat = _get_brenk_catalog()

    pains_alerts = sorted(
        {str(entry.GetDescription()) for entry in pains_cat.GetMatches(mol)}
    )
    brenk_alerts = sorted(
        {str(entry.GetDescription()) for entry in brenk_cat.GetMatches(mol)}
    )
    return pains_alerts, brenk_alerts


def compute_morgan_fingerprint(
    mol: RDKitMol,
    radius: int = 2,
    n_bits: int = 2048,
) -> Any:
    """Compute RDKit ECFP (Morgan) bit-vector fingerprint."""
    generator = _get_morgan_generator(radius=radius, n_bits=n_bits)
    return generator.GetFingerprint(mol)


def compute_morgan_numpy(
    mol: RDKitMol,
    radius: int = 2,
    n_bits: int = 512,
) -> NDArray[np.float64]:
    """Compute RDKit Morgan fingerprint directly as a 1D float64 NumPy vector."""
    generator = _get_morgan_generator(radius=radius, n_bits=n_bits)
    arr = np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=np.float64)
    return arr


def compute_tanimoto(
    mol_a: RDKitMol,
    mol_b: RDKitMol,
    *,
    radius: int = 2,
    n_bits: int = 2048,
) -> float:
    """Compute ECFP4 Tanimoto similarity in ``[0.0, 1.0]`` between two RDKit molecules."""
    fp_a = compute_morgan_fingerprint(mol_a, radius=radius, n_bits=n_bits)
    fp_b = compute_morgan_fingerprint(mol_b, radius=radius, n_bits=n_bits)
    sim = float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
    return float(min(1.0, max(0.0, sim)))


def render_molecule_svg(mol: RDKitMol, width: int = 320, height: int = 220) -> str:
    """Render an air-gapped 2D molecular structure SVG using local RDKit ``MolDraw2DSVG``."""
    draw_mol = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(draw_mol)
    try:
        draw_mol = rdMolDraw2D.PrepareMolForDrawing(draw_mol, kekulize=True)
    except Exception:
        draw_mol = rdMolDraw2D.PrepareMolForDrawing(draw_mol, kekulize=False)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    drawer.DrawMolecule(draw_mol)
    drawer.FinishDrawing()

    svg = str(drawer.GetDrawingText())
    svg = _XML_DECL_RE.sub("", svg).strip()
    if "rdkit:" not in svg:
        svg = _RDKIT_XMLNS_RE.sub("", svg)
    if "xlink:" not in svg:
        svg = _XLINK_XMLNS_RE.sub("", svg)
    return svg


def validate_molecule(
    request: MoleculeValidateRequest,
    *,
    predictor: EsolSolubilityPredictor | None = None,
) -> MoleculeValidateResponse:
    """Validate SMILES, compute descriptors, structural alerts, SVG, novelty, and logS interval."""
    try:
        mol, canonical_smiles, inchikey = parse_and_canonicalize(request.smiles)
    except ValueError as exc:
        return MoleculeValidateResponse(
            valid=False,
            error_message=str(exc),
            raw_smiles=request.smiles,
        )

    descriptors = compute_descriptors(mol)
    pains_alerts, brenk_alerts = screen_structural_alerts(mol)
    svg_markup = render_molecule_svg(mol)

    tanimoto_to_ref: float | None = None
    if request.reference_smiles is not None and request.reference_smiles.strip():
        try:
            ref_mol, _, _ = parse_and_canonicalize(request.reference_smiles)
        except ValueError as exc:
            return MoleculeValidateResponse(
                valid=False,
                error_message=f"Invalid reference_smiles: {exc}",
                raw_smiles=request.smiles,
            )
        tanimoto_to_ref = round(compute_tanimoto(mol, ref_mol), 4)

    max_tanimoto_excluded: float | None = None
    if request.excluded_smiles:
        sims: list[float] = []
        for ex_smi in request.excluded_smiles:
            ex_mol = Chem.MolFromSmiles(ex_smi)
            if ex_mol is not None:
                sims.append(compute_tanimoto(mol, ex_mol))
        if sims:
            max_tanimoto_excluded = round(max(sims), 4)

    predicted_properties: dict[str, ConformalInterval] = {}
    max_tanimoto_esol: float | None = None
    esol_ood_status: EsolOODStatus | None = None
    if request.predict_properties:
        active_predictor = predictor
        if active_predictor is None:
            from ml_core.molecules.solubility_model import get_esol_predictor  # noqa: PLC0415

            active_predictor = get_esol_predictor(alpha=request.alpha)
        predicted_properties["logS"] = active_predictor.predict_interval(
            mol,
            alpha=request.alpha,
        )
        max_tanimoto_esol, esol_ood_status = active_predictor.score_ood(mol)

    return MoleculeValidateResponse(
        valid=True,
        error_message=None,
        raw_smiles=request.smiles,
        canonical_smiles=canonical_smiles,
        inchikey=inchikey,
        svg_markup=svg_markup,
        descriptors=descriptors,
        pains_alerts=pains_alerts,
        brenk_alerts=brenk_alerts,
        tanimoto_to_reference=tanimoto_to_ref,
        max_tanimoto_excluded=max_tanimoto_excluded,
        max_tanimoto_esol=max_tanimoto_esol,
        esol_ood_status=esol_ood_status,
        predicted_properties=predicted_properties,
    )
