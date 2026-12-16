"""FormSynth Molecular Design Engine (Core 2): cheminformatics, ESOL, retrosynthesis, generation."""

from ml_core.molecules.cheminformatics import (
    compute_descriptors,
    compute_ml_descriptor_vector,
    compute_morgan_fingerprint,
    compute_morgan_numpy,
    compute_sa_score,
    compute_tanimoto,
    parse_and_canonicalize,
    render_molecule_svg,
    screen_structural_alerts,
    validate_molecule,
)
from ml_core.molecules.custom_qsar import (
    CustomMolecularQsarPredictor,
    list_project_custom_qsar_models,
    predict_project_custom_qsar,
    resolve_custom_qsar_dir,
)
from ml_core.molecules.generator import (
    DEFAULT_CPU_MOLECULE_MODEL_VERSION,
    DEFAULT_GPU_MOLECULE_MODEL_VERSION,
    generate_molecular_candidates,
    is_reinvent_available,
)
from ml_core.molecules.retrosynthesis import (
    DEFAULT_STOCK_CSV_PATH,
    BuildingBlockRecord,
    BuildingBlockStock,
    estimate_precursor_cost_rub_per_kg,
    get_building_block_stock,
    is_aizynthfinder_available,
    solve_retrosynthesis,
)
from ml_core.molecules.solubility_model import (
    DEFAULT_ESOL_CSV_PATH,
    EsolSolubilityPredictor,
    classify_esol_ood_status,
    get_esol_predictor,
    is_chemprop_available,
    resolve_esol_cache_dir,
)

__all__ = [
    "DEFAULT_CPU_MOLECULE_MODEL_VERSION",
    "DEFAULT_ESOL_CSV_PATH",
    "DEFAULT_GPU_MOLECULE_MODEL_VERSION",
    "DEFAULT_STOCK_CSV_PATH",
    "BuildingBlockRecord",
    "BuildingBlockStock",
    "CustomMolecularQsarPredictor",
    "EsolSolubilityPredictor",
    "classify_esol_ood_status",
    "compute_descriptors",
    "compute_ml_descriptor_vector",
    "compute_morgan_fingerprint",
    "compute_morgan_numpy",
    "compute_sa_score",
    "compute_tanimoto",
    "estimate_precursor_cost_rub_per_kg",
    "generate_molecular_candidates",
    "get_building_block_stock",
    "get_esol_predictor",
    "is_aizynthfinder_available",
    "is_chemprop_available",
    "is_reinvent_available",
    "list_project_custom_qsar_models",
    "parse_and_canonicalize",
    "predict_project_custom_qsar",
    "render_molecule_svg",
    "resolve_custom_qsar_dir",
    "resolve_esol_cache_dir",
    "screen_structural_alerts",
    "solve_retrosynthesis",
    "validate_molecule",
]
