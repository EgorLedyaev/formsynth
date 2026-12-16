"""FormSynth Formulation Engine (Core 1): ensemble, MAPIE v1, OOD, retrotest, optimizer."""

from ml_core.formulation.conformal import MapieConformalPredictor
from ml_core.formulation.constraints import (
    enumerate_feasible_active_subsets,
    resolve_process_param_bounds,
    sample_feasible_formulations,
    sample_process_params,
    validate_candidate_constraints,
)
from ml_core.formulation.descriptors import (
    augment_feature_matrix_with_descriptors,
    compute_mixture_descriptor_matrix,
    resolve_eligible_mixture_properties,
)
from ml_core.formulation.doe import generate_cold_start_doe
from ml_core.formulation.ensemble import FormulationEnsembleRegressor, build_formulation_pipeline
from ml_core.formulation.ood import LedoitWolfKnnOODDetector
from ml_core.formulation.optimizer import (
    DEFAULT_CPU_OPT_MODEL_VERSION,
    DEFAULT_GPU_OPT_MODEL_VERSION,
    build_pareto_points,
    run_multi_objective_optimization,
)
from ml_core.formulation.physics import (
    clip_non_negative_predictions,
    is_non_negative_physical_property,
)
from ml_core.formulation.retrotest import (
    DEFAULT_CPU_MODEL_VERSION,
    DEFAULT_GPU_MODEL_VERSION,
    compute_formulation_groups,
    run_blind_retrotest,
)

__all__ = [
    "DEFAULT_CPU_MODEL_VERSION",
    "DEFAULT_CPU_OPT_MODEL_VERSION",
    "DEFAULT_GPU_MODEL_VERSION",
    "DEFAULT_GPU_OPT_MODEL_VERSION",
    "FormulationEnsembleRegressor",
    "LedoitWolfKnnOODDetector",
    "MapieConformalPredictor",
    "augment_feature_matrix_with_descriptors",
    "build_formulation_pipeline",
    "build_pareto_points",
    "clip_non_negative_predictions",
    "compute_formulation_groups",
    "compute_mixture_descriptor_matrix",
    "enumerate_feasible_active_subsets",
    "generate_cold_start_doe",
    "is_non_negative_physical_property",
    "resolve_eligible_mixture_properties",
    "resolve_process_param_bounds",
    "run_blind_retrotest",
    "run_multi_objective_optimization",
    "sample_feasible_formulations",
    "sample_process_params",
    "validate_candidate_constraints",
]
