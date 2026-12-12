"""Local CPU ComputeBackend implementation (CatBoost + ExtraTrees + XGB/HGB + MAPIE v1)."""

from __future__ import annotations

from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import UnsupportedBackendOperationError
from ml_core.formulation.optimizer import (
    DEFAULT_CPU_OPT_MODEL_VERSION,
    run_multi_objective_optimization,
)
from ml_core.formulation.retrotest import DEFAULT_CPU_MODEL_VERSION, run_blind_retrotest
from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

LOCAL_CPU_MODEL_VERSION = DEFAULT_CPU_MODEL_VERSION


class LocalCPUBackend(ComputeBackend):
    """Autonomous CPU compute backend for local tests, CI, and offline laptop runs."""

    @property
    def backend_type(self) -> ComputeBackendType:
        return ComputeBackendType.LOCAL_CPU

    def health(self) -> WorkerHealthResponse:
        return WorkerHealthResponse(
            status="ok",
            backend=ComputeBackendType.LOCAL_CPU,
            device="cpu",
            gpu_name=None,
            vram_gb=None,
        )

    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        return run_blind_retrotest(
            request,
            use_tabpfn=False,
            device="cpu",
            model_version=LOCAL_CPU_MODEL_VERSION,
        )

    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        return run_multi_objective_optimization(
            request,
            use_botorch=False,
            use_tabpfn=False,
            device="cpu",
            model_version=DEFAULT_CPU_OPT_MODEL_VERSION,
            allow_cpu_fallback=True,
        )

    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        raise UnsupportedBackendOperationError(
            "Molecular design generation (REINVENT 4 + Chemprop v2 + AiZynthFinder) "
            "is scheduled for Stage 4 and is not yet implemented in LocalCPUBackend.",
            operation="run_molecules_generate",
            backend=self.backend_type.value,
            planned_stage="Stage 4",
        )
