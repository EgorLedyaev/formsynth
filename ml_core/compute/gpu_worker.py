"""On-premise / dedicated GPU worker adapter (COMPUTE_BACKEND=gpu_worker).

CRITICAL INVARIANT (docs/03_domain_invariants.md Section 4.1):
This module MUST NEVER import ``torch`` or ``torch.cuda`` at import time.
"""

from __future__ import annotations

import importlib.util

from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import ComputeBackendUnavailableError
from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

GPU_WORKER_MODEL_VERSION = "gpu-tabpfn-catboost-mapie-v1"
GPU_WORKER_OPT_MODEL_VERSION = "gpu-tabpfn-botorch-qnehvi-mapie-v1"
GPU_WORKER_MOLECULES_MODEL_VERSION = "local-cpu-rdkit-brics-esol-catboost-mapie-v1"


def _has_torch_package() -> bool:
    """Check whether PyTorch is installed without importing torch or torch.cuda."""
    return importlib.util.find_spec("torch") is not None


class GPUWorkerBackend(ComputeBackend):
    """Adapter for isolated on-premise GPU worker queue (``gpu_compute``).

    On CPU-only machines without a configured CUDA runtime, methods raise
    ``ComputeBackendUnavailableError`` rather than returning fabricated results.
    """

    def __init__(self, *, queue_name: str = "gpu_compute") -> None:
        self._queue_name = queue_name

    @property
    def backend_type(self) -> ComputeBackendType:
        return ComputeBackendType.GPU_WORKER

    @property
    def queue_name(self) -> str:
        return self._queue_name

    def _require_gpu_runtime(self) -> tuple[str, float]:
        """Verify local CUDA GPU availability lazily (only inside runtime execution)."""
        if not _has_torch_package():
            raise ComputeBackendUnavailableError(
                "Local GPU runtime is unavailable (PyTorch/CUDA not installed). "
                "Use COMPUTE_BACKEND=local_cpu or COMPUTE_BACKEND=colab_remote on CPU hosts."
            )

        # Lazy import strictly inside GPU worker runtime path (never at module import time).
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise ComputeBackendUnavailableError(
                "PyTorch is installed, but no CUDA GPU device is available for gpu_worker."
            )

        props = torch.cuda.get_device_properties(0)
        vram_gb = round(float(props.total_memory) / (1024.0**3), 2)
        return str(props.name), vram_gb

    def health(self) -> WorkerHealthResponse:
        gpu_name, vram_gb = self._require_gpu_runtime()
        return WorkerHealthResponse(
            status="ok",
            backend=ComputeBackendType.GPU_WORKER,
            device="cuda",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
        )

    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        self._require_gpu_runtime()
        # Lazy import inside GPU runtime execution path to preserve zero-torch import invariant.
        from ml_core.formulation.retrotest import run_blind_retrotest  # noqa: PLC0415

        return run_blind_retrotest(
            request,
            use_tabpfn=True,
            device="cuda",
            model_version=GPU_WORKER_MODEL_VERSION,
        )

    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        self._require_gpu_runtime()
        # Lazy import inside GPU runtime execution path to preserve zero-torch import invariant.
        from ml_core.formulation.optimizer import run_multi_objective_optimization  # noqa: PLC0415

        return run_multi_objective_optimization(
            request,
            use_botorch=True,
            use_tabpfn=True,
            device="cuda",
            model_version=GPU_WORKER_OPT_MODEL_VERSION,
            allow_cpu_fallback=True,
        )

    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        self._require_gpu_runtime()
        # Lazy import inside GPU runtime execution path to preserve zero-torch import invariant.
        from ml_core.molecules.generator import (  # noqa: PLC0415
            DEFAULT_CPU_MOLECULE_MODEL_VERSION,
            generate_molecular_candidates,
        )

        return generate_molecular_candidates(
            request,
            use_gpu_models=True,
            model_version=DEFAULT_CPU_MOLECULE_MODEL_VERSION,
        )
