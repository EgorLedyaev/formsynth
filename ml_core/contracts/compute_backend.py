"""Abstract ComputeBackend interface unifying local_cpu, colab_remote, and gpu_worker."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse


class ComputeBackend(ABC):
    """Unified execution contract for heavy ML workloads in FormSynth."""

    @property
    @abstractmethod
    def backend_type(self) -> ComputeBackendType:
        """Return the concrete backend identifier."""

    @abstractmethod
    def health(self) -> WorkerHealthResponse:
        """Return backend health and hardware capabilities."""

    @abstractmethod
    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        """Execute blind retrotesting (k-fold or time-split) without data leakage."""

    @abstractmethod
    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        """Execute multi-objective Pareto formulation optimization."""

    @abstractmethod
    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        """Execute molecular analog / de novo generation with retrosynthesis checks."""
