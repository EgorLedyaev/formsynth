"""Typed exceptions for FormSynth ComputeBackend contracts."""

from __future__ import annotations


class ComputeBackendError(RuntimeError):
    """Base exception raised by any FormSynth compute backend."""


class ComputeBackendUnavailableError(ComputeBackendError):
    """Raised when a configured compute backend or GPU runtime is not available."""


class ColabWorkerError(ComputeBackendError):
    """Raised when communication with the remote Google Colab GPU worker fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UnsupportedBackendOperationError(ComputeBackendError):
    """Raised when a backend does not support an operation (e.g., future roadmap stage)."""

    def __init__(
        self,
        message: str,
        *,
        operation: str,
        backend: str,
        planned_stage: str | None = None,
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.backend = backend
        self.planned_stage = planned_stage
