"""Factory for selecting and instantiating the configured ComputeBackend."""

from __future__ import annotations

import os

from ml_core.compute.colab_api import ColabApiComputeBackend, ColabRuntimeSpec
from ml_core.compute.colab_remote import ColabRemoteBackend
from ml_core.compute.gpu_worker import GPUWorkerBackend
from ml_core.compute.local_cpu import LocalCPUBackend
from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import ComputeBackendError
from ml_core.schemas.common import ComputeBackendType

DEFAULT_COMPUTE_BACKEND = ComputeBackendType.LOCAL_CPU
DEFAULT_COLAB_TIMEOUT_SECONDS = 180.0


def get_compute_backend(
    backend_type: str | ComputeBackendType | None = None,
    *,
    colab_worker_url: str | None = None,
    colab_worker_token: str | None = None,
    colab_timeout_seconds: float | None = None,
    colab_gpu_accelerator: str = "T4",
) -> ComputeBackend:
    """Instantiate a ComputeBackend from explicit arguments or environment variables.

    Environment variables read when arguments are omitted:
    - ``COMPUTE_BACKEND`` (default: ``local_cpu``; supports ``local_cpu``,
      ``colab_remote``, ``colab_api``, ``gpu_worker``)
    - ``COLAB_WORKER_URL``
    - ``COLAB_WORKER_TOKEN``
    - ``COLAB_TIMEOUT_SECONDS`` (default: ``180``)
    """
    raw_backend = (
        backend_type.value
        if isinstance(backend_type, ComputeBackendType)
        else (backend_type if backend_type is not None else os.getenv("COMPUTE_BACKEND"))
    )
    resolved_str = (raw_backend or DEFAULT_COMPUTE_BACKEND.value).strip().lower()

    if resolved_str == "colab_api":
        return ColabApiComputeBackend(
            spec=ColabRuntimeSpec(
                variant="VARIANT_GPU",
                accelerator=colab_gpu_accelerator,
            )
        )

    try:
        resolved = ComputeBackendType(resolved_str)
    except ValueError as exc:
        valid_values = ", ".join([*(item.value for item in ComputeBackendType), "colab_api"])
        raise ComputeBackendError(
            f"Unsupported COMPUTE_BACKEND '{resolved_str}'. Expected one of: {valid_values}."
        ) from exc

    if resolved == ComputeBackendType.LOCAL_CPU:
        return LocalCPUBackend()

    if resolved == ComputeBackendType.COLAB_REMOTE:
        url = (
            colab_worker_url
            if colab_worker_url is not None
            else os.getenv("COLAB_WORKER_URL", "")
        )
        token = (
            colab_worker_token
            if colab_worker_token is not None
            else os.getenv("COLAB_WORKER_TOKEN", "")
        )
        if colab_timeout_seconds is not None:
            timeout = colab_timeout_seconds
        else:
            raw_timeout = os.getenv("COLAB_TIMEOUT_SECONDS", str(DEFAULT_COLAB_TIMEOUT_SECONDS))
            try:
                timeout = float(raw_timeout)
            except ValueError as exc:
                raise ComputeBackendError(
                    f"Invalid COLAB_TIMEOUT_SECONDS value '{raw_timeout}'; expected float."
                ) from exc

        return ColabRemoteBackend(
            base_url=url,
            token=token,
            timeout_seconds=timeout,
        )

    return GPUWorkerBackend()
