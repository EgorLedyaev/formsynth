"""Standalone FastAPI GPU worker for Google Colab (COMPUTE_BACKEND=colab_remote).

Implements the HTTP contract defined in ``colab/README_colab_worker.md``:
- ``GET /health``
- ``POST /v1/formulation/retrotest``
- ``POST /v1/formulation/optimize``
- ``POST /v1/molecules/generate``

All requests require ``Authorization: Bearer <COLAB_WORKER_TOKEN>``, where
``COLAB_WORKER_TOKEN`` is provided exclusively via environment variables.
"""

from __future__ import annotations

import importlib.util
import os
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ml_core.compute.local_cpu import LocalCPUBackend
from ml_core.contracts.errors import (
    ComputeBackendError,
    ComputeBackendUnavailableError,
    UnsupportedBackendOperationError,
)
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

COLAB_GPU_MODEL_VERSION = "colab-tabpfn-catboost-mapie-v1"
COLAB_CPU_MODEL_VERSION = "colab-cpu-catboost-et-hgb-mapie-v1"

_bearer_scheme = HTTPBearer(auto_error=False)
_cpu_fallback = LocalCPUBackend()


def verify_bearer_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> None:
    """Validate Authorization Bearer token against ``COLAB_WORKER_TOKEN`` env var."""
    expected_token = os.getenv("COLAB_WORKER_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="COLAB_WORKER_TOKEN is not configured on this worker.",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not secrets.compare_digest(credentials.credentials, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _detect_runtime_device() -> tuple[str, str | None, float | None]:
    """Detect Colab CUDA GPU lazily without importing torch.cuda at module import time."""
    if importlib.util.find_spec("torch") is None:
        return "cpu", None, None

    import torch

    if not torch.cuda.is_available():
        return "cpu", None, None

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(float(props.total_memory) / (1024.0**3), 2)
    return "cuda", str(props.name), vram_gb


def _resolve_retrotest_runtime() -> tuple[bool, str, str]:
    """Resolve Stage 2 retrotest runtime lazily without top-level torch/tabpfn imports.

    Returns ``(use_tabpfn, device, model_version)``:
    - Uses ``TabPFN v2 + CatBoost + MAPIE v1`` on CUDA when both CUDA and ``tabpfn`` exist.
    - Falls back cleanly to the CPU surrogate ensemble otherwise (e.g. local unit tests).
    """
    device, _, _ = _detect_runtime_device()
    has_tabpfn = importlib.util.find_spec("tabpfn") is not None
    if device == "cuda" and has_tabpfn:
        return True, "cuda", COLAB_GPU_MODEL_VERSION
    return False, "cpu", COLAB_CPU_MODEL_VERSION


app = FastAPI(
    title="FormSynth Colab GPU Worker",
    version="0.2.0",
    description=(
        "Thin authenticated GPU compute worker for FormSynth Stage 2 Formulation Engine "
        "(TabPFN v2 + CatBoost + MAPIE v1 + LedoitWolfKnnOODDetector)."
    ),
)


@app.get(
    "/health",
    response_model=WorkerHealthResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def health() -> WorkerHealthResponse:
    """Report worker readiness and attached GPU/CPU device metadata."""
    device, gpu_name, vram_gb = _detect_runtime_device()
    return WorkerHealthResponse(
        status="ok",
        backend=ComputeBackendType.COLAB_REMOTE,
        device=device,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
    )


@app.post(
    "/v1/formulation/retrotest",
    response_model=RetrotestResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def run_retrotest(request: RetrotestRequest) -> RetrotestResponse:
    """Execute blind retrotest on numeric matrix X and target dictionary y."""
    use_tabpfn, device, model_version = _resolve_retrotest_runtime()
    try:
        return run_blind_retrotest(
            request,
            use_tabpfn=use_tabpfn,
            device=device,
            model_version=model_version,
        )
    except ComputeBackendUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ComputeBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@app.post(
    "/v1/formulation/optimize",
    response_model=OptimizeResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def run_optimize(request: OptimizeRequest) -> OptimizeResponse:
    """Execute multi-objective Pareto formulation optimization (Stage 3)."""
    try:
        return _cpu_fallback.run_optimize(request)
    except UnsupportedBackendOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=str(exc),
        ) from exc
    except ComputeBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@app.post(
    "/v1/molecules/generate",
    response_model=MoleculeGenerateResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def run_molecules_generate(request: MoleculeGenerateRequest) -> MoleculeGenerateResponse:
    """Execute molecular analog / de novo generation with retrosynthesis checks (Stage 4)."""
    try:
        return _cpu_fallback.run_molecules_generate(request)
    except UnsupportedBackendOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=str(exc),
        ) from exc
    except ComputeBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


def main() -> None:
    """Launch the Colab worker via uvicorn using environment host/port settings."""
    import uvicorn

    host = os.getenv("COLAB_WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("COLAB_WORKER_PORT", "8080"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
