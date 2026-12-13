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
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ml_core.contracts.errors import (
    ComputeBackendError,
    ComputeBackendUnavailableError,
)
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.molecules.generator import (
    DEFAULT_CPU_MOLECULE_MODEL_VERSION,
    DEFAULT_GPU_MOLECULE_MODEL_VERSION,
    generate_molecular_candidates,
)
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
COLAB_OPT_BOTORCH_TABPFN_MODEL_VERSION = "colab-botorch-qnehvi-tabpfn-mapie-v1"
COLAB_OPT_BOTORCH_CATBOOST_MODEL_VERSION = "colab-botorch-qnehvi-catboost-mapie-v1"
COLAB_OPT_CPU_MODEL_VERSION = "colab-cpu-pareto-catboost-mapie-v1"

_bearer_scheme = HTTPBearer(auto_error=False)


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


def _resolve_optimize_runtime() -> tuple[bool, bool, str, str]:
    """Resolve Stage 3 optimization runtime lazily without top-level ML/GPU imports.

    Returns ``(use_botorch, use_tabpfn, device, model_version)``:
    - Uses BoTorch qNEHVI (+ TabPFN v2 when installed) on CUDA if both CUDA and
      ``botorch`` are available.
    - Falls back cleanly to CPU/non-BoTorch Pareto optimization otherwise.
    """
    device, _, _ = _detect_runtime_device()
    has_cuda = device == "cuda"
    has_botorch = importlib.util.find_spec("botorch") is not None
    has_tabpfn = importlib.util.find_spec("tabpfn") is not None
    # Lazy optional BayBE check without importing baybe at module load time.
    _ = importlib.util.find_spec("baybe")

    if has_cuda and has_botorch:
        model_version = (
            COLAB_OPT_BOTORCH_TABPFN_MODEL_VERSION
            if has_tabpfn
            else COLAB_OPT_BOTORCH_CATBOOST_MODEL_VERSION
        )
        return True, has_tabpfn, "cuda", model_version

    return False, has_cuda and has_tabpfn, device, COLAB_OPT_CPU_MODEL_VERSION


def _detect_molecular_packages() -> dict[str, bool]:
    """Detect installed Stage 4 molecular packages lazily without importing them."""
    return {
        "rdkit": importlib.util.find_spec("rdkit") is not None,
        "chemprop": importlib.util.find_spec("chemprop") is not None,
        "reinvent": importlib.util.find_spec("reinvent") is not None,
        "aizynthfinder": importlib.util.find_spec("aizynthfinder") is not None,
    }


def _optional_env_path(env_var: str) -> Path | None:
    """Resolve an optional local checkpoint/config file path from an environment variable."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    return candidate if candidate.is_file() else None


def _resolve_molecules_runtime() -> tuple[bool, str, str]:
    """Resolve Stage 4 molecular design runtime lazily without top-level GPU/ML imports.

    Returns ``(has_cuda, device, model_version)``:
    - Uses ``DEFAULT_GPU_MOLECULE_MODEL_VERSION`` when CUDA and at least one optional GPU
      molecular package (``chemprop``, ``reinvent``, or ``aizynthfinder``) are installed.
    - Uses ``DEFAULT_CPU_MOLECULE_MODEL_VERSION`` otherwise, while passing
      ``use_gpu_models=has_cuda`` into ``generate_molecular_candidates`` so both GPU
      (Colab T4/L4) and CPU (local TestClient) run the real RDKit + ESOL + retrosynthesis stack.
    """
    device, _, _ = _detect_runtime_device()
    has_cuda = device == "cuda"
    mol_packages = _detect_molecular_packages()
    has_gpu_mol_pkg = (
        mol_packages["chemprop"] or mol_packages["reinvent"] or mol_packages["aizynthfinder"]
    )
    if has_cuda and has_gpu_mol_pkg:
        return True, "cuda", DEFAULT_GPU_MOLECULE_MODEL_VERSION
    return has_cuda, device, DEFAULT_CPU_MOLECULE_MODEL_VERSION


app = FastAPI(
    title="FormSynth Colab GPU Worker",
    version="0.4.0",
    description=(
        "Thin authenticated GPU compute worker for FormSynth Stage 2–4 Formulation & Molecular "
        "Design Engine (TabPFN v2 + CatBoost + MAPIE v1 + LedoitWolfKnnOODDetector + "
        "BoTorch qNEHVI Pareto Simplex Optimizer + RDKit / Chemprop v2 / REINVENT 4 / "
        "AiZynthFinder Molecular Design Engine)."
    ),
)


@app.get(
    "/health",
    response_model=WorkerHealthResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def health(response: Response) -> WorkerHealthResponse:
    """Report worker readiness, attached GPU/CPU device, and molecular engine availability."""
    device, gpu_name, vram_gb = _detect_runtime_device()
    mol_packages = _detect_molecular_packages()
    response.headers["X-FormSynth-Molecular-Engines"] = ",".join(
        f"{name}={'1' if installed else '0'}" for name, installed in mol_packages.items()
    )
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
    use_botorch, use_tabpfn, device, model_version = _resolve_optimize_runtime()
    try:
        return run_multi_objective_optimization(
            request,
            use_botorch=use_botorch,
            use_tabpfn=use_tabpfn,
            device=device,
            model_version=model_version,
            allow_cpu_fallback=True,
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
    "/v1/molecules/generate",
    response_model=MoleculeGenerateResponse,
    dependencies=[Depends(verify_bearer_token)],
)
def run_molecules_generate(request: MoleculeGenerateRequest) -> MoleculeGenerateResponse:
    """Execute molecular analog / de novo generation with retrosynthesis checks (Stage 4)."""
    has_cuda, _device, model_version = _resolve_molecules_runtime()
    try:
        return generate_molecular_candidates(
            request,
            use_gpu_models=has_cuda,
            model_version=model_version,
            reinvent_prior_path=_optional_env_path("FORMSYNTH_REINVENT_PRIOR_PATH"),
            chemprop_checkpoint_path=_optional_env_path("FORMSYNTH_CHEMPROP_CHECKPOINT_PATH"),
            aizynth_config_path=_optional_env_path("FORMSYNTH_AIZYNTH_CONFIG_PATH"),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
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


def main() -> None:
    """Launch the Colab worker via uvicorn using environment host/port settings."""
    import uvicorn

    host = os.getenv("COLAB_WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("COLAB_WORKER_PORT", "8080"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
