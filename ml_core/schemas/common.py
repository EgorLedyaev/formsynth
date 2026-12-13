"""Common enums and shared transport schemas for FormSynth ML core."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class OODStatus(StrEnum):
    """Applicability-domain status for a candidate formulation."""

    IN_DOMAIN = "IN_DOMAIN"
    BORDERLINE = "BORDERLINE"
    OOD_HIGH_RISK = "OOD_HIGH_RISK"


class OptimizationDirection(StrEnum):
    """Optimization direction for a target formulation property."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    TARGET_RANGE = "target_range"


class SplitMode(StrEnum):
    """Supported validation split modes for blind retrotesting."""

    TIME_SPLIT = "time_split"
    KFOLD = "kfold"


class GoalComplianceStatus(StrEnum):
    """Compliance assessment against GOST/TU target specification."""

    PASS = "PASS"
    RISK = "RISK"


class CensoredOperator(StrEnum):
    """Comparison operator for left/right-censored laboratory measurements."""

    LT = "lt"
    GT = "gt"


class ComputeBackendType(StrEnum):
    """Supported hybrid compute execution backends."""

    LOCAL_CPU = "local_cpu"
    COLAB_REMOTE = "colab_remote"
    COLAB_API = "colab_api"
    GPU_WORKER = "gpu_worker"


class WorkerHealthResponse(BaseModel):
    """Health and hardware capability report from a compute backend."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(min_length=1)
    backend: ComputeBackendType
    device: str = Field(min_length=1)
    gpu_name: str | None = None
    vram_gb: float | None = Field(default=None, ge=0.0)
