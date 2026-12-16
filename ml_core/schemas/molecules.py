"""Molecular Design Engine (Core 2) schemas for Stage 4 validation, generation, retrosynthesis."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml_core.schemas.formulation import PropertyPredictionInterval as ConformalInterval


class EsolOODStatus(StrEnum):
    """Tanimoto applicability-domain status relative to the ESOL training set."""

    IN_DOMAIN = "IN_DOMAIN"
    BORDERLINE = "BORDERLINE"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


class CustomQsarModelMetadata(BaseModel):
    """Metadata and 5-fold GroupKFold CV summary for a project-specific custom CSV QSAR model."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    property_name: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    smiles_column: str = Field(min_length=1)
    unit: str | None = None
    alpha: float = Field(default=0.10, gt=0.0, lt=0.5)
    n_samples: int = Field(ge=1)
    n_unique_inchikeys: int = Field(ge=1)
    cv_r2: float
    cv_mae: float = Field(ge=0.0)
    cv_rmse: float = Field(ge=0.0)
    cv_picp: float = Field(ge=0.0, le=1.0)
    created_at: str = Field(min_length=1)


class CustomQsarPrediction(BaseModel):
    """Single custom QSAR prediction with MAPIE conformal interval and Tanimoto OOD status."""

    model_config = ConfigDict(extra="forbid")

    property_name: str = Field(min_length=1)
    unit: str | None = None
    interval: ConformalInterval
    max_tanimoto: float = Field(ge=0.0, le=1.0)
    ood_status: EsolOODStatus


class MoleculeDescriptors(BaseModel):
    """RDKit physicochemical descriptors and synthetic accessibility score."""

    model_config = ConfigDict(extra="forbid")

    mw: float
    logp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    qed: float
    sa_score: float


class RetrosynthesisNode(BaseModel):
    """Recursive node in a retrosynthesis disconnection tree."""

    model_config = ConfigDict(extra="forbid")

    smiles: str
    inchikey: str
    in_stock: bool
    building_block_name: str | None = None
    reaction_name: str | None = None
    depth: int = 0
    children: list[RetrosynthesisNode] = Field(default_factory=list)


class MoleculeValidateRequest(BaseModel):
    """Request contract for SMILES canonicalization, alert screening, and ADMET prediction."""

    model_config = ConfigDict(extra="forbid")

    smiles: str = Field(min_length=1)
    reference_smiles: str | None = None
    excluded_smiles: list[str] = Field(default_factory=list)
    predict_properties: bool = True
    alpha: float = Field(default=0.10, gt=0.0, lt=0.5)

    @field_validator("excluded_smiles")
    @classmethod
    def _clean_excluded_smiles(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]


class MoleculeValidateResponse(BaseModel):
    """Response contract for single-molecule validation, descriptors, alerts, SVG, and logS."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    error_message: str | None = None
    raw_smiles: str
    canonical_smiles: str | None = None
    inchikey: str | None = None
    svg_markup: str | None = None
    descriptors: MoleculeDescriptors | None = None
    pains_alerts: list[str] = Field(default_factory=list)
    brenk_alerts: list[str] = Field(default_factory=list)
    tanimoto_to_reference: float | None = None
    max_tanimoto_excluded: float | None = None
    max_tanimoto_esol: float | None = Field(default=None, ge=0.0, le=1.0)
    esol_ood_status: EsolOODStatus | None = None
    predicted_properties: dict[str, ConformalInterval] = Field(default_factory=dict)
    custom_qsar_predictions: dict[str, CustomQsarPrediction] = Field(default_factory=dict)


class MoleculeGenerateRequest(BaseModel):
    """Request contract for de novo / analog molecular generation."""

    model_config = ConfigDict(extra="forbid")

    seed_smiles: list[str] = Field(min_length=1)
    n_candidates: int = Field(default=10, ge=1, le=200)
    target_constraints: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    excluded_smiles: list[str] = Field(default_factory=list)
    apply_pains_filter: bool = True
    apply_brenk_filter: bool = False
    min_tanimoto: float = Field(default=0.20, ge=0.0, le=1.0)
    max_tanimoto: float = Field(default=0.90, ge=0.0, le=1.0)
    novelty_tanimoto_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    max_sa_score: float = Field(default=6.0, ge=1.0, le=10.0)
    alpha: float = Field(default=0.10, gt=0.0, lt=0.5)
    random_seed: int = 42

    @field_validator("seed_smiles")
    @classmethod
    def _validate_seed_smiles(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for smiles in value:
            stripped = smiles.strip()
            if not stripped:
                raise ValueError("seed_smiles must not contain empty strings.")
            cleaned.append(stripped)
        return cleaned

    @field_validator("excluded_smiles")
    @classmethod
    def _clean_excluded_smiles(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]

    @field_validator("target_constraints")
    @classmethod
    def _validate_target_constraints(
        cls,
        value: dict[str, tuple[float | None, float | None]],
    ) -> dict[str, tuple[float | None, float | None]]:
        for prop_name, (low, high) in value.items():
            if not prop_name.strip():
                raise ValueError("target_constraints property names must not be empty.")
            if low is not None and high is not None and low > high:
                raise ValueError(
                    f"target_constraints['{prop_name}'] lower bound ({low}) "
                    f"must be <= upper bound ({high})."
                )
        return value

    @model_validator(mode="after")
    def _validate_tanimoto_window(self) -> MoleculeGenerateRequest:
        if self.min_tanimoto > self.max_tanimoto:
            raise ValueError(
                f"min_tanimoto ({self.min_tanimoto}) must be <= max_tanimoto ({self.max_tanimoto})."
            )
        return self


class MoleculeCandidate(BaseModel):
    """Canonicalized, retrosynthesis-checked molecular candidate."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=1, ge=1)
    candidate_code: str = Field(default="MOL-001", min_length=1)
    canonical_smiles: str = Field(min_length=1)
    inchikey: str = Field(min_length=1)
    svg_markup: str = ""
    descriptors: MoleculeDescriptors | None = None
    is_solved: bool
    synthesis_steps: int | None = Field(default=None, ge=0)
    precursors: list[str] = Field(default_factory=list)
    precursor_cost_rub_per_kg: float | None = Field(default=None, ge=0.0)
    route_tree: RetrosynthesisNode | None = None
    predicted_properties: dict[str, float] = Field(default_factory=dict)
    predicted_intervals: dict[str, ConformalInterval] = Field(default_factory=dict)
    pains_alerts: list[str] = Field(default_factory=list)
    brenk_alerts: list[str] = Field(default_factory=list)
    tanimoto_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tanimoto_excluded: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tanimoto_esol: float | None = Field(default=None, ge=0.0, le=1.0)
    esol_ood_status: EsolOODStatus | None = None
    custom_qsar_predictions: dict[str, CustomQsarPrediction] = Field(default_factory=dict)
    novelty_passed: bool = True
    composite_score: float = 0.0


class MoleculeGenerateResponse(BaseModel):
    """Output payload of Molecular Design Engine generation run."""

    model_config = ConfigDict(extra="forbid")

    model_version: str = Field(min_length=1)
    actual_engine: str = Field(default="rdkit_brics_esol_catboost_cpu", min_length=1)
    esol_cv_r2: float | None = None
    warnings: list[str] = Field(default_factory=list)
    candidates: list[MoleculeCandidate]


RetrosynthesisNode.model_rebuild()

__all__ = [
    "ConformalInterval",
    "CustomQsarModelMetadata",
    "CustomQsarPrediction",
    "EsolOODStatus",
    "MoleculeCandidate",
    "MoleculeDescriptors",
    "MoleculeGenerateRequest",
    "MoleculeGenerateResponse",
    "MoleculeValidateRequest",
    "MoleculeValidateResponse",
    "RetrosynthesisNode",
]
