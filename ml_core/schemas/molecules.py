"""Molecular Design Engine (Core 2) schemas for Stage 4 generation and retrosynthesis."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MoleculeGenerateRequest(BaseModel):
    """Request contract for de novo / analog molecular generation."""

    model_config = ConfigDict(extra="forbid")

    seed_smiles: list[str] = Field(min_length=1)
    n_candidates: int = Field(default=10, ge=1, le=200)
    target_constraints: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)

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


class MoleculeCandidate(BaseModel):
    """Canonicalized, retrosynthesis-checked molecular candidate."""

    model_config = ConfigDict(extra="forbid")

    canonical_smiles: str = Field(min_length=1)
    inchikey: str = Field(min_length=1)
    is_solved: bool
    synthesis_steps: int | None = Field(default=None, ge=0)
    precursors: list[str] = Field(default_factory=list)
    predicted_properties: dict[str, float] = Field(default_factory=dict)
    tanimoto_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class MoleculeGenerateResponse(BaseModel):
    """Output payload of Molecular Design Engine generation run."""

    model_config = ConfigDict(extra="forbid")

    model_version: str = Field(min_length=1)
    candidates: list[MoleculeCandidate]
