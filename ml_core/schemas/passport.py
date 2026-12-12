"""Candidate Passport (PDF / XLSX) schemas matching docs/04_passport_template.md."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml_core.schemas.common import OODStatus
from ml_core.schemas.formulation import CandidateFormulation, RetrotestResponse

PASSPORT_XLSX_SHEETS: tuple[str, str, str] = (
    "1_Паспорт_кандидатов",
    "2_Бланк_лаборатории",
    "3_Метрики_модели",
)


class PassportHeader(BaseModel):
    """Title block metadata for the Candidate Passport document."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = Field(min_length=1)
    vertical: str = Field(min_length=1)
    optimization_run_id: str = Field(min_length=1)
    generated_at: datetime
    model_version: str = Field(min_length=1)
    n_historical_batches: int = Field(ge=1)


class ParetoPoint(BaseModel):
    """2D Pareto projection point (primary property vs raw-material cost per ton)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    is_baseline: bool
    cost_per_ton_rub: float = Field(ge=0.0)
    primary_property_name: str = Field(min_length=1)
    primary_property_value: float
    ood_status: OODStatus


class CandidatePassportPayload(BaseModel):
    """Complete structured payload used to render PDF and 3-sheet XLSX Candidate Passports."""

    model_config = ConfigDict(extra="forbid")

    header: PassportHeader
    retrotest: RetrotestResponse
    candidates: list[CandidateFormulation] = Field(min_length=1)
    pareto_points: list[ParetoPoint] = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)
    xlsx_sheets: tuple[str, str, str] = PASSPORT_XLSX_SHEETS

    @model_validator(mode="after")
    def _validate_xlsx_sheets(self) -> CandidatePassportPayload:
        if self.xlsx_sheets != PASSPORT_XLSX_SHEETS:
            raise ValueError(
                f"CandidatePassportPayload.xlsx_sheets must match canonical template "
                f"{PASSPORT_XLSX_SHEETS}, got {self.xlsx_sheets}."
            )
        return self
