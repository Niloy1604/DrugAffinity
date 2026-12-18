"""FastAPI Router for Phase 4 EGFR Structural Biology & Resistance Mechanism Profiling."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.api.schemas.similarity import ProblemDetail
from backend.targets.egfr_biology import (
    EgfrBiologyProfile,
    EgfrBiologyProfiler,
    EgfrCrystalStructureSpec,
)

router = APIRouter(prefix="/biology", tags=["EGFR Structural Biology"])


class EgfrBiologyProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    smiles: str = Field(..., min_length=1, max_length=2000)


@router.get("/egfr/structures", response_model=List[EgfrCrystalStructureSpec])
def list_egfr_crystal_structures() -> List[EgfrCrystalStructureSpec]:
    return EgfrBiologyProfiler().get_crystal_structures()


@router.post("/egfr/profile", response_model=EgfrBiologyProfile)
def profile_egfr_biology(payload: EgfrBiologyProfileRequest) -> EgfrBiologyProfile:
    try:
        return EgfrBiologyProfiler().profile_smiles(payload.smiles)
    except ValueError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/invalid-smiles",
            title="Invalid SMILES",
            status=400,
            detail=str(exc),
            instance="/api/biology/egfr/profile",
            code="INVALID_SMILES",
        )
        raise HTTPException(status_code=400, detail=problem.model_dump()) from exc
