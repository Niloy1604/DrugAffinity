"""FastAPI Router for Phase 3 Molecular Graph, 3D Conformer & Substructure Attribution."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.api.schemas.similarity import ProblemDetail
from backend.cheminformatics.ablation import RepresentationAnalysisService

router = APIRouter(prefix="/representations", tags=["Molecular Representations"])


class RepresentationAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    smiles: str = Field(..., min_length=1, max_length=2000)


@router.post("/analyze")
def analyze_molecule_representation(payload: RepresentationAnalyzeRequest) -> Dict[str, Any]:
    svc = RepresentationAnalysisService()
    try:
        return svc.analyze_molecule(payload.smiles)
    except ValueError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/invalid-smiles",
            title="Invalid SMILES",
            status=400,
            detail=str(exc),
            instance="/api/representations/analyze",
            code="INVALID_SMILES",
        )
        raise HTTPException(status_code=400, detail=problem.model_dump()) from exc
