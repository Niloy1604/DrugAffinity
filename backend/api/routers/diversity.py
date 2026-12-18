"""FastAPI Router for Phase 9 Diverse Virtual Screening."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from backend.screening.diversity import DiverseLibraryScreener, DiverseScreeningResult

router = APIRouter(prefix="/screening", tags=["Screening"])


class DiverseScreeningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    library_limit: int = Field(default=100, ge=10, le=5000)
    top_n: int = Field(default=20, ge=1, le=200)
    max_per_scaffold: int = Field(default=1, ge=1, le=10)
    scaffold_hop_threshold: float = Field(default=0.35, ge=0.05, le=0.95)


@router.post("/diverse-library", response_model=DiverseScreeningResult)
def screen_diverse_library(payload: DiverseScreeningRequest) -> DiverseScreeningResult:
    return DiverseLibraryScreener().screen_diverse_library(
        library_limit=payload.library_limit,
        top_n=payload.top_n,
        max_per_scaffold=payload.max_per_scaffold,
        scaffold_hop_threshold=payload.scaffold_hop_threshold,
    )
