"""FastAPI Router for Phase 11 Unified v3.0.0 Pipeline & Benchmarks."""

from __future__ import annotations

from typing import Any, Dict, Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from backend.pipeline.v3_orchestrator import DrugAffinityV3Pipeline, V3PipelineResult

router = APIRouter(prefix="/v3/pipeline", tags=["v3.0.0 End-to-End Pipeline"])


class V3PipelineRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_candidates: int = Field(default=3, ge=1, le=20)
    mode: Literal["auto", "neural_gru", "rdkit_evolutionary"] = "auto"
    seed: int = Field(default=42, ge=0)


@router.post("/run", response_model=V3PipelineResult)
def run_v3_pipeline(payload: V3PipelineRunRequest) -> V3PipelineResult:
    return DrugAffinityV3Pipeline().run(
        n_candidates=payload.n_candidates,
        mode=payload.mode,
        seed=payload.seed,
    )


@router.get("/benchmarks")
def get_v3_benchmarks() -> Dict[str, Any]:
    return DrugAffinityV3Pipeline().load_benchmarks_comparison()
