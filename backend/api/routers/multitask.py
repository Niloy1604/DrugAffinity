"""FastAPI Router for Phase 5 Multi-Task Predictions & Split-Conformal Intervals."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.api.schemas.similarity import ProblemDetail
from backend.ml.multitask import MultiTaskInferenceService, MultiTaskPredictionResponse

router = APIRouter(prefix="/multitask", tags=["Multi-Task & Conformal Modeling"])


class MultiTaskPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    smiles: str = Field(..., min_length=1, max_length=2000)


@router.get("/status")
def get_multitask_status() -> dict:
    svc = MultiTaskInferenceService()
    return {"multitask_model_available": svc.is_available()}


@router.post("/predict", response_model=MultiTaskPredictionResponse)
def predict_multitask(payload: MultiTaskPredictRequest) -> MultiTaskPredictionResponse:
    svc = MultiTaskInferenceService()
    try:
        return svc.predict_smiles(payload.smiles)
    except FileNotFoundError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/multitask-model-missing",
            title="Multi-Task Model Unavailable",
            status=503,
            detail=str(exc),
            instance="/api/multitask/predict",
            code="MULTITASK_MODEL_UNAVAILABLE",
        )
        raise HTTPException(status_code=503, detail=problem.model_dump()) from exc
    except ValueError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/invalid-smiles",
            title="Invalid SMILES",
            status=400,
            detail=str(exc),
            instance="/api/multitask/predict",
            code="INVALID_SMILES",
        )
        raise HTTPException(status_code=400, detail=problem.model_dump()) from exc
