"""FastAPI Router for Phase 1 Inverse Generative Molecular Design."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.api.schemas.design import DesignGenerateRequest, DesignStatusResponse
from backend.api.schemas.similarity import ProblemDetail
from backend.generative.service import GenerativeDesignResult, GenerativeDesignService
from backend.ml.device import detect_accelerator
from backend.screening.target_resolver import UnsupportedTargetError

router = APIRouter(prefix="/design", tags=["Generative Design"])


@router.get("/status", response_model=DesignStatusResponse)
def get_design_status() -> DesignStatusResponse:
    acc = detect_accelerator()
    svc = GenerativeDesignService()
    return DesignStatusResponse(
        accelerator_backend=acc.backend,
        world_size=acc.world_size,
        neural_model_available=svc.is_neural_model_available(),
    )


@router.post("/generate", response_model=GenerativeDesignResult)
def generate_design_candidates(payload: DesignGenerateRequest) -> GenerativeDesignResult:
    instance = "/api/design/generate"
    svc = GenerativeDesignService()
    try:
        return svc.design_candidates(
            target_name=payload.target_name,
            n_candidates=payload.n_candidates,
            mode=payload.mode,
            seed_smiles=payload.seed_smiles,
            scaffold_smiles=payload.scaffold_smiles,
            novel_only=payload.novel_only,
            temperature=payload.temperature,
            seed=payload.seed,
        )
    except UnsupportedTargetError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/unsupported-target",
            title="Unsupported Target",
            status=404,
            detail=str(exc),
            instance=instance,
            code="UNSUPPORTED_TARGET",
        )
        raise HTTPException(status_code=404, detail=problem.model_dump()) from exc
    except FileNotFoundError as exc:
        problem = ProblemDetail(
            type="https://drugaffinity.org/errors/generative-model-missing",
            title="Neural Generative Model Unavailable",
            status=503,
            detail=str(exc),
            instance=instance,
            code="GENERATIVE_MODEL_UNAVAILABLE",
        )
        raise HTTPException(status_code=503, detail=problem.model_dump()) from exc
