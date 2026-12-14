"""
FastAPI Router for Plan 4.5 Bioactivity Prediction & Model Provenance Endpoints.
"""

from dataclasses import asdict
import logging
from threading import Lock
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas.predictions import (
    ModelStatusResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from backend.api.schemas.similarity import ProblemDetail
from backend.ml.inference import (
    BioactivityInferenceService,
    InvalidSmilesError,
    ModelArtifactNotFoundError,
    ModelIntegrityError,
    UnsupportedTargetError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predictions", tags=["Predictions"])

_inference_service_instance: Optional[BioactivityInferenceService] = None
_inference_service_lock = Lock()


def get_inference_service() -> BioactivityInferenceService:
    """Thread-safe lazy singleton accessor for BioactivityInferenceService."""
    global _inference_service_instance
    if _inference_service_instance is None:
        with _inference_service_lock:
            if _inference_service_instance is None:
                _inference_service_instance = BioactivityInferenceService()
    return _inference_service_instance


def _raise_problem(
    status_code: int,
    title: str,
    detail: str,
    instance: str,
    code: str,
) -> None:
    """Raise an RFC 7807 compliant HTTPException without leaking internal paths."""
    problem = ProblemDetail(
        type=f"https://drugaffinity.org/errors/{code.lower().replace('_', '-')}",
        title=title,
        status=status_code,
        detail=detail,
        instance=instance,
        code=code,
    )
    raise HTTPException(
        status_code=status_code,
        detail=problem.model_dump(),
        headers={"Content-Type": "application/problem+json"},
    )


def _handle_prediction_exception(exc: Exception, instance: str) -> None:
    """Map inference exceptions to fail-closed RFC 7807 Problem Details responses."""
    if isinstance(exc, InvalidSmilesError):
        logger.warning("Invalid SMILES on %s: %s", instance, exc)
        _raise_problem(400, "Invalid SMILES Input", str(exc), instance, "INVALID_SMILES")
    if isinstance(exc, UnsupportedTargetError):
        logger.warning("Unsupported target on %s: %s", instance, exc)
        _raise_problem(404, "Unsupported Target", str(exc), instance, "UNSUPPORTED_TARGET")
    if isinstance(exc, ModelArtifactNotFoundError):
        logger.error("Missing model artifact on %s: %s", instance, exc)
        _raise_problem(
            503,
            "Model Artifact Unavailable",
            "Required frozen model or provenance artifact is unavailable.",
            instance,
            "MODEL_ARTIFACT_MISSING",
        )
    if isinstance(exc, ModelIntegrityError):
        logger.error("Model integrity check failed on %s: %s", instance, exc)
        _raise_problem(
            503,
            "Model Integrity Verification Failed",
            "Model, metadata, or freeze manifest integrity verification failed; prediction aborted.",
            instance,
            "MODEL_INTEGRITY_FAILED",
        )
    logger.exception("Unexpected inference failure on %s", instance)
    _raise_problem(
        500,
        "Internal Inference Error",
        "An unexpected internal error occurred during inference.",
        instance,
        "INTERNAL_INFERENCE_ERROR",
    )


@router.get(
    "/model-status",
    response_model=ModelStatusResponse,
    summary="Get frozen inference model provenance and AD thresholds",
)
def get_model_status(request: Request) -> ModelStatusResponse:
    """Return verified model provenance and Applicability Domain thresholds (no local paths)."""
    try:
        service = get_inference_service()
        return ModelStatusResponse(**service.get_model_status())
    except Exception as exc:
        _handle_prediction_exception(exc, str(request.url.path))
        raise  # pragma: no cover


@router.post(
    "/predict",
    response_model=SinglePredictionResponse,
    summary="Predict EGFR bioactivity (pIC50 / estimated IC50 nM) for a single SMILES",
)
def predict_single_smiles(
    payload: SinglePredictionRequest,
    request: Request,
) -> SinglePredictionResponse:
    """Validate, standardize, fingerprint, and predict bioactivity for a single SMILES."""
    try:
        service = get_inference_service()
        result = service.predict_smiles(smiles=payload.smiles, target_id=payload.target_id)
        return SinglePredictionResponse(**asdict(result))
    except Exception as exc:
        _handle_prediction_exception(exc, str(request.url.path))
        raise  # pragma: no cover
