"""
FastAPI Router for Plan 4.5 & Plan 5.3 Bioactivity Prediction & Export Endpoints.
"""

from dataclasses import asdict
import logging
from threading import Lock
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile

from backend.api.schemas.predictions import (
    BatchPredictionRequest,
    BatchPredictionResponse,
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
from backend.prediction.export import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    CsvSizeLimitError,
    CsvValidationError,
    format_predictions_csv,
    parse_candidate_csv,
)
from backend.prediction.service import (
    DEFAULT_MAX_BATCH_SIZE,
    BatchSizeLimitExceededError,
    CandidatePredictionService,
    InvalidReferenceSmilesError,
    InvalidSortFieldError,
    MissingReferenceForSortError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predictions", tags=["Predictions"])

_inference_service_instance: Optional[BioactivityInferenceService] = None
_inference_service_lock = Lock()
_candidate_service_instance: Optional[CandidatePredictionService] = None
_candidate_service_lock = Lock()


def get_inference_service() -> BioactivityInferenceService:
    """Thread-safe lazy singleton accessor for BioactivityInferenceService."""
    global _inference_service_instance
    if _inference_service_instance is None:
        with _inference_service_lock:
            if _inference_service_instance is None:
                _inference_service_instance = BioactivityInferenceService()
    return _inference_service_instance


def get_candidate_prediction_service() -> CandidatePredictionService:
    """
    Thread-safe lazy singleton accessor for CandidatePredictionService reusing
    the verified BioactivityInferenceService without duplicate model loading or
    mutable shared request state.
    """
    global _candidate_service_instance
    inf = get_inference_service()
    if (
        _candidate_service_instance is None
        or _candidate_service_instance.inference_service is not inf
    ):
        with _candidate_service_lock:
            if (
                _candidate_service_instance is None
                or _candidate_service_instance.inference_service is not inf
            ):
                _candidate_service_instance = CandidatePredictionService(
                    inference_service=inf,
                    max_batch_size=DEFAULT_MAX_BATCH_SIZE,
                )
    return _candidate_service_instance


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
    """Map inference and batch prediction exceptions to fail-closed RFC 7807 responses."""
    if isinstance(exc, InvalidSmilesError):
        logger.warning("Invalid SMILES on %s: %s", instance, exc)
        _raise_problem(400, "Invalid SMILES Input", str(exc), instance, "INVALID_SMILES")
    if isinstance(exc, InvalidReferenceSmilesError):
        logger.warning("Invalid reference SMILES on %s: %s", instance, exc)
        _raise_problem(400, "Invalid Reference SMILES", str(exc), instance, "INVALID_REFERENCE_SMILES")
    if isinstance(exc, MissingReferenceForSortError):
        logger.warning("Missing reference SMILES for sort on %s: %s", instance, exc)
        _raise_problem(400, "Missing Reference SMILES", str(exc), instance, "MISSING_REFERENCE_FOR_SORT")
    if isinstance(exc, CsvValidationError):
        logger.warning("Invalid CSV on %s: %s", instance, exc)
        _raise_problem(400, "Invalid CSV Input", str(exc), instance, "CSV_VALIDATION_ERROR")
    if isinstance(exc, CsvSizeLimitError):
        if exc.limit_type == "file_size":
            logger.warning("CSV file size limit exceeded on %s: %s", instance, exc)
            _raise_problem(413, "CSV File Too Large", str(exc), instance, "FILE_SIZE_LIMIT_EXCEEDED")
        logger.warning("CSV batch size limit exceeded on %s: %s", instance, exc)
        _raise_problem(422, "Batch Size Limit Exceeded", str(exc), instance, "BATCH_SIZE_LIMIT_EXCEEDED")
    if isinstance(exc, BatchSizeLimitExceededError):
        logger.warning("Batch size limit exceeded on %s: %s", instance, exc)
        _raise_problem(422, "Batch Size Limit Exceeded", str(exc), instance, "BATCH_SIZE_LIMIT_EXCEEDED")
    if isinstance(exc, InvalidSortFieldError):
        logger.warning("Invalid sort field on %s: %s", instance, exc)
        _raise_problem(422, "Invalid Sort Field", str(exc), instance, "INVALID_SORT_FIELD")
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


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Batch bioactivity prediction and deterministic ranking (JSON in, JSON out)",
)
def predict_batch_json(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """
    Evaluate up to 1,000 candidate SMILES for EGFR bioactivity, optional reference
    Tanimoto similarity, and Applicability Domain status. Invalid candidate rows
    return HTTP 200 with status='FAILED' and rank=None.
    """
    try:
        service = get_candidate_prediction_service()
        result = service.predict_and_rank(
            candidates=[c.model_dump() for c in payload.candidates],
            target_id=payload.target_id,
            reference_smiles=payload.reference_smiles,
            sort_by=payload.sort_by,
        )
        return BatchPredictionResponse(**result.model_dump())
    except Exception as exc:
        _handle_prediction_exception(exc, str(request.url.path))
        raise  # pragma: no cover


@router.post(
    "/batch-csv",
    response_model=BatchPredictionResponse,
    summary="Batch bioactivity prediction from uploaded CSV (returns JSON or CSV)",
)
async def predict_batch_csv(
    request: Request,
    file: UploadFile = File(...),
    target_id: str = Form(default="egfr"),
    reference_smiles: Optional[str] = Form(default=None),
    sort_by: Literal["predicted_pIC50", "tanimoto_similarity", "ad_distance"] = Form(
        default="predicted_pIC50"
    ),
    response_format: Literal["json", "csv"] = Form(default="json"),
):
    """
    Parse an uploaded CSV (<= 2 MiB, <= 1,000 candidate rows), evaluate against
    the verified EGFR model, and return either JSON or a downloadable CSV.
    """
    try:
        effective_target = request.query_params.get("target_id", target_id)
        effective_ref = request.query_params.get("reference_smiles", reference_smiles)
        effective_sort = request.query_params.get("sort_by", sort_by)
        effective_format = request.query_params.get("response_format", response_format)

        if effective_format not in ("json", "csv"):
            _raise_problem(
                422,
                "Unsupported Response Format",
                f"Unsupported response_format '{effective_format}'. Expected 'json' or 'csv'.",
                str(request.url.path),
                "UNSUPPORTED_RESPONSE_FORMAT",
            )

        file_bytes = await file.read()
        candidates = parse_candidate_csv(
            file_bytes,
            max_file_size_bytes=DEFAULT_MAX_FILE_SIZE_BYTES,
            max_batch_size=DEFAULT_MAX_BATCH_SIZE,
        )

        service = get_candidate_prediction_service()
        result = service.predict_and_rank(
            candidates=candidates,
            target_id=effective_target,
            reference_smiles=effective_ref,
            sort_by=effective_sort,  # type: ignore[arg-type]
        )

        if effective_format == "csv":
            csv_body = format_predictions_csv(result)
            return Response(
                content=csv_body,
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="drugaffinity_predictions.csv"'
                },
            )

        return BatchPredictionResponse(**result.model_dump())
    except HTTPException:
        raise
    except Exception as exc:
        _handle_prediction_exception(exc, str(request.url.path))
        raise  # pragma: no cover


@router.post(
    "/export",
    summary="Batch bioactivity prediction and downloadable CSV export (JSON in, CSV out)",
)
def export_batch_csv(
    payload: BatchPredictionRequest,
    request: Request,
) -> Response:
    """
    Evaluate up to 1,000 candidate SMILES from a JSON request and return a
    downloadable spreadsheet-safe CSV attachment.
    """
    try:
        service = get_candidate_prediction_service()
        result = service.predict_and_rank(
            candidates=[c.model_dump() for c in payload.candidates],
            target_id=payload.target_id,
            reference_smiles=payload.reference_smiles,
            sort_by=payload.sort_by,
        )
        csv_body = format_predictions_csv(result)
        return Response(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="drugaffinity_predictions.csv"'
            },
        )
    except Exception as exc:
        _handle_prediction_exception(exc, str(request.url.path))
        raise  # pragma: no cover
