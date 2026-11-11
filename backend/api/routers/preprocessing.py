"""
Dataset Preprocessing API Router.

Provides endpoints for querying preprocessing status and retrieving full
cheminformatics audit reports (provenance, data reconciliation, stereochemistry,
duplicate structure audit, and bioactivity distributions).
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.schemas.preprocessing import (
    PreprocessingReportResponse,
    PreprocessingStatusResponse,
)
from backend.preprocessing.service import PreprocessingService
from backend.targets import TargetNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/preprocessing", tags=["Preprocessing"])


def get_preprocessing_service() -> PreprocessingService:
    """Dependency provider for PreprocessingService."""
    return PreprocessingService()


def _handle_preprocessing_exception(target_id: str, exc: Exception) -> HTTPException:
    """
    Map service exceptions to safe HTTP responses without exposing
    internal filesystem paths, stack traces, or raw exception strings.
    Detailed diagnostic traces are preserved in server logs.
    """
    clean_target = str(target_id).strip().lower()

    if isinstance(exc, TargetNotFoundError):
        logger.warning("Target lookup failed: target '%s' is not registered.", clean_target)
        return HTTPException(
            status_code=404,
            detail=f"Target '{clean_target}' not found in registry.",
        )
    elif isinstance(exc, FileNotFoundError):
        logger.warning("Preprocessing artifact missing for target '%s': %s", clean_target, exc)
        err_msg = str(exc).lower()
        if "csv" in err_msg or "dataset" in err_msg:
            detail = f"Standardized dataset CSV not found for target '{clean_target}'."
        else:
            detail = (
                f"Preprocessing report not found for target '{clean_target}'. "
                "Preprocessing pipeline has not been executed yet."
            )
        return HTTPException(status_code=404, detail=detail)
    elif isinstance(exc, ValueError):
        logger.error(
            "Preprocessing report malformed or unreadable for target '%s': %s",
            clean_target,
            exc,
            exc_info=True,
        )
        return HTTPException(
            status_code=500,
            detail=f"Preprocessing report for target '{clean_target}' is malformed or unreadable.",
        )
    else:
        logger.error(
            "Unexpected error processing request for target '%s': %s",
            clean_target,
            exc,
            exc_info=True,
        )
        return HTTPException(
            status_code=500,
            detail=f"An unexpected internal error occurred for target '{clean_target}'.",
        )


@router.get(
    "/status",
    response_model=PreprocessingStatusResponse,
    summary="Get preprocessing execution status and record counts",
    response_description="Overview of preprocessing execution status and dataset counts",
)
def get_preprocessing_status(
    target_id: str = Query(
        default="egfr",
        description="Biological target identifier (e.g. 'egfr')",
        examples=["egfr"],
    ),
    service: PreprocessingService = Depends(get_preprocessing_service),
) -> PreprocessingStatusResponse:
    """
    Retrieve high-level preprocessing status, record reconciliation counts,
    model-ready counts, and artifact availability for a target dataset.
    """
    try:
        return service.get_status(target_id)
    except Exception as exc:
        raise _handle_preprocessing_exception(target_id, exc)


@router.get(
    "/{target_id}/status",
    response_model=PreprocessingStatusResponse,
    summary="Get preprocessing execution status by target ID path parameter",
    response_description="Overview of preprocessing execution status and dataset counts",
)
def get_preprocessing_status_by_path(
    target_id: str,
    service: PreprocessingService = Depends(get_preprocessing_service),
) -> PreprocessingStatusResponse:
    """
    Retrieve preprocessing status using target ID in the URL path.
    """
    try:
        return service.get_status(target_id)
    except Exception as exc:
        raise _handle_preprocessing_exception(target_id, exc)


@router.get(
    "/report",
    response_model=PreprocessingReportResponse,
    summary="Get comprehensive preprocessing scientific audit report",
    response_description="Complete audit report including reconciliation, stereochemistry, and distributions",
)
def get_preprocessing_report(
    target_id: str = Query(
        default="egfr",
        description="Biological target identifier (e.g. 'egfr')",
        examples=["egfr"],
    ),
    service: PreprocessingService = Depends(get_preprocessing_service),
) -> PreprocessingReportResponse:
    """
    Retrieve the full scientific preprocessing audit report for a target.
    Exposes dataset reconciliation, structure standardization breakdown,
    activity validation breakdown, stereochemistry counts, duplicate structure
    variance screening, and bioactivity distributions (IC50 and pIC50).
    """
    try:
        return service.get_report(target_id)
    except Exception as exc:
        raise _handle_preprocessing_exception(target_id, exc)


@router.get(
    "/{target_id}/report",
    response_model=PreprocessingReportResponse,
    summary="Get comprehensive preprocessing scientific audit report by target ID path parameter",
    response_description="Complete audit report including reconciliation, stereochemistry, and distributions",
)
def get_preprocessing_report_by_path(
    target_id: str,
    service: PreprocessingService = Depends(get_preprocessing_service),
) -> PreprocessingReportResponse:
    """
    Retrieve full preprocessing report using target ID in the URL path.
    """
    try:
        return service.get_report(target_id)
    except Exception as exc:
        raise _handle_preprocessing_exception(target_id, exc)
