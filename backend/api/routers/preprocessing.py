"""
Dataset Preprocessing API Router.

Provides endpoints for querying preprocessing status and retrieving full
cheminformatics audit reports (provenance, data reconciliation, stereochemistry,
duplicate structure audit, and bioactivity distributions).
"""

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.schemas.preprocessing import (
    PreprocessingReportResponse,
    PreprocessingStatusResponse,
)
from backend.preprocessing.service import PreprocessingService
from backend.targets import TargetNotFoundError


router = APIRouter(prefix="/preprocessing", tags=["Preprocessing"])


def get_preprocessing_service() -> PreprocessingService:
    """Dependency provider for PreprocessingService."""
    return PreprocessingService()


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
    except TargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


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
    except TargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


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
    except TargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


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
    except TargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
