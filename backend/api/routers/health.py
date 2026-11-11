"""
Health check router.
"""

from datetime import datetime, timezone
from fastapi import APIRouter
from backend.core.config import settings

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Service Health Check")
def health_check():
    """
    Returns the current operational status, service name, and version of DrugAffinity.
    """
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": settings.app_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
