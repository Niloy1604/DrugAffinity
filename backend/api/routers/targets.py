"""
Biological Targets Router.

Provides endpoints for discovering and retrieving protein target configurations.
Directly connects to the TargetRegistry module.
"""

from typing import List
from fastapi import APIRouter, HTTPException, Query
from backend.targets import Target, TargetNotFoundError, get_default_target_registry

router = APIRouter(prefix="/targets", tags=["Targets"])


@router.get(
    "",
    response_model=List[Target],
    summary="List all registered biological targets",
)
def list_targets(
    active_only: bool = Query(
        default=True,
        description="Filter to return only targets currently enabled for active screening",
    )
) -> List[Target]:
    """
    Retrieve all registered protein targets (e.g. human EGFR).
    """
    registry = get_default_target_registry()
    return registry.list_targets(active_only=active_only)


@router.get(
    "/{target_id}",
    response_model=Target,
    summary="Get target details by ID",
)
def get_target(target_id: str) -> Target:
    """
    Retrieve full configuration and bioactivity database identifiers
    for a specific biological target (e.g. 'egfr').
    """
    registry = get_default_target_registry()
    try:
        return registry.get_target(target_id)
    except TargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
