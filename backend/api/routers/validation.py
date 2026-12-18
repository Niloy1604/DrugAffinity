"""FastAPI Router for Phase 6 Reliability Curves & Prospective Validation Intake."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from backend.ml.validation_suite import (
    ProspectiveOutcomeInput,
    ProspectiveReconciliationReport,
    generate_v4_reliability_artifacts,
    reconcile_prospective_outcomes,
)

router = APIRouter(prefix="/validation", tags=["Validation & Benchmarks"])


class ProspectiveOutcomesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: List[ProspectiveOutcomeInput]


@router.get("/reliability-bins")
def get_reliability_bins() -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent.parent.parent
    bins_path = root / "data" / "predictions" / "egfr" / "reliability_bins.json"
    if bins_path.exists():
        return json.loads(bins_path.read_text(encoding="utf-8"))
    return generate_v4_reliability_artifacts(workspace_root=root)


@router.post("/prospective-outcomes", response_model=ProspectiveReconciliationReport)
def submit_prospective_outcomes(payload: ProspectiveOutcomesRequest) -> ProspectiveReconciliationReport:
    return reconcile_prospective_outcomes(payload.records)
