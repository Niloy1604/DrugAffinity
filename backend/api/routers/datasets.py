"""FastAPI Router for Phase 2 Dataset Provenance, Split-Gate Audit & Diverse Library Summary."""

from __future__ import annotations

from fastapi import APIRouter

from backend.datasets.expansion_audit import Phase2DatasetAuditReport, run_phase2_dataset_audit
from backend.datasets.library_index import DiverseLibraryIndexer, DiverseLibrarySummary

router = APIRouter(prefix="/datasets", tags=["Datasets & Provenance"])


@router.get("/audit", response_model=Phase2DatasetAuditReport)
def get_datasets_audit() -> Phase2DatasetAuditReport:
    return run_phase2_dataset_audit()


@router.get("/library-summary", response_model=DiverseLibrarySummary)
def get_diverse_library_summary() -> DiverseLibrarySummary:
    summary, _ = DiverseLibraryIndexer().build_index(max_entries=0)
    return summary
