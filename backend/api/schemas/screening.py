"""Pydantic Schemas for Plan 6.6 Preclinical Suitability Screening API (v2.1.2)."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.assessment.models import (
    AdmetDevelopabilityState,
    EndpointAssessmentRecord,
    MolecularPropertiesSummary,
)
from backend.assessment.ranking import (
    Level2CandidateEndpointRanks,
    Level3EvidenceSummary,
    Level4EndpointUncertainty,
)
from backend.reports.models import CandidateAccounting
from backend.screening.models import (
    AdStatus,
    ExperimentalAssayRecord,
    PredictionContext,
    ReferenceLigandMetadata,
    ResolvedTargetMetadata,
    ScreeningMode,
)

MAX_CANDIDATES_PER_REQUEST: int = 1_000
MAX_SMILES_LENGTH: int = 2_000
RunStatusValue = Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED"]


class ScreeningCandidateInput(BaseModel):
    """Strict input candidate schema (no client-controlled internal fields)."""

    model_config = ConfigDict(extra="forbid")

    compound_id: Optional[str] = Field(default=None, max_length=256)
    smiles: str = Field(..., min_length=1, max_length=MAX_SMILES_LENGTH)


class ScreeningRunApiRequest(BaseModel):
    """Strict request schema for POST /api/screening/run."""

    model_config = ConfigDict(extra="forbid")

    target_name: str = Field(default="egfr", min_length=1, max_length=64)
    mode: ScreeningMode = Field(default="prospective")
    candidates: Optional[List[ScreeningCandidateInput]] = Field(
        default=None, max_length=MAX_CANDIDATES_PER_REQUEST
    )
    top_n: int = Field(default=100, ge=1, le=5_568)
    min_predicted_pic50: float = Field(default=6.0)
    include_borderline: bool = Field(default=False)
    reference_smiles: Optional[str] = Field(default=None, max_length=MAX_SMILES_LENGTH)

    @model_validator(mode="after")
    def _validate_mode_and_candidates(self) -> "ScreeningRunApiRequest":
        if self.mode == "prospective":
            if not self.candidates:
                raise ValueError("Prospective mode requires a non-empty 'candidates' list.")
        elif self.mode == "retrospective_t001" and self.candidates is not None:
            raise ValueError("Retrospective T001 mode does not accept custom 'candidates'.")
        return self


class ScreeningTargetsResponse(BaseModel):
    """Supported targets and 9/7/6 endpoint operational matrix."""

    supported_targets: List[ResolvedTargetMetadata]
    default_reference: Dict[str, str]
    endpoint_operational_counts: Dict[str, int]
    endpoint_operational_statuses: Dict[str, str]
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"


class ScreeningRunAcceptedResponse(BaseModel):
    """HTTP 202 response returned when a screening run is queued."""

    screening_id: str
    status: RunStatusValue = "QUEUED"
    status_url: str
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    status_notice: str = (
        "Run status reflects pipeline execution state only and NEVER implies preclinical safety or suitability."
    )


class ScreeningRunStatusResponse(BaseModel):
    """Lifecycle status response for GET /api/screening/{screening_id}/status."""

    screening_id: str
    status: RunStatusValue
    progress_stage: str
    created_at_utc: str
    started_at_utc: Optional[str] = None
    completed_at_utc: Optional[str] = None
    raw_input_count: Optional[int] = None
    unique_candidate_count: Optional[int] = None
    error_summary: Optional[str] = None
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    status_notice: str = (
        "Execution status COMPLETED denotes pipeline completion only, NOT preclinical safety or suitability."
    )


class ScreeningSummaryResponse(BaseModel):
    """Path-free run summary returned by GET /api/screening/{screening_id}/summary."""

    screening_id: str
    mode: ScreeningMode
    raw_input_count: int
    unique_candidate_count: int
    failed_input_count: int
    historical_overlap_count: int
    target_metadata: ResolvedTargetMetadata
    reference_metadata: ReferenceLigandMetadata
    endpoint_operational_counts: Dict[str, int]
    candidate_accounting: CandidateAccounting
    blockers: List[str] = Field(default_factory=list)
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class DeduplicatedCandidateItem(BaseModel):
    """Lightweight path-free candidate summary for paginated list & detail views."""

    candidate_index: int
    provisional_rank: Optional[int] = None
    primary_compound_id: Optional[str] = None
    associated_compound_ids: List[str] = Field(default_factory=list)
    source_cohorts: List[str] = Field(default_factory=list)
    classification_conflicts: List[str] = Field(default_factory=list)
    structure_hash: str
    standardized_smiles: str
    prediction_context: PredictionContext
    is_in_sample_prediction: Optional[bool] = None

    # EGFR activity & similarity
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    ad_distance: Optional[float] = None
    ad_status: Optional[AdStatus] = None
    ensemble_disagreement: Optional[float] = None
    tanimoto_similarity_to_reference: Optional[float] = None
    experimental_egfr_records: List[ExperimentalAssayRecord] = Field(default_factory=list)
    has_conflicting_experimental_assays: bool = False

    # Assessment summary (no large embedded images)
    molecular_properties: Optional[MolecularPropertiesSummary] = None
    mandatory_toxicity: List[EndpointAssessmentRecord] = Field(default_factory=list)
    tox21_pathway_alerts: List[EndpointAssessmentRecord] = Field(default_factory=list)
    admet_developability_state: Optional[AdmetDevelopabilityState] = None
    admet_endpoints: List[EndpointAssessmentRecord] = Field(default_factory=list)
    depiction_status: Literal["SUCCESS", "ERROR"] = "SUCCESS"
    structure_svg_url: Optional[str] = None
    structure_png_url: Optional[str] = None
    level2_ranks: Optional[Level2CandidateEndpointRanks] = None
    level3_summary: Optional[Level3EvidenceSummary] = None
    level4_endpoints: List[Level4EndpointUncertainty] = Field(default_factory=list)
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class PaginatedCandidatesResponse(BaseModel):
    """Paginated response for GET /api/screening/{screening_id}/candidates."""

    screening_id: str
    total: int
    limit: int
    offset: int
    items: List[DeduplicatedCandidateItem]
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"


class VisualizationFigureItem(BaseModel):
    """Path-free metadata for a single Plan 6.4 figure."""

    figure_id: str
    title: str
    sha256: str
    width_px: int
    height_px: int
    sample_counts: Dict[str, int] = Field(default_factory=dict)
    blockers: List[str] = Field(default_factory=list)
    image_url: str


class ScreeningVisualizationsResponse(BaseModel):
    """Path-free manifest metadata for GET /api/screening/{screening_id}/visualizations."""

    screening_id: str
    plan_version: str
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    blockers: List[str] = Field(default_factory=list)
    figures: List[VisualizationFigureItem]
