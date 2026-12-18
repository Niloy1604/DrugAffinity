"""Pydantic Data Contracts for Plan 6.5 RDKit Structure Gallery & Candidate Reports (v2.1.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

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
from backend.screening.models import ExperimentalAssayRecord, PredictionContext


class ReportConfig(BaseModel):
    """Configuration for Plan 6.5 gallery and multi-dimensional candidate reporting."""

    output_dir: Path = Field(default=Path("outputs/egfr/reports"))
    visualization_manifest_path: Optional[Path] = Field(
        default=Path("outputs/egfr/visualizations/visualization_manifest.json")
    )
    gallery_cols: int = Field(default=4, ge=1, le=8)
    gallery_rows: int = Field(default=5, ge=1, le=10)
    max_candidates: Optional[int] = Field(default=None, ge=1)
    dpi: int = Field(default=200, ge=72, le=600)
    export_pdf: bool = Field(default=True)
    export_csv: bool = Field(default=True)
    export_json: bool = Field(default=True)
    export_gallery: bool = Field(default=True)
    export_individual_images: bool = Field(default=True)

    @property
    def per_page(self) -> int:
        return self.gallery_cols * self.gallery_rows


class IndividualStructureArtifact(BaseModel):
    """Per-molecule SVG & PNG depiction metadata with safe hash-based paths."""

    candidate_index: int
    compound_id: Optional[str] = None
    structure_hash: str
    depiction_status: Literal["SUCCESS", "ERROR"]
    error_message: Optional[str] = None
    svg_path: Optional[str] = None
    svg_sha256: Optional[str] = None
    png_path: Optional[str] = None
    png_sha256: Optional[str] = None
    width_px: Optional[int] = None
    height_px: Optional[int] = None


class GalleryTileRecord(BaseModel):
    """Data rendered in a single paginated 2D gallery tile."""

    candidate_index: int
    provisional_rank: Optional[int] = None
    compound_id: Optional[str] = None
    structure_hash: str
    standardized_smiles: str
    depiction_status: Literal["SUCCESS", "ERROR"]
    error_message: Optional[str] = None
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    tanimoto_similarity_to_reference: Optional[float] = None
    ad_status: Optional[str] = None
    prediction_context: Optional[PredictionContext] = None
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"


class GalleryPageArtifact(BaseModel):
    """Metadata and checksum for one paginated 2D gallery PNG sheet."""

    page_index: int
    file_path: str
    sha256: str
    width_px: int
    height_px: int
    tile_count: int
    failed_depiction_count: int


class CandidateAccounting(BaseModel):
    """Explicit candidate inclusion/exclusion accounting (no silent truncation)."""

    total_supplied: int
    included: int
    excluded: int
    selection_ordering: str
    excluded_candidate_ids: List[str] = Field(default_factory=list)
    exclusion_reason: Optional[str] = None


class CandidateReportRecord(BaseModel):
    """Complete untruncated multi-dimensional candidate record for CSV/JSON/PDF."""

    candidate_index: int
    provisional_rank: Optional[int] = None
    primary_compound_id: Optional[str] = None
    associated_compound_ids: List[str] = Field(default_factory=list)
    structure_hash: str
    standardized_smiles: str
    prediction_context: PredictionContext
    is_in_sample_prediction: Optional[bool] = None

    # EGFR bioactivity & similarity provenance
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    ad_distance: Optional[float] = None
    ad_status: Optional[str] = None
    ensemble_disagreement: Optional[float] = None
    tanimoto_similarity_to_reference: Optional[float] = None
    reference_compound_id: Optional[str] = None
    reference_name: Optional[str] = None
    experimental_egfr_records: List[ExperimentalAssayRecord] = Field(default_factory=list)
    has_conflicting_experimental_assays: bool = False

    # Assessment outputs (Section 2, 3, 5, 6, 7)
    molecular_properties: Optional[MolecularPropertiesSummary] = None
    mandatory_toxicity: List[EndpointAssessmentRecord] = Field(default_factory=list)
    tox21_pathway_alerts: List[EndpointAssessmentRecord] = Field(default_factory=list)
    admet_developability_state: Optional[AdmetDevelopabilityState] = None
    admet_endpoints: List[EndpointAssessmentRecord] = Field(default_factory=list)
    assessment_available: bool = False

    # Plan 6.7 Levels 2-4 (additive, unvalidated exploratory prioritization)
    level2_ranks: Optional[Level2CandidateEndpointRanks] = None
    level3_summary: Optional[Level3EvidenceSummary] = None
    level4_endpoints: List[Level4EndpointUncertainty] = Field(default_factory=list)

    # Governance
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class ReportArtifact(BaseModel):
    """Checksummed report file entry (CSV, JSON, PDF)."""

    artifact_id: str
    format: Literal["csv", "json", "pdf"]
    file_path: str
    sha256: str
    size_bytes: int
    page_count: Optional[int] = None


class ReportManifest(BaseModel):
    """Canonical manifest written to outputs/egfr/reports/report_manifest.json."""

    plan_version: str = "DrugAffinity v3.0.0"
    generated_at_utc: str
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    endpoint_operational_counts: Dict[str, int] = Field(default_factory=dict)
    candidate_accounting: CandidateAccounting
    blockers: List[str] = Field(default_factory=list)
    embedded_visualization_figures: List[str] = Field(default_factory=list)
    individual_structures: List[IndividualStructureArtifact] = Field(default_factory=list)
    gallery_pages: List[GalleryPageArtifact] = Field(default_factory=list)
    artifacts: List[ReportArtifact] = Field(default_factory=list)
