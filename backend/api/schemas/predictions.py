"""
Pydantic Request and Response Schemas for Bioactivity Prediction REST Endpoints (Plan 4.5).
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class SinglePredictionRequest(BaseModel):
    """Request payload for single-SMILES computational bioactivity prediction."""

    smiles: str = Field(
        ...,
        min_length=1,
        description="Input SMILES string for computational bioactivity estimation.",
        examples=["COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"],
    )
    target_id: str = Field(
        default="egfr",
        description="Biological target identifier (currently 'egfr').",
        examples=["egfr"],
    )


class SinglePredictionResponse(BaseModel):
    """
    Computational prediction response strictly separating predicted values from
    experimental measurements and labeling ensemble disagreement as tree spread.
    """

    target_id: str = Field(..., description="Target identifier used for inference.")
    original_smiles: str = Field(..., description="Exact raw SMILES string submitted by the caller.")
    canonical_smiles: Optional[str] = Field(
        default=None, description="Canonical SMILES of the raw input prior to standardization."
    )
    standardized_smiles: str = Field(
        ..., description="Standardized canonical isomeric SMILES used for fingerprinting."
    )
    standardization_status: str = Field(..., description="Outcome status of RDKit standardization.")
    transformations_applied: List[str] = Field(
        default_factory=list, description="Standardization steps applied (e.g., salt stripping)."
    )
    predicted_pIC50: float = Field(
        ...,
        description="Model-predicted pIC50 (computational estimate, NOT an experimental measurement).",
    )
    estimated_ic50_nM: float = Field(
        ...,
        description="Estimated IC50 in nM derived from predicted_pIC50 via 10^(9 - predicted_pIC50).",
    )
    ad_distance: float = Field(
        ...,
        description="Nearest-neighbor Tanimoto distance D(q) = 1 - max Tanimoto to the 4,423 training structures.",
    )
    ad_status: str = Field(
        ...,
        description="Frozen Applicability Domain category: IN_DOMAIN, BORDERLINE, or OUT_OF_DOMAIN.",
    )
    ad_d90_threshold: float = Field(..., description="Frozen D90 Applicability Domain threshold.")
    ad_d99_threshold: float = Field(..., description="Frozen D99 Applicability Domain threshold.")
    ensemble_disagreement: float = Field(
        ...,
        description="Standard deviation across the 100 Random Forest trees (spread indicator, NOT calibrated uncertainty).",
    )
    disagreement_interpretation_note: str = Field(
        ...,
        description="Explicit scientific clarification of ensemble_disagreement.",
    )
    model_artifact_sha256: str = Field(
        ..., description="Verified SHA-256 checksum of the frozen model artifact."
    )
    manifest_sha256: str = Field(
        ..., description="Verified SHA-256 checksum of the approved freeze manifest."
    )
    is_experimental_measurement: bool = Field(
        default=False,
        description="Always False; distinguishes computational predictions from experimental assay values.",
    )


class ApplicabilityDomainSummary(BaseModel):
    """Frozen Applicability Domain threshold metadata."""

    d90_threshold: float
    d99_threshold: float
    n_reference_training_structures: int
    calibration_policy: str


class ModelStatusResponse(BaseModel):
    """Read-only provenance and configuration summary for the frozen inference model."""

    target: str
    target_id: str
    chembl_target_id: str
    uniprot_id: str
    model_name: str
    model_version: str
    manifest_version: str
    model_artifact_sha256: str
    manifest_sha256: str
    fingerprint_configuration: Dict[str, object]
    applicability_domain: ApplicabilityDomainSummary
    validity_notice: str


# ---------------------------------------------------------------------------
# Plan 5.3 — Batch Prediction & Export Schemas
# ---------------------------------------------------------------------------


class CandidateInputSchema(BaseModel):
    """
    Public API schema for a single candidate compound in a batch request.

    `extra="forbid"` rejects unexpected fields (including client-supplied
    `input_index`) with HTTP 422. `input_index` is generated exclusively inside
    CandidatePredictionService from submission order.
    """

    model_config = ConfigDict(extra="forbid")

    compound_id: Optional[str] = Field(
        default=None,
        description="Optional caller-provided compound identifier.",
    )
    smiles: str = Field(
        ...,
        description="Raw candidate SMILES string (invalid SMILES produce row-level FAILED records).",
    )


class BatchPredictionRequest(BaseModel):
    """Request payload for JSON batch prediction and CSV export endpoints."""

    model_config = ConfigDict(extra="forbid")

    candidates: List[CandidateInputSchema] = Field(
        ...,
        description="Ordered list of candidate compounds (maximum 1,000 per REST request).",
    )
    target_id: str = Field(
        default="egfr",
        description="Biological target identifier (currently only 'egfr' is supported).",
    )
    reference_smiles: Optional[str] = Field(
        default=None,
        description="Optional reference SMILES for Tanimoto similarity comparison.",
    )
    sort_by: Literal["predicted_pIC50", "tanimoto_similarity", "ad_distance"] = Field(
        default="predicted_pIC50",
        description="Automatic ranking criterion (predicted_pIC50 desc, tanimoto_similarity desc, ad_distance asc).",
    )


class RankedCandidatePredictionSchema(BaseModel):
    """Single candidate prediction row in a batch response."""

    input_index: int
    rank: Optional[int] = None
    compound_id: Optional[str] = None
    original_smiles: str
    canonical_smiles: Optional[str] = None
    standardized_smiles: Optional[str] = None
    standardization_status: Optional[str] = None
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    is_experimental_measurement: bool = False
    reference_smiles: Optional[str] = None
    tanimoto_similarity_to_reference: Optional[float] = None
    ad_distance: Optional[float] = None
    ad_status: Optional[str] = None
    ensemble_disagreement: Optional[float] = None
    disagreement_interpretation_note: Optional[str] = None
    target_id: str
    model_artifact_sha256: str
    manifest_sha256: str
    status: Literal["SUCCESS", "FAILED"]
    error_message: Optional[str] = None


class BatchPredictionSummarySchema(BaseModel):
    """Global summary statistics and provenance for a batch prediction."""

    total_submitted: int
    succeeded: int
    failed: int
    in_domain: int
    borderline: int
    out_of_domain: int
    sort_by: Literal["predicted_pIC50", "tanimoto_similarity", "ad_distance"]
    sort_direction: Literal["descending", "ascending"]
    reference_supplied: bool
    model_artifact_sha256: str
    manifest_sha256: str


class BatchPredictionResponse(BaseModel):
    """Complete JSON response for batch prediction endpoints."""

    summary: BatchPredictionSummarySchema
    results: List[RankedCandidatePredictionSchema]
