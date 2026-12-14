"""
Pydantic domain models for Candidate Compound Prediction & Ranking (Plan 5.1).

Strictly separates structural identity, computational bioactivity predictions,
optional reference-compound Tanimoto similarity, Applicability Domain metrics,
and ensemble disagreement.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field

SortByField = Literal["predicted_pIC50", "tanimoto_similarity", "ad_distance"]
SortDirection = Literal["descending", "ascending"]
CandidateStatus = Literal["SUCCESS", "FAILED"]


class CandidateInput(BaseModel):
    """
    Internal candidate submission record.

    `input_index` is generated internally by the prediction service from the
    original submission order for deterministic ordering and tie-breaking, and
    must never be accepted as a client-controlled field in the public API.
    """

    compound_id: Optional[str] = Field(
        default=None,
        description="Optional caller-provided compound identifier.",
    )
    smiles: str = Field(
        description="Raw input SMILES string.",
    )
    input_index: int = Field(
        ge=0,
        description="Zero-based submission position generated internally by the service.",
    )


class RankedCandidatePrediction(BaseModel):
    """
    Single candidate compound prediction result with deterministic rank and
    strictly separated computational, similarity, and AD fields.
    """

    # Identity & ordering
    input_index: int = Field(ge=0)
    rank: Optional[int] = Field(
        default=None,
        description="1..N_success rank for SUCCESS candidates; None for FAILED candidates.",
    )
    compound_id: Optional[str] = None
    original_smiles: str
    canonical_smiles: Optional[str] = None
    standardized_smiles: Optional[str] = None
    standardization_status: Optional[str] = None

    # Computational prediction (never experimental)
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    is_experimental_measurement: bool = False

    # Structural similarity (separate, optional)
    reference_smiles: Optional[str] = None
    tanimoto_similarity_to_reference: Optional[float] = None

    # Applicability Domain & empirical tree spread
    ad_distance: Optional[float] = None
    ad_status: Optional[str] = None
    ensemble_disagreement: Optional[float] = None
    disagreement_interpretation_note: Optional[str] = None

    # Provenance & row status
    target_id: str
    model_artifact_sha256: str
    manifest_sha256: str
    status: CandidateStatus
    error_message: Optional[str] = None


class BatchPredictionSummary(BaseModel):
    """Summary statistics and provenance for a ranked candidate prediction batch."""

    total_submitted: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    in_domain: int = Field(ge=0)
    borderline: int = Field(ge=0)
    out_of_domain: int = Field(ge=0)
    sort_by: SortByField
    sort_direction: SortDirection
    reference_supplied: bool
    model_artifact_sha256: str
    manifest_sha256: str


class BatchPredictionResult(BaseModel):
    """Complete ranked batch prediction output."""

    summary: BatchPredictionSummary
    results: list[RankedCandidatePrediction]
