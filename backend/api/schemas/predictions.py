"""
Pydantic Request and Response Schemas for Bioactivity Prediction REST Endpoints (Plan 4.5).
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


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
