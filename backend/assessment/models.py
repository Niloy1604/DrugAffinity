"""Pydantic Data Contracts for Multi-Dimensional Assessment (Stage 6.3.5, Plan 6.3 v2.0.8)."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from backend.screening.models import AdmetStatus, SuitabilityStatus, ToxicityGateStatus

EvidenceTier = Literal[
    "EXPERIMENTAL_MEASURED",
    "CALIBRATED_MODEL_PREDICTION",
    "EMPIRICAL_REGRESSION_PREDICTION",
    "INFORMATIONAL_MODEL_SIGNAL",
    "PHYSICOCHEMICAL_HEURISTIC",
    "UNAVAILABLE",
]

AdmetDevelopabilityState = Literal[
    "ASSESSED",
    "EXPERIMENTAL_LOOKUP_ONLY",
    "PARTIALLY_ASSESSED",
    "NOT_EVALUATED",
]


class ExperimentalEvidenceItem(BaseModel):
    """Preserved external experimental observation without silent averaging."""

    dataset_name: str
    endpoint: str
    experimental_value: float
    units: str
    activity_label: Optional[str] = None
    experimental_conditions: Optional[str] = None
    source_citation: Optional[str] = None


class EndpointAssessmentRecord(BaseModel):
    """Independent assessment for a single toxicity, Tox21, ADMET, or EGFR endpoint."""

    endpoint_id: str
    category: str
    task_type: Literal["binary", "regression"]
    evidence_tier: EvidenceTier
    status: Literal[
        "EXPERIMENTAL_MATCH",
        "PREDICTED_IN_DOMAIN",
        "INFORMATIONAL_REVIEW_ONLY",
        "BORDERLINE",
        "OUT_OF_DOMAIN",
        "EXPERIMENTAL_LOOKUP_ONLY",
        "NOT_EVALUATED",
    ]
    experimental_records: List[ExperimentalEvidenceItem] = Field(default_factory=list)
    has_conflicting_experimental_evidence: bool = False
    predicted_probability: Optional[float] = None
    predicted_value: Optional[float] = None
    units: str
    ensemble_spread: Optional[float] = None
    ensemble_spread_note: Optional[str] = None
    empirical_residual_q80: Optional[float] = None
    empirical_residual_q95: Optional[float] = None
    uncertainty_method: Optional[str] = None
    ad_distance: Optional[float] = None
    ad_status: Optional[str] = None
    biological_note: str = ""


class AdmetDevelopabilityAssessment(BaseModel):
    """
    Separate ADMET Developability Assessment with mutually exclusive state precedence:
      1. ASSESSED (all 5 endpoints have experimental or IN_DOMAIN model evidence;
         coverage completeness only, NOT favorable developability)
      2. EXPERIMENTAL_LOOKUP_ONLY (incomplete coverage, >=1 experimental lookup, 0 models)
      3. PARTIALLY_ASSESSED (incomplete coverage, >=1 validated IN_DOMAIN model prediction)
      4. NOT_EVALUATED (no qualifying evidence for any endpoint)
    """

    developability_state: AdmetDevelopabilityState
    endpoints: List[EndpointAssessmentRecord] = Field(default_factory=list)
    animal_experimental_records: List[ExperimentalEvidenceItem] = Field(default_factory=list)
    completeness_note: str = (
        "ADMET developability is assessed separately from toxicity. "
        "Missing ADMET evidence must never be interpreted as toxicity or safety failure."
    )


class MolecularPropertiesSummary(BaseModel):
    """RDKit physicochemical descriptors and structural alerts (PHYSICOCHEMICAL_HEURISTIC)."""

    standardized_smiles: str
    mw_da: float
    clogp: float
    tpsa_angstrom2: float
    hbd: int
    hba: int
    rotatable_bonds: int
    heavy_atoms: int
    ring_count: int
    aromatic_rings: int
    fraction_csp3: float
    qed: float
    lipinski_ro5_violations: int
    veber_violations: int
    pains_alerts: List[str] = Field(default_factory=list)
    brenk_alerts: List[str] = Field(default_factory=list)
    evidence_tier: Literal["PHYSICOCHEMICAL_HEURISTIC"] = "PHYSICOCHEMICAL_HEURISTIC"


class MultiDimensionalAssessmentResult(BaseModel):
    """Complete Stage 6.3.5 multi-dimensional candidate assessment."""

    structure_hash: str
    standardized_smiles: str
    mandatory_toxicity: List[EndpointAssessmentRecord] = Field(default_factory=list)
    tox21_pathway_alerts: List[EndpointAssessmentRecord] = Field(default_factory=list)
    admet_developability: AdmetDevelopabilityAssessment
    molecular_properties: MolecularPropertiesSummary
    toxicity_gate_status: ToxicityGateStatus
    toxicity_gate_reason: str
    admet_status: AdmetStatus
    preclinical_suitability_status: SuitabilityStatus = "NOT_ESTIMABLE"
    preclinical_suitability_probability: Optional[float] = None
