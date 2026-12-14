"""
Pydantic Data Contracts for Target-Based Screening & Candidate Generation (Plan 6.2 v2.2.2).
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

ScreeningMode = Literal["prospective", "retrospective_t001"]
CohortType = Literal["PROSPECTIVE", "OUTER_TRAIN", "OUTER_TEST", "NEITHER"]
PredictionContext = Literal[
    "IN_SAMPLE",
    "HELD_OUT_RETROSPECTIVE",
    "PROSPECTIVE_UNSEEN",
    "EXCLUDED_RETROSPECTIVE",
]
AdStatus = Literal["IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"]
ToxicityGateStatus = Literal["NOT_EVALUATED", "PASS", "REVIEW", "EXCLUDE"]
AdmetStatus = Literal["NOT_EVALUATED", "ASSESSED"]
SuitabilityStatus = Literal["NOT_ESTIMABLE", "ESTIMATED"]

DEFAULT_SAFETY_NOTICE = (
    "PROVISIONAL POTENCY-ONLY SHORTLIST: Toxicity and ADMET safety gates have NOT been "
    "evaluated (NOT_EVALUATED). Missing toxicity/ADMET evidence must never be interpreted "
    "as safety. Overall preclinical suitability is NOT_ESTIMABLE."
)


class ResolvedTargetMetadata(BaseModel):
    """Resolved biological target metadata from TargetRegistry."""

    target_id: str
    target_name: str
    gene_symbol: Optional[str] = None
    chembl_id: str
    uniprot_id: Optional[str] = None
    organism: str
    dataset_name: str
    model_artifact_sha256: str
    manifest_sha256: str


class ReferenceLigandMetadata(BaseModel):
    """Validated reference ligand provenance for Tanimoto similarity."""

    reference_compound_id: Optional[str] = None
    reference_name: Optional[str] = None
    reference_original_smiles: str
    reference_standardized_smiles: str
    reference_structure_hash: str


class ScreeningRequest(BaseModel):
    """Input contract for prospective screening or retrospective T001 audit."""

    target_name: str = Field(default="egfr")
    candidates: Optional[List[Dict[str, Optional[str]]]] = Field(default=None)
    top_n: int = Field(default=100, ge=1)
    max_prospective_batch_size: int = Field(default=50_000, ge=1)
    min_predicted_pic50: float = Field(default=6.0)
    include_borderline: bool = Field(default=False)
    reference_smiles: Optional[str] = Field(default=None)


class ExperimentalAssayRecord(BaseModel):
    """
    Experimental assay observation only (no prediction flags).
    Unavailable provenance fields are preserved as None rather than fabricated.
    """

    assay_id: Optional[str] = None
    target_chembl_id: Optional[str] = None
    assay_type: Optional[str] = None
    standard_type: Optional[str] = None
    standard_relation: Optional[str] = None
    original_value: Optional[float] = None
    original_units: Optional[str] = None
    publication_id: Optional[str] = None
    source_dataset: str
    source_record_id: Optional[str] = None
    experimental_ic50_nM: Optional[float] = None
    experimental_pic50: Optional[float] = None
    original_smiles: str
    partition_membership: CohortType
    exclusion_reason: Optional[str] = None


class ProvisionalCandidate(BaseModel):
    """
    Deduplicated candidate record separating computational predictions,
    structural similarity, applicability domain, experimental evidence, and
    Plan 6.3 safety-gate placeholders.
    """

    provisional_rank: Optional[int] = None
    cohort: CohortType
    structure_hash: str
    standardized_smiles: str
    primary_compound_id: Optional[str] = None
    associated_compound_ids: List[str] = Field(default_factory=list)
    replicate_count: int = Field(default=1, ge=1)
    overlaps_t001_training: bool = False
    overlaps_t001_test: bool = False
    overlaps_t001_neither: bool = False
    historical_exclusion_reasons: List[str] = Field(default_factory=list)

    # Computational prediction & independent prediction provenance
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    model_artifact_sha256: Optional[str] = None
    prediction_context: PredictionContext
    is_in_sample_prediction: Optional[bool] = None
    ensemble_disagreement: Optional[float] = None
    disagreement_interpretation_note: Optional[str] = None
    is_experimental_measurement: Literal[False] = False

    # Reference provenance & structural similarity
    reference_compound_id: Optional[str] = None
    reference_name: Optional[str] = None
    reference_original_smiles: Optional[str] = None
    reference_standardized_smiles: Optional[str] = None
    reference_structure_hash: Optional[str] = None
    tanimoto_similarity_to_reference: Optional[float] = None

    # Applicability domain
    ad_distance: Optional[float] = None
    ad_status: Optional[AdStatus] = None

    # Experimental evidence (separate from computational predictions)
    experimental_records: List[ExperimentalAssayRecord] = Field(default_factory=list)
    has_conflicting_experimental_assays: bool = False

    # Plan 6.3 safety-gate & suitability interface
    toxicity_gate_status: ToxicityGateStatus = "NOT_EVALUATED"
    admet_status: AdmetStatus = "NOT_EVALUATED"
    preclinical_suitability_probability: Optional[float] = None
    preclinical_suitability_status: SuitabilityStatus = "NOT_ESTIMABLE"
    is_provisional_potency_only: bool = True
    safety_notice: str = DEFAULT_SAFETY_NOTICE

    @model_validator(mode="after")
    def _validate_prediction_and_suitability_consistency(self) -> "ProvisionalCandidate":
        ctx = self.prediction_context
        if ctx == "IN_SAMPLE":
            if self.is_in_sample_prediction is not True:
                raise ValueError("prediction_context='IN_SAMPLE' requires is_in_sample_prediction=True.")
            if self.predicted_pIC50 is None or self.estimated_ic50_nM is None:
                raise ValueError("IN_SAMPLE candidates must carry non-None prediction values.")
        elif ctx in ("HELD_OUT_RETROSPECTIVE", "PROSPECTIVE_UNSEEN"):
            if self.is_in_sample_prediction is not False:
                raise ValueError(f"prediction_context='{ctx}' requires is_in_sample_prediction=False.")
            if self.predicted_pIC50 is None or self.estimated_ic50_nM is None:
                raise ValueError(f"{ctx} candidates must carry non-None prediction values.")
        elif ctx == "EXCLUDED_RETROSPECTIVE":
            if self.is_in_sample_prediction is not None:
                raise ValueError("prediction_context='EXCLUDED_RETROSPECTIVE' requires is_in_sample_prediction=None.")
            if (
                self.predicted_pIC50 is not None
                or self.estimated_ic50_nM is not None
                or self.ensemble_disagreement is not None
            ):
                raise ValueError("EXCLUDED_RETROSPECTIVE records must not fabricate numeric predictions.")

        if self.preclinical_suitability_status == "NOT_ESTIMABLE":
            if self.preclinical_suitability_probability is not None:
                raise ValueError("NOT_ESTIMABLE status requires preclinical_suitability_probability=None.")
        elif self.preclinical_suitability_status == "ESTIMATED":
            p = self.preclinical_suitability_probability
            if p is None or not (0.0 <= p <= 1.0):
                raise ValueError("ESTIMATED status requires 0.0 <= preclinical_suitability_probability <= 1.0.")

        return self


class ThresholdSensitivityEntry(BaseModel):
    """Count of qualifying IN_DOMAIN structures at a given predicted pIC50 cutoff."""

    min_predicted_pic50: float
    estimated_ic50_cutoff_nM: float
    qualifying_unique_structures: int


class ScreeningSummary(BaseModel):
    """High-level summary and provenance for a Plan 6.2 screening run."""

    mode: ScreeningMode
    total_submitted_or_loaded: int
    succeeded: int
    failed: int
    unique_structures: int
    prospective_eligible_count: int = 0
    shortlist_count: int = 0
    historical_overlap_count: int = 0
    borderline_review_count: int = 0
    out_of_domain_excluded_count: int = 0
    in_domain: int = 0
    borderline: int = 0
    out_of_domain: int = 0
    min_predicted_pic50: float
    top_n_requested: int
    target_metadata: ResolvedTargetMetadata
    reference_metadata: ReferenceLigandMetadata
    is_provisional_potency_only: bool = True
    preclinical_suitability_status: SuitabilityStatus = "NOT_ESTIMABLE"
    safety_notice: str = DEFAULT_SAFETY_NOTICE


class ScreeningResult(BaseModel):
    """Complete output of TargetScreeningService."""

    summary: ScreeningSummary
    prospective_shortlist: List[ProvisionalCandidate] = Field(default_factory=list)
    historical_overlap_review: List[ProvisionalCandidate] = Field(default_factory=list)
    retrospective_outer_test: List[ProvisionalCandidate] = Field(default_factory=list)
    retrospective_outer_train_summary: Dict[str, Any] = Field(default_factory=dict)
    excluded_neither_records: List[ProvisionalCandidate] = Field(default_factory=list)
    borderline_review: List[ProvisionalCandidate] = Field(default_factory=list)
    failed_records: List[Dict[str, Any]] = Field(default_factory=list)
    sensitivity_report: List[ThresholdSensitivityEntry] = Field(default_factory=list)
