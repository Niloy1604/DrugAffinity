"""
Pydantic schemas for Preprocessing REST API endpoints.

Defines response models for dataset preprocessing status and comprehensive
scientific audit reports, including provenance, data reconciliation,
stereochemistry audit, duplicate structure screening, and bioactivity distributions.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class PreprocessingStatusResponse(BaseModel):
    """
    Overview status of dataset preprocessing for a biological target.
    Derives dynamically from verified stored preprocessing artifacts.
    """

    target_id: str = Field(
        ...,
        description="Target identifier (e.g. 'egfr')",
        examples=["egfr"],
    )
    dataset_identifier: str = Field(
        ...,
        description="Dataset name identifier (e.g. 'EGFR_compounds')",
        examples=["EGFR_compounds"],
    )
    source_dataset: str = Field(
        ...,
        description="Source raw dataset filename (e.g. 'EGFR_compounds.csv')",
        examples=["EGFR_compounds.csv"],
    )
    processing_status: str = Field(
        ...,
        description="Current processing state: PROCESSED, PENDING, or FAILED",
        examples=["PROCESSED"],
    )
    input_record_count: int = Field(
        ...,
        description="Total raw compound records in source dataset",
        examples=[5568],
    )
    processed_record_count: int = Field(
        ...,
        description="Total records written to standardized dataset",
        examples=[5568],
    )
    model_ready_record_count: int = Field(
        ...,
        description="Count of records eligible for ML modeling",
        examples=[5568],
    )
    excluded_record_count: int = Field(
        ...,
        description="Count of records excluded from modeling",
        examples=[0],
    )
    warning_record_count: int = Field(
        ...,
        description="Count of records flagged with non-blocking scientific warnings",
        examples=[122],
    )
    unique_standardized_structures: int = Field(
        ...,
        description="Number of unique standardized parent structures",
        examples=[5531],
    )
    duplicate_structure_groups: int = Field(
        ...,
        description="Number of duplicate structure groups detected",
        examples=[37],
    )
    last_preprocessing_execution: Optional[str] = Field(
        default=None,
        description="ISO 8601 timestamp of last preprocessing execution",
        examples=["2026-11-11T19:37:40.054371+00:00"],
    )
    processed_artifact_availability: Dict[str, bool] = Field(
        default_factory=dict,
        description="Availability flag for each expected output artifact",
        examples=[{
            "standardized_csv": True,
            "preprocessing_report_json": True,
            "dataset_profile_json": True,
        }],
    )


class ProvenanceMetadataSchema(BaseModel):
    """Provenance, source file integrity hashes, and metadata availability."""

    target: str = Field(..., description="Target biological symbol (e.g. 'EGFR')")
    dataset_filename: str = Field(..., description="Source dataset filename")
    raw_file_sha256_pre_execution: str = Field(..., description="SHA-256 hash before pipeline execution")
    raw_file_sha256_post_execution: str = Field(..., description="SHA-256 hash after pipeline execution")
    raw_file_integrity_verified: bool = Field(..., description="Whether pre- and post-hashes match")
    processed_timestamp: str = Field(..., description="ISO 8601 timestamp of execution")
    source_metadata_available: List[str] = Field(
        default_factory=list, description="Columns available in source"
    )
    source_metadata_absent_limitations: List[str] = Field(
        default_factory=list, description="Missing assay metadata disclosures"
    )
    assay_comparability_notice: str = Field(
        ..., description="Scientific disclosure on assay comparability across replicates"
    )


class StructureValidationBreakdownSchema(BaseModel):
    """Breakdown of chemical structure standardization outcomes."""

    successfully_standardized_structures: int = Field(
        ..., description="Number of structures successfully cleaned and standardized"
    )
    failed_structures: int = Field(
        ..., description="Number of structures that failed parsing or valence checks"
    )
    reconciled: bool = Field(
        ..., description="Whether sum matches input record count"
    )


class ActivityValidationBreakdownSchema(BaseModel):
    """Breakdown of bioactivity measurement harmonization outcomes."""

    valid_exact_ic50_records: int = Field(
        ..., description="Valid exact IC50 measurements without warnings"
    )
    valid_with_warnings_exact_records: int = Field(
        ..., description="Valid exact IC50 measurements with non-blocking scientific warnings"
    )
    qualified_censored_records: int = Field(
        ..., description="Censored or inequality measurements (> or <)"
    )
    invalid_activity_records: int = Field(
        ..., description="Invalid or unparseable activity records"
    )
    reconciled: bool = Field(
        ..., description="Whether sum matches input record count"
    )


class CompositeModelEligibilitySchema(BaseModel):
    """Summary of compound eligibility for machine learning modeling."""

    model_ready_records: int = Field(..., description="Count of records meeting all model eligibility criteria")
    model_ready_percentage: float = Field(..., description="Percentage of records eligible for modeling")
    excluded_from_model_records: int = Field(..., description="Count of excluded records")
    reconciled: bool = Field(..., description="Whether model-ready plus excluded equals total input")


class DatasetReconciliationSchema(BaseModel):
    """Mathematical reconciliation between input and output records."""

    total_input_records: int = Field(..., description="Input row count from raw CSV")
    total_output_records: int = Field(..., description="Output row count written to processed CSV")
    records_reconciled: bool = Field(..., description="Whether input count equals output count")
    structure_validation_breakdown: StructureValidationBreakdownSchema
    activity_validation_breakdown: ActivityValidationBreakdownSchema
    composite_model_eligibility: CompositeModelEligibilitySchema
    pipeline_status_distribution: Dict[str, int] = Field(
        ..., description="Count of records in each PipelineRecordStatus category"
    )


class StereochemistryAuditSchema(BaseModel):
    """Audit of chiral stereocenters and double bonds with defined E/Z stereochemistry across the dataset."""

    records_with_potential_stereocenters: int = Field(
        ..., description="Compounds containing at least one potential tetrahedral stereocenter"
    )
    records_with_defined_stereocenters: int = Field(
        ..., description="Compounds containing at least one defined tetrahedral stereocenter"
    )
    records_with_undefined_stereocenters_only: int = Field(
        ..., description="Compounds with tetrahedral stereocenters where none are defined"
    )
    records_with_defined_double_bond_stereochemistry: Optional[int] = Field(
        default=None,
        description=(
            "Count of compound records containing at least one double bond with defined E/Z stereochemistry. "
            "Represents record count, distinct from total individual stereogenic double bonds."
        ),
    )
    records_with_defined_geometric_stereocenters: Optional[int] = Field(
        default=None,
        description="Backward-compatible alias for records_with_defined_double_bond_stereochemistry",
    )

    @model_validator(mode="before")
    @classmethod
    def sync_double_bond_stereochemistry_terminology(cls, data: Any) -> Any:
        """Ensure both descriptive name and backward-compatible alias are consistently populated."""
        if isinstance(data, dict):
            val = data.get("records_with_defined_double_bond_stereochemistry")
            legacy_val = data.get("records_with_defined_geometric_stereocenters")
            if val is None and legacy_val is not None:
                data["records_with_defined_double_bond_stereochemistry"] = legacy_val
            elif val is not None and legacy_val is None:
                data["records_with_defined_geometric_stereocenters"] = val
        return data


class DuplicateDiscrepancyDetailSchema(BaseModel):
    """Detailed record of a duplicate group exhibiting affinity variance."""

    duplicate_group_id: str = Field(..., description="Short identifier for duplicate group")
    structure_hash: str = Field(..., description="SHA-256 hash of standardized parent structure")
    standardized_smiles: str = Field(..., description="Standardized canonical isomeric SMILES")
    replicate_count: int = Field(..., description="Total records in duplicate group")
    eligible_exact_count: int = Field(..., description="Exact measurement replicates")
    chembl_ids: List[str] = Field(..., description="ChEMBL compound identifiers")
    ic50_nm_values: List[float] = Field(..., description="Replicate IC50 values in nM")
    pic50_values: List[float] = Field(..., description="Replicate calculated pIC50 values")
    fold_range: float = Field(..., description="Ratio of maximum to minimum IC50")
    delta_pic50: float = Field(..., description="Difference between maximum and minimum pIC50")
    variance_screening_tier: str = Field(..., description="Classification tier for affinity variance")


class DuplicateStructureAuditSchema(BaseModel):
    """Audit of duplicate parent structures and bioactivity variance screening."""

    unique_standardized_parent_structures: int = Field(
        ..., description="Number of unique standardized chemical graphs"
    )
    unique_duplicate_parent_structures: int = Field(
        ..., description="Number of parent structures appearing multiple times"
    )
    total_records_in_duplicate_groups: int = Field(
        ..., description="Total records belonging to duplicate structure groups"
    )
    duplicate_variance_thresholds_applied: Dict[str, float] = Field(
        ..., description="Screening threshold configuration"
    )
    duplicate_groups_by_variance_tier: Dict[str, int] = Field(
        ..., description="Distribution of duplicate groups across variance tiers"
    )
    substantial_discrepancy_count: int = Field(
        ..., description="Number of duplicate groups with substantial discrepancy (>10x fold-range)"
    )
    substantial_discrepancy_details: List[DuplicateDiscrepancyDetailSchema] = Field(
        default_factory=list,
        description="Detailed listings for duplicate groups with substantial discrepancy",
    )


class BioactivityDistributionMetricsSchema(BaseModel):
    """Empirical distribution statistics for model-ready IC50 and pIC50."""

    statistics_ic50_nM_model_ready: Dict[str, float] = Field(
        ..., description="Seven-point distribution for model-ready IC50 in nM"
    )
    statistics_calculated_pIC50_model_ready: Dict[str, float] = Field(
        ..., description="Seven-point distribution for model-ready calculated pIC50"
    )


class PreprocessingReportResponse(BaseModel):
    """
    Comprehensive scientific audit report from dataset preprocessing.

    Contains complete provenance, data reconciliation, stereochemistry audit,
    duplicate structure screening, and bioactivity distributions.
    """

    provenance_and_metadata: ProvenanceMetadataSchema
    dataset_reconciliation: DatasetReconciliationSchema
    stereochemistry_audit: StereochemistryAuditSchema
    duplicate_structure_audit: DuplicateStructureAuditSchema
    bioactivity_distribution_metrics: BioactivityDistributionMetricsSchema

