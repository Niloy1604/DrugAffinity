"""
Pydantic schemas for molecular preprocessing, standardization results, and transformation logs.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StandardizationStatus(str, Enum):
    """Execution status for molecular structure standardization."""

    SUCCESS = "SUCCESS"
    SUCCESS_WITH_CHANGES = "SUCCESS_WITH_CHANGES"
    WARNING_AMBIGUOUS_FRAGMENTS = "WARNING_AMBIGUOUS_FRAGMENTS"
    FAILED_INVALID_SMILES = "FAILED_INVALID_SMILES"
    FAILED_VALENCE_ERROR = "FAILED_VALENCE_ERROR"


class ActivityValidationStatus(str, Enum):
    """Validation classification for an experimental bioactivity record."""

    VALID = "VALID"
    VALID_WITH_WARNING = "VALID_WITH_WARNING"
    INVALID_MISSING_VALUE = "INVALID_MISSING_VALUE"
    INVALID_NON_NUMERIC_VALUE = "INVALID_NON_NUMERIC_VALUE"
    INVALID_NON_POSITIVE_VALUE = "INVALID_NON_POSITIVE_VALUE"
    INVALID_UNSUPPORTED_UNIT = "INVALID_UNSUPPORTED_UNIT"
    INVALID_INCOMPATIBLE_ACTIVITY_TYPE = "INVALID_INCOMPATIBLE_ACTIVITY_TYPE"
    INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING = (
        "INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING"
    )


class ActivityWarningType(str, Enum):
    """Standardized warning labels for bioactivity validation."""

    WARNING_PIC50_DISCREPANCY = "WARNING_PIC50_DISCREPANCY"
    WARNING_CALCULATED_PIC50_ONLY = "WARNING_CALCULATED_PIC50_ONLY"
    WARNING_EXTREME_HIGH_POTENCY = "WARNING_EXTREME_HIGH_POTENCY"
    WARNING_EXTREME_LOW_POTENCY = "WARNING_EXTREME_LOW_POTENCY"


class PipelineRecordStatus(str, Enum):
    """Composite pipeline validation status for an individual compound record."""

    READY_FOR_MODELING = "READY_FOR_MODELING"
    READY_WITH_WARNINGS = "READY_WITH_WARNINGS"
    EXCLUDED_CENSORED_ACTIVITY = "EXCLUDED_CENSORED_ACTIVITY"
    EXCLUDED_INVALID_ACTIVITY = "EXCLUDED_INVALID_ACTIVITY"
    EXCLUDED_INVALID_STRUCTURE = "EXCLUDED_INVALID_STRUCTURE"
    EXCLUDED_FAILED_BOTH = "EXCLUDED_FAILED_BOTH"


class DuplicateVarianceTier(str, Enum):
    """Screening classification for affinity variance across duplicate parent structures."""

    NONE = "NONE"
    LOW_VARIATION = "LOW_VARIATION"
    MODERATE_VARIATION = "MODERATE_VARIATION"
    SUBSTANTIAL_DISCREPANCY = "SUBSTANTIAL_DISCREPANCY"
    INSUFFICIENT_EXACT_DATA = "INSUFFICIENT_EXACT_DATA"


class ActivityRecordResult(BaseModel):
    """Structured result of bioactivity unit conversion and validation."""

    activity_type: str = Field(
        default="IC50", description="Activity assay type (e.g. IC50, Ki, Kd)"
    )
    original_measurement_text: Optional[str] = Field(
        default=None, description="Raw measurement text as string"
    )
    measurement_relation: str = Field(
        default="=", description="Qualifier relation: =, >, <, >=, <=, ~"
    )
    original_ic50: Optional[float] = Field(
        default=None, description="Extracted original IC50 numeric value"
    )
    original_units: Optional[str] = Field(
        default=None, description="Original measurement unit string"
    )
    original_pic50: Optional[float] = Field(
        default=None, description="Reported pIC50 value if present"
    )
    ic50_nm: Optional[float] = Field(
        default=None, description="Harmonized IC50 in nanomolar (nM)"
    )
    calculated_pic50: Optional[float] = Field(
        default=None, description="Calculated pIC50: 9 - log10(IC50_nM)"
    )
    pic50_difference: Optional[float] = Field(
        default=None,
        description="Absolute difference between reported and calculated pIC50",
    )
    status: ActivityValidationStatus = Field(
        ..., description="Validation status classification"
    )
    errors: List[str] = Field(
        default_factory=list, description="List of blocking validation error messages"
    )
    warnings: List[str] = Field(
        default_factory=list, description="List of non-blocking warning messages"
    )


class TransformationRecord(BaseModel):
    """Detailed record of a specific chemical graph modification."""

    step: str = Field(..., description="Name of standardization stage (e.g. 'salt_stripping', 'charge_normalization')")
    description: str = Field(..., description="Human-readable explanation of transformation")
    details: Dict[str, Any] = Field(default_factory=dict, description="Structured parameters and delta metrics")


class CleanedMoleculeResult(BaseModel):
    """Comprehensive result of standardizing an individual compound."""

    original_smiles: str = Field(..., description="Raw input SMILES string exactly as provided")
    canonical_smiles: Optional[str] = Field(default=None, description="Canonical SMILES of raw structure before modifications")
    standardized_smiles: Optional[str] = Field(default=None, description="Standardized canonical isomeric SMILES")
    structure_hash: Optional[str] = Field(default=None, description="SHA-256 hash of standardized isomeric SMILES")
    status: StandardizationStatus = Field(..., description="Overall standardization status")
    transformations_applied: List[TransformationRecord] = Field(default_factory=list, description="Audit log of modifications")
    removed_fragments: List[str] = Field(default_factory=list, description="SMILES of disconnected fragments removed (e.g. salts/solvents)")
    has_chiral_centers: bool = Field(default=False, description="Whether compound contains defined stereocenters (deprecated alias)")
    chiral_centers_count: int = Field(default=0, description="Total tetrahedral stereocenters identified (deprecated alias)")
    has_potential_stereocenters: bool = Field(default=False, description="Whether molecule contains any potential tetrahedral stereocenters")
    defined_stereocenters_count: int = Field(default=0, description="Count of stereocenters with explicitly defined R/S stereochemistry")
    undefined_stereocenters_count: int = Field(default=0, description="Count of stereocenters with undefined/unassigned stereochemistry")
    has_geometric_stereocenters: bool = Field(default=False, description="Whether molecule contains defined E/Z or cis/trans double bonds")
    geometric_stereocenters_count: int = Field(default=0, description="Count of defined geometric E/Z stereocenters")
    undefined_geometric_stereocenters_count: int = Field(default=0, description="Count of stereogenic double bonds with unspecified geometry")
    formal_charge_before: Optional[int] = Field(default=None, description="Total formal charge before standardization")
    formal_charge_after: Optional[int] = Field(default=None, description="Total formal charge after standardization")
    error_message: Optional[str] = Field(default=None, description="Descriptive error message if parsing/standardization failed")

