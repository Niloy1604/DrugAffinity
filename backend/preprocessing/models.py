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
    has_chiral_centers: bool = Field(default=False, description="Whether compound contains defined stereocenters")
    chiral_centers_count: int = Field(default=0, description="Count of stereocenters identified")
    formal_charge_before: Optional[int] = Field(default=None, description="Total formal charge before standardization")
    formal_charge_after: Optional[int] = Field(default=None, description="Total formal charge after standardization")
    error_message: Optional[str] = Field(default=None, description="Descriptive error message if parsing/standardization failed")
