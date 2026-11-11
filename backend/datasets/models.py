"""
Pydantic models for dataset management, profiling, and metadata tracking.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class DatasetProfile(BaseModel):
    """
    Validation and profiling report for a compound bioactivity dataset.
    """

    target_id: str = Field(..., description="Target identifier (e.g. 'egfr')")
    filename: str = Field(..., description="Source raw filename")
    total_records: int = Field(..., description="Total number of records in dataset")
    unique_compounds: int = Field(..., description="Number of unique compound IDs")
    duplicate_compound_ids: int = Field(default=0, description="Count of duplicated compound IDs")
    columns: List[str] = Field(..., description="List of columns present in dataset")
    missing_values: Dict[str, int] = Field(default_factory=dict, description="Count of missing values per column")
    units: List[str] = Field(default_factory=list, description="Unique measurement units found")
    ic50_min_nM: Optional[float] = Field(default=None, description="Minimum IC50 value in nM")
    ic50_max_nM: Optional[float] = Field(default=None, description="Maximum IC50 value in nM")
    pic50_min: Optional[float] = Field(default=None, description="Minimum pIC50 value")
    pic50_max: Optional[float] = Field(default=None, description="Maximum pIC50 value")
    valid_rdkit_molecules: int = Field(..., description="Number of SMILES successfully parsed by RDKit")
    invalid_rdkit_molecules: int = Field(default=0, description="Number of SMILES that RDKit failed to parse")
    pic50_consistency_matches: int = Field(..., description="Rows where pIC50 matches 9 - log10(IC50_nM)")
    ingested_at: str = Field(..., description="ISO 8601 timestamp of ingestion")
    is_valid: bool = Field(..., description="Whether dataset meets all ingestion requirements")
    validation_messages: List[str] = Field(default_factory=list, description="Notes, warnings, or errors during validation")
