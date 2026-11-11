"""
Pydantic models and schemas for molecular fingerprint configuration and results.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import rdkit


class FingerprintConfig(BaseModel):
    """
    Centrally managed configuration for molecular fingerprint generation.
    Enforces explicit parameters, reproducibility, and version tracking.
    """

    algorithm: str = Field(
        default="Morgan",
        description="Fingerprint algorithm family (e.g. 'Morgan')",
    )
    sub_type: str = Field(
        default="ECFP4",
        description="Fingerprint subtype / notation (radius 2 corresponds to diameter 4 / ECFP4)",
    )
    radius: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Morgan neighborhood radius (2 for ECFP4)",
    )
    n_bits: int = Field(
        default=2048,
        ge=64,
        le=16384,
        description="Fixed bit vector length (2048 bits)",
    )
    include_chirality: bool = Field(
        default=True,
        description="Whether to incorporate tetrahedral and geometric stereochemistry into bit hashing",
    )
    toolkit: str = Field(
        default="RDKit",
        description="Cheminformatics library used for generation",
    )
    rdkit_version: str = Field(
        default_factory=lambda: str(rdkit.__version__),
        description="Exact RDKit version active at runtime",
    )
    use_bond_types: bool = Field(
        default=True,
        description="Whether bond types are included as part of default bond invariants",
    )
    count_simulation: bool = Field(
        default=False,
        description="Whether to use count simulation for binary fingerprint",
    )
    include_ring_membership: bool = Field(
        default=True,
        description="Whether to include ring membership in atom invariants",
    )


class RecordStructureMapping(BaseModel):
    """
    Mapping model linking an individual experimental assay record to its parent standardized structure.
    Preserves experimental measurement independence, source row identification, deterministic provenance,
    and pipeline status.
    """

    record_uid: str = Field(
        ...,
        description="Dataset-version-scoped deterministic SHA-256 hash derived from source_dataset_sha256 and source_row_index",
    )
    source_record_id: int = Field(
        ...,
        description="Original row index or identifier from raw/standardized dataset",
    )
    source_row_index: int = Field(
        ...,
        description="Zero-based row index in the source standardized dataset",
    )
    molecule_chembl_id: str = Field(
        ...,
        description="ChEMBL molecule identifier",
    )
    standardized_structure_hash: str = Field(
        ...,
        description="SHA-256 hash of standardized parent structure",
    )
    original_IC50: Optional[float] = Field(
        default=None,
        description="Original experimental IC50 value before unit harmonization",
    )
    original_units: Optional[str] = Field(
        default=None,
        description="Original measurement units (e.g. nM, uM)",
    )
    measurement_relation: Optional[str] = Field(
        default=None,
        description="Measurement qualifier (e.g. '=', '<', '>')",
    )
    original_pIC50: Optional[float] = Field(
        default=None,
        description="Original reported pIC50 value if present in source",
    )
    IC50_nM: Optional[float] = Field(
        default=None,
        description="Harmonized IC50 measurement in nM",
    )
    calculated_pIC50: Optional[float] = Field(
        default=None,
        description="Calculated pIC50 value (-log10(M))",
    )
    pipeline_status: str = Field(
        ...,
        description="Preprocessing status for this individual experimental record",
    )
    is_model_ready: bool = Field(
        ...,
        description="Whether this experimental record meets strict modeling eligibility criteria",
    )
    duplicate_group_id: Optional[str] = Field(
        default=None,
        description="Group identifier for duplicate structures, if applicable",
    )


class FingerprintResult(BaseModel):
    """
    Representation of an individual molecular fingerprint for a unique parent structure.
    """

    structure_hash: str = Field(
        ...,
        description="SHA-256 hash of standardized canonical isomeric SMILES",
    )
    standardized_smiles: str = Field(
        ...,
        description="Standardized canonical isomeric SMILES representation",
    )
    bit_count_on: int = Field(
        ...,
        ge=0,
        description="Number of non-zero active bits in fingerprint",
    )
    on_bits: List[int] = Field(
        default_factory=list,
        description="Sorted list of active bit indices",
    )
    fp_bytes_b64: str = Field(
        ...,
        description="Base64-encoded native RDKit binary text representation for exact reconstruction",
    )
    associated_chembl_ids: List[str] = Field(
        default_factory=list,
        description="List of ChEMBL compound IDs associated with this standardized parent structure",
    )
    replicate_count: int = Field(
        default=1,
        ge=1,
        description="Number of experimental assay records associated with this structure",
    )
    status: str = Field(
        default="SUCCESS",
        description="Generation status: SUCCESS or FAILED",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Descriptive error message if fingerprint generation failed",
    )


class FingerprintDatasetSummary(BaseModel):
    """
    Audit metadata for a dataset fingerprinting execution.
    """

    target_id: str = Field(..., description="Target identifier (e.g. 'egfr')")
    source_dataset_name: str = Field(..., description="Name of source standardized dataset")
    total_input_records: int = Field(..., description="Total input experimental records in dataset")
    unique_structures_fingerprinted: int = Field(..., description="Total unique parent structures fingerprinted")
    duplicate_structure_groups_mapped: int = Field(..., description="Number of duplicate parent structure groups")
    failed_fingerprint_count: int = Field(default=0, description="Count of structures that failed fingerprinting")
    config: FingerprintConfig = Field(..., description="Fingerprint generator configuration")
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 execution timestamp",
    )
    storage_path: Optional[str] = Field(
        default=None,
        description="Relative storage path of serialized fingerprint artifact",
    )

