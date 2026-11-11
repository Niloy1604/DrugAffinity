"""
Pydantic models and schemas for molecular fingerprint configuration and results.
"""

from datetime import datetime, timezone
from enum import Enum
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
    provenance_note: Optional[str] = Field(
        default=None,
        description="Audit provenance and configuration migration notes",
    )


# =============================================================================
# Similarity Screening Models (Plan 3.2)
# =============================================================================

class ReferenceMoleculeValidationError(ValueError):
    """Raised when reference molecule SMILES parsing or standardization fails."""
    pass


class IncompatibleFingerprintConfigError(ValueError):
    """Raised when stored fingerprint configuration is incompatible with reference generator."""
    pass


class ReferenceCompoundInput(BaseModel):
    """
    Input model for specifying a reference compound for similarity screening.
    """

    smiles: str = Field(
        ...,
        description="SMILES string of the reference molecule",
    )
    compound_name: Optional[str] = Field(
        default=None,
        description="Human-readable reference name or identifier (e.g. 'Gefitinib')",
    )
    target_id: str = Field(
        default="egfr",
        description="Target library to screen against (defaults to 'egfr')",
    )


class StandardizedReferenceCompound(BaseModel):
    """
    Scientifically standardized representation of the user-provided reference compound.
    """

    submitted_smiles: str = Field(
        ...,
        description="Original unstandardized SMILES submitted by the user",
    )
    canonical_smiles: str = Field(
        ...,
        description="Canonical SMILES of raw input before standardization",
    )
    standardized_smiles: str = Field(
        ...,
        description="Standardized canonical isomeric SMILES used for fingerprint generation",
    )
    structure_hash: str = Field(
        ...,
        description="64-character SHA-256 hash of the standardized canonical isomeric SMILES",
    )
    compound_name: Optional[str] = Field(
        default=None,
        description="Reference compound name if provided",
    )
    has_chiral_centers: bool = Field(
        default=False,
        description="Whether molecule possesses defined or undefined tetrahedral stereocenters",
    )
    defined_stereocenters_count: int = Field(
        default=0,
        description="Number of defined tetrahedral stereocenters (R/S)",
    )
    undefined_stereocenters_count: int = Field(
        default=0,
        description="Number of undefined tetrahedral stereocenters",
    )
    has_geometric_stereocenters: bool = Field(
        default=False,
        description="Whether molecule possesses double bonds with defined E/Z stereochemistry",
    )
    geometric_stereocenters_count: int = Field(
        default=0,
        description="Number of double bonds with defined E/Z stereochemistry",
    )
    undefined_geometric_stereocenters_count: int = Field(
        default=0,
        description="Number of stereogenic double bonds with unspecified geometry",
    )
    transformations_applied: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Log of standardization transformations applied (e.g. salt stripping, neutralization)",
    )
    standardization_status: str = Field(
        default="SUCCESS",
        description="Preprocessing standardization status",
    )


class SimilaritySearchConfig(BaseModel):
    """
    Search parameters controlling similarity screening output and filtering.
    """

    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional limit on number of top-ranking results returned",
    )
    min_similarity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum Tanimoto similarity threshold (inclusive)",
    )
    exclude_exact_matches: bool = Field(
        default=False,
        description="Whether to exclude exact structural matches (Tanimoto == 1.0 and identical hash)",
    )


class SimilarityRecordDetail(BaseModel):
    """
    Experimental assay record associated with a ranked chemical structure.
    Preserves exact un-averaged measurements, provenance identifiers, and pipeline status.
    """

    record_uid: str = Field(
        ...,
        description="Dataset-version-scoped deterministic SHA-256 record identifier",
    )
    source_record_id: int = Field(
        ...,
        description="Original row index from source dataset",
    )
    molecule_chembl_id: str = Field(
        ...,
        description="ChEMBL compound identifier",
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
        description="Original reported pIC50 value",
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
        description="Preprocessing status for this experimental record",
    )
    is_model_ready: bool = Field(
        ...,
        description="Whether this experimental record meets strict modeling eligibility criteria",
    )
    duplicate_group_id: Optional[str] = Field(
        default=None,
        description="Duplicate structure group identifier if applicable",
    )


class RankedStructureResult(BaseModel):
    """
    An individual unique standardized structure ranked by Tanimoto similarity to the reference.
    """

    rank: int = Field(
        ...,
        ge=1,
        description="Deterministic 1-based rank order (sorted descending by similarity, then structure_hash)",
    )
    structure_hash: str = Field(
        ...,
        description="64-character SHA-256 hash of standardized canonical isomeric SMILES",
    )
    standardized_smiles: str = Field(
        ...,
        description="Standardized canonical isomeric SMILES of target structure",
    )
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Exact unrounded Tanimoto similarity coefficient in [0.0, 1.0]",
    )
    is_exact_match: bool = Field(
        default=False,
        description="True if structure is an exact structural match to the reference (similarity 1.0 and identical hash)",
    )
    fingerprint_status: str = Field(
        default="SUCCESS",
        description="Fingerprint generation status in stored library",
    )
    replicate_count: int = Field(
        ...,
        ge=1,
        description="Number of experimental assay records associated with this structure",
    )
    associated_chembl_ids: List[str] = Field(
        default_factory=list,
        description="List of ChEMBL compound identifiers associated with this parent structure",
    )
    duplicate_group_id: Optional[str] = Field(
        default=None,
        description="Duplicate group identifier if this structure has multiple experimental measurements",
    )
    records: List[SimilarityRecordDetail] = Field(
        default_factory=list,
        description="List of individual experimental assay records associated with this structure",
    )


class SimilarityDistributionSummary(BaseModel):
    """
    Statistical summary of the complete similarity score distribution across the library.
    """

    total_structures_screened: int = Field(
        ...,
        description="Total unique chemical structures screened in target library",
    )
    total_structures_returned: int = Field(
        ...,
        description="Total unique chemical structures returned after filtering",
    )
    exact_matches_found: int = Field(
        ...,
        description="Number of exact structural matches identified in library",
    )
    min_score: float = Field(..., description="Minimum Tanimoto similarity score across library")
    max_score: float = Field(..., description="Maximum Tanimoto similarity score across library")
    mean_score: float = Field(..., description="Mean Tanimoto similarity score across library")
    median_score: float = Field(..., description="Median (50th percentile) Tanimoto similarity score")
    q25_score: float = Field(..., description="25th percentile (Q1) Tanimoto similarity score")
    q75_score: float = Field(..., description="75th percentile (Q3) Tanimoto similarity score")


class SimilarityScreeningResponse(BaseModel):
    """
    Complete response model for a molecular reference similarity screening run.
    """

    target_id: str = Field(..., description="Target library identifier (e.g. 'egfr')")
    reference_compound: StandardizedReferenceCompound = Field(
        ...,
        description="Standardized reference compound representation and metadata",
    )
    fingerprint_config: FingerprintConfig = Field(
        ...,
        description="Fingerprint generator configuration used for screening",
    )
    search_config: SimilaritySearchConfig = Field(
        ...,
        description="Search and filtering parameters applied to this run",
    )
    distribution: SimilarityDistributionSummary = Field(
        ...,
        description="Statistical summary of the complete score distribution across all screened structures",
    )
    results: List[RankedStructureResult] = Field(
        default_factory=list,
        description="Ranked chemical structures with similarity scores and associated experimental records",
    )
    disclaimer: str = Field(
        default=(
            "Tanimoto structural similarity measures topological and 2D chemical fragment resemblance "
            "based on Morgan/ECFP4 fingerprints. It does not measure or predict biological activity, "
            "binding affinity (IC50/pIC50), selectivity, or clinical efficacy."
        ),
        description="Mandatory scientific interpretation guideline",
    )
    execution_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 execution timestamp",
    )
    screening_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Elapsed execution time for similarity computation and ranking in milliseconds",
    )


class MolecularVisualizationError(ValueError):
    """
    Exception raised when molecular depiction rendering or configuration fails.
    """
    pass


class DepictionFormat(str, Enum):
    """
    Supported 2D molecular depiction output formats.
    """
    SVG = "svg"
    PNG = "png"
    BOTH = "both"


class MolecularDrawingConfig(BaseModel):
    """
    Drawing configuration and style parameters for 2D molecular structure depiction.
    """

    width: int = Field(
        default=300,
        ge=50,
        le=2000,
        description="Rendered image width in pixels",
    )
    height: int = Field(
        default=300,
        ge=50,
        le=2000,
        description="Rendered image height in pixels",
    )
    bond_line_width: float = Field(
        default=2.0,
        gt=0.0,
        le=10.0,
        description="Bond line width in pixels",
    )
    font_size: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=100.0,
        description="Atom symbol font size (optional override)",
    )
    atom_indices: bool = Field(
        default=False,
        description="Whether to render atom index numbers",
    )
    show_stereochemistry: bool = Field(
        default=True,
        description="Whether to render stereochemical wedges, dashes, and directional bonds",
    )
    add_chiral_annotations: bool = Field(
        default=True,
        description="Whether to compute and display (R)/(S)/(E)/(Z) stereocenter annotations",
    )
    transparent_background: bool = Field(
        default=False,
        description="Whether image background should be transparent",
    )
    background_color: Optional[str] = Field(
        default=None,
        description="Background color hex code (e.g. '#FFFFFF' or '#F8F9FA') or RGBA",
    )
    legend: Optional[str] = Field(
        default=None,
        description="Optional text legend drawn below the molecule",
    )
    format: DepictionFormat = Field(
        default=DepictionFormat.SVG,
        description="Output image format: 'svg', 'png', or 'both'",
    )


class MolecularDepiction(BaseModel):
    """
    Scientific depiction result for a single chemical structure.
    """

    structure_hash: Optional[str] = Field(
        default=None,
        description="SHA-256 hash of the standardized chemical structure",
    )
    input_smiles: str = Field(
        ...,
        description="Original input SMILES string provided for rendering",
    )
    standardized_smiles: Optional[str] = Field(
        default=None,
        description="Standardized canonical isomeric SMILES representation",
    )
    compound_name: Optional[str] = Field(
        default=None,
        description="Compound name or identifier",
    )
    format: DepictionFormat = Field(
        ...,
        description="Image format(s) generated for this depiction",
    )
    svg_content: Optional[str] = Field(
        default=None,
        description="Rendered SVG XML string content",
    )
    png_base64: Optional[str] = Field(
        default=None,
        description="Rendered PNG encoded as base64 string",
    )
    width: int = Field(
        ...,
        description="Rendered image width in pixels",
    )
    height: int = Field(
        ...,
        description="Rendered image height in pixels",
    )
    status: str = Field(
        default="SUCCESS",
        description="Depiction status ('SUCCESS' or 'ERROR')",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Error description if rendering failed",
    )
    rank: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional similarity ranking position (1-based)",
    )
    similarity_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional Tanimoto similarity score relative to reference",
    )
    is_exact_match: Optional[bool] = Field(
        default=None,
        description="Whether structure is an exact match (Tanimoto 1.0 / identical hash)",
    )


class MolecularDepictionBatch(BaseModel):
    """
    Batch depiction result for multiple chemical structures.
    """

    total_requested: int = Field(
        ...,
        ge=0,
        description="Total molecules requested for depiction",
    )
    total_rendered: int = Field(
        ...,
        ge=0,
        description="Total molecules successfully rendered",
    )
    total_failed: int = Field(
        ...,
        ge=0,
        description="Total molecules that failed rendering",
    )
    depictions: List[MolecularDepiction] = Field(
        default_factory=list,
        description="List of individual molecular depictions in requested order",
    )
    execution_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Total batch rendering execution time in milliseconds",
    )


