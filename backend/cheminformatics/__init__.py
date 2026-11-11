"""
Cheminformatics module for DrugAffinity.

Handles molecular fingerprint generation, stereochemistry-aware vector encoding,
and chemical representation services.
"""

from backend.cheminformatics.models import (
    DepictionFormat,
    FingerprintConfig,
    FingerprintResult,
    IncompatibleFingerprintConfigError,
    MolecularDepiction,
    MolecularDepictionBatch,
    MolecularDrawingConfig,
    MolecularVisualizationError,
    RankedStructureResult,
    RecordStructureMapping,
    ReferenceCompoundInput,
    ReferenceMoleculeValidationError,
    SimilarityDistributionSummary,
    SimilarityRecordDetail,
    SimilarityScreeningResponse,
    SimilaritySearchConfig,
    StandardizedReferenceCompound,
)
from backend.cheminformatics.fingerprints import (
    BaseFingerprintGenerator,
    MorganFingerprintGenerator,
    FingerprintService,
)
from backend.cheminformatics.similarity import SimilarityScreeningService
from backend.cheminformatics.visualization import MolecularVisualizationService

__all__ = [
    "FingerprintConfig",
    "FingerprintResult",
    "RecordStructureMapping",
    "ReferenceCompoundInput",
    "StandardizedReferenceCompound",
    "SimilaritySearchConfig",
    "SimilarityRecordDetail",
    "RankedStructureResult",
    "SimilarityDistributionSummary",
    "SimilarityScreeningResponse",
    "ReferenceMoleculeValidationError",
    "IncompatibleFingerprintConfigError",
    "BaseFingerprintGenerator",
    "MorganFingerprintGenerator",
    "FingerprintService",
    "SimilarityScreeningService",
    "DepictionFormat",
    "MolecularDrawingConfig",
    "MolecularDepiction",
    "MolecularDepictionBatch",
    "MolecularVisualizationError",
    "MolecularVisualizationService",
]

