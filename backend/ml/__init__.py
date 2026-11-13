"""
DrugAffinity — Machine Learning Module for Bioactivity Prediction.

Provides dataset preparation, feature extraction, Bemis-Murcko scaffold splitting,
custom cross-validation, model training, evaluation, explainability, domain calibration,
freeze manifest verification, and model artifact serialization.
"""

from backend.ml.dataset import (
    MLDataset,
    load_primary_ml_dataset,
    load_sensitivity_dataset_with_zinc,
    load_consensus_averaged_dataset,
    EXCLUDED_STRUCTURE_HASHES,
    DISCORDANT_DUPLICATE_HASHES,
    ZINC_DICATION_HASH,
    SULFORAPHANE_HASH,
)
from backend.ml.scaffold import (
    ScaffoldGroupKFold,
    extract_bemis_murcko_scaffold,
    scaffold_train_test_split,
    grouped_random_train_test_split,
    inner_scaffold_cv_split,
)
from backend.ml.evaluation import (
    EvaluationMetrics,
    compute_weighted_metrics,
    OperationalPotencyTier,
    assign_potency_tier,
    compute_scaffold_bootstrap_confidence_intervals,
    compute_residual_diagnostics,
)
from backend.ml.domain import (
    ApplicabilityDomain,
    ApplicabilityDomainStatus,
    compute_ensemble_disagreement,
    compute_tanimoto_similarity_matrix,
)
from backend.ml.freeze import (
    PreTestFreezeManifestBuilder,
    compute_file_sha256,
    verify_six_point_provenance,
    EVALUATION_CRITICAL_PATHS,
    APPROVED_ARTIFACT_HASHES,
)
from backend.ml.explainability import (
    compute_cross_validated_mdi,
    compute_structure_cohesive_permutation_importance,
    MorganBitExtractor,
    SCIENTIFIC_DISCLAIMER,
)
from backend.ml.artifacts import (
    ModelArtifactBundle,
    save_model_artifact,
    load_model_artifact,
)

__all__ = [
    "MLDataset",
    "load_primary_ml_dataset",
    "load_sensitivity_dataset_with_zinc",
    "load_consensus_averaged_dataset",
    "EXCLUDED_STRUCTURE_HASHES",
    "DISCORDANT_DUPLICATE_HASHES",
    "ZINC_DICATION_HASH",
    "SULFORAPHANE_HASH",
    "ScaffoldGroupKFold",
    "extract_bemis_murcko_scaffold",
    "scaffold_train_test_split",
    "grouped_random_train_test_split",
    "inner_scaffold_cv_split",
    "EvaluationMetrics",
    "compute_weighted_metrics",
    "OperationalPotencyTier",
    "assign_potency_tier",
    "compute_scaffold_bootstrap_confidence_intervals",
    "compute_residual_diagnostics",
    "ApplicabilityDomain",
    "ApplicabilityDomainStatus",
    "compute_ensemble_disagreement",
    "compute_tanimoto_similarity_matrix",
    "PreTestFreezeManifestBuilder",
    "compute_file_sha256",
    "verify_six_point_provenance",
    "EVALUATION_CRITICAL_PATHS",
    "APPROVED_ARTIFACT_HASHES",
    "compute_cross_validated_mdi",
    "compute_structure_cohesive_permutation_importance",
    "MorganBitExtractor",
    "SCIENTIFIC_DISCLAIMER",
    "ModelArtifactBundle",
    "save_model_artifact",
    "load_model_artifact",
]
