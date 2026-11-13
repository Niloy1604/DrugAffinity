"""
DrugAffinity — Machine Learning Module for Bioactivity Prediction.

Provides dataset preparation, feature extraction, Bemis-Murcko scaffold splitting,
custom cross-validation, model training, evaluation, explainability, and inference.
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
]

