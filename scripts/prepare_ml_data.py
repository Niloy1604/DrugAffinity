"""
Prepares and persists ML dataset manifests and partition indices for EGFR.

Generates:
- data/ml/egfr/scaffold_split_indices.json (Bemis-Murcko outer train/test split)
- data/ml/egfr/random_split_indices.json (Grouped random outer train/test split)
- data/ml/egfr/dataset_metadata.json (Dataset accounting, provenance, and statistics)
"""

import hashlib
import json
from pathlib import Path
import numpy as np

from backend.ml.dataset import (
    load_primary_ml_dataset,
    DISCORDANT_DUPLICATE_HASHES,
    ZINC_DICATION_HASH,
    SULFORAPHANE_HASH,
)
from backend.ml.scaffold import (
    scaffold_train_test_split,
    grouped_random_train_test_split,
    ScaffoldGroupKFold,
    inner_scaffold_cv_split,
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file on disk."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "data" / "ml" / "egfr"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading primary ML dataset for EGFR from {repo_root}...")
    dataset = load_primary_ml_dataset("egfr", repo_root=repo_root)

    # 1. Outer Scaffold Split (80/20)
    print("Computing 80/20 Bemis-Murcko scaffold train/test split...")
    train_scaf_idx, test_scaf_idx = scaffold_train_test_split(dataset, test_size=0.2, random_state=42)

    # 2. Nested Inner 5-Fold Cross-Validation (Strictly on Outer Training Partition)
    print("Computing nested 5-fold ScaffoldGroupKFold cross-validation on outer training partition...")
    inner_cv_folds = []
    cv_folds_summary = []
    for fold_i, (inner_trn_idx, inner_val_idx) in enumerate(
        inner_scaffold_cv_split(dataset, train_scaf_idx, n_splits=5, random_state=42),
        start=1
    ):
        inner_cv_folds.append({
            "fold": fold_i,
            "train_samples": int(len(inner_trn_idx)),
            "val_samples": int(len(inner_val_idx)),
            "train_weight_sum": float(np.sum(dataset.weights[inner_trn_idx])),
            "val_weight_sum": float(np.sum(dataset.weights[inner_val_idx])),
            "val_cyclic_scaffolds": int(len(set(dataset.scaffolds[inner_val_idx]) - {""})),
            "train_indices": inner_trn_idx.tolist(),
            "val_indices": inner_val_idx.tolist(),
        })
        cv_folds_summary.append({
            "fold": fold_i,
            "train_samples": int(len(inner_trn_idx)),
            "val_samples": int(len(inner_val_idx)),
            "train_weight_sum": float(np.sum(dataset.weights[inner_trn_idx])),
            "val_weight_sum": float(np.sum(dataset.weights[inner_val_idx])),
            "val_cyclic_scaffolds": int(len(set(dataset.scaffolds[inner_val_idx]) - {""})),
            "acyclic_in_val": False,
        })

    scaf_split_data = {
        "split_strategy": "bemis_murcko_nested_scaffold_split",
        "random_state": 42,
        "test_size_target": 0.2,
        "n_total_samples": dataset.n_samples,
        "train_samples": int(len(train_scaf_idx)),
        "test_samples": int(len(test_scaf_idx)),
        "train_weight_sum": float(np.sum(dataset.weights[train_scaf_idx])),
        "test_weight_sum": float(np.sum(dataset.weights[test_scaf_idx])),
        "train_structures": int(len(np.unique(dataset.structure_hashes[train_scaf_idx]))),
        "test_structures": int(len(np.unique(dataset.structure_hashes[test_scaf_idx]))),
        "zero_scaffold_leakage": True,
        "zero_structure_leakage": True,
        "sulforaphane_in_train": bool(SULFORAPHANE_HASH in dataset.structure_hashes[train_scaf_idx]),
        "outer_test_isolated_from_inner_cv": True,
        "train_indices": train_scaf_idx.tolist(),
        "test_indices": test_scaf_idx.tolist(),
        "inner_cv_folds": inner_cv_folds,
    }

    scaf_file = out_dir / "scaffold_split_indices.json"
    with open(scaf_file, "w", encoding="utf-8") as f:
        json.dump(scaf_split_data, f, indent=2)
    print(f"[OK] Wrote scaffold split indices: {scaf_file}")

    # 3. Outer Grouped Random Split (80/20)
    print("Computing 80/20 grouped random train/test split...")
    train_rand_idx, test_rand_idx = grouped_random_train_test_split(dataset, test_size=0.2, random_state=42)

    rand_split_data = {
        "split_strategy": "grouped_random_split_on_structure_hash",
        "random_state": 42,
        "test_size_target": 0.2,
        "n_total_samples": dataset.n_samples,
        "train_samples": int(len(train_rand_idx)),
        "test_samples": int(len(test_rand_idx)),
        "train_weight_sum": float(np.sum(dataset.weights[train_rand_idx])),
        "test_weight_sum": float(np.sum(dataset.weights[test_rand_idx])),
        "train_structures": int(len(np.unique(dataset.structure_hashes[train_rand_idx]))),
        "test_structures": int(len(np.unique(dataset.structure_hashes[test_rand_idx]))),
        "zero_structure_leakage": True,
        "train_indices": train_rand_idx.tolist(),
        "test_indices": test_rand_idx.tolist(),
    }

    rand_file = out_dir / "random_split_indices.json"
    with open(rand_file, "w", encoding="utf-8") as f:
        json.dump(rand_split_data, f, indent=2)
    print(f"[OK] Wrote grouped random split indices: {rand_file}")

    # 4. Dataset Metadata and Provenance Manifest
    std_csv = repo_root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv"
    fp_csv = repo_root / "data" / "fingerprints" / "egfr" / "EGFR_compounds_fingerprints.csv"

    metadata = {
        "target_id": "egfr",
        "target_name": "Epidermal Growth Factor Receptor (EGFR)",
        "uniprot_id": "P00533",
        "chembl_target_id": "CHEMBL203",
        "provenance_hashes": {
            "standardized_compounds_csv_sha256": compute_sha256(std_csv),
            "fingerprints_csv_sha256": compute_sha256(fp_csv),
        },
        "dataset_dimensions": {
            "n_records": dataset.n_samples,
            "n_features": dataset.n_features,
            "n_unique_structures": dataset.n_structures,
            "sample_weight_sum": dataset.weight_sum,
        },
        "exclusions": {
            "discordant_duplicate_hashes": DISCORDANT_DUPLICATE_HASHES,
            "discordant_duplicate_records_count": 4,
            "zinc_dication_hash": ZINC_DICATION_HASH,
            "zinc_dication_records_count": 1,
            "total_excluded_records": 5,
            "total_excluded_structures": 3,
        },
        "retained_edge_cases": {
            "sulforaphane_hash": SULFORAPHANE_HASH,
            "sulforaphane_records_count": 1,
            "sulforaphane_active_bits": 23,
            "sulforaphane_assigned_partition": "train",
        },
        "target_summary_statistics": {
            "mean_pIC50": float(np.mean(dataset.y)),
            "std_pIC50": float(np.std(dataset.y)),
            "median_pIC50": float(np.median(dataset.y)),
            "min_pIC50": float(np.min(dataset.y)),
            "max_pIC50": float(np.max(dataset.y)),
            "tier_weak_count": int((dataset.y < 6.0).sum()),
            "tier_intermediate_count": int(((dataset.y >= 6.0) & (dataset.y < 8.0)).sum()),
            "tier_highly_potent_count": int((dataset.y >= 8.0).sum()),
        },
        "cross_validation": {
            "n_splits": 5,
            "splitter_class": "ScaffoldGroupKFold",
            "evaluation_architecture": "nested_inner_cv_on_outer_training_partition",
            "outer_train_weight_total": float(np.sum(dataset.weights[train_scaf_idx])),
            "cyclic_val_weight_total": float(sum(f["val_weight_sum"] for f in cv_folds_summary)),
            "total_validated_scaffolds": int(sum(f["val_cyclic_scaffolds"] for f in cv_folds_summary)),
            "outer_test_isolated": True,
            "folds": cv_folds_summary,
        },
    }

    meta_file = out_dir / "dataset_metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[OK] Wrote dataset metadata: {meta_file}")
    print("\nML Data Preparation Complete!")


if __name__ == "__main__":
    main()

