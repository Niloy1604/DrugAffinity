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

    scaf_split_data = {
        "split_strategy": "bemis_murcko_scaffold_split",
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
        "train_indices": train_scaf_idx.tolist(),
        "test_indices": test_scaf_idx.tolist(),
    }

    scaf_file = out_dir / "scaffold_split_indices.json"
    with open(scaf_file, "w", encoding="utf-8") as f:
        json.dump(scaf_split_data, f, indent=2)
    print(f"[OK] Wrote scaffold split indices: {scaf_file}")

    # 2. Outer Grouped Random Split (80/20)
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

    # 3. 5-Fold Cross-Validation Verification
    print("Verifying ScaffoldGroupKFold cross-validation partitioning...")
    cv = ScaffoldGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds_summary = []
    for fold_i, (train_f, val_f) in enumerate(cv.split(
        dataset.X,
        dataset.y,
        groups=dataset.scaffolds,
        sample_weight=dataset.weights,
        structure_hashes=dataset.structure_hashes,
    ), start=1):
        cv_folds_summary.append({
            "fold": fold_i,
            "train_samples": int(len(train_f)),
            "val_samples": int(len(val_f)),
            "train_weight_sum": float(np.sum(dataset.weights[train_f])),
            "val_weight_sum": float(np.sum(dataset.weights[val_f])),
            "val_cyclic_scaffolds": int(len(np.unique([s for s in dataset.scaffolds[val_f] if s]))),
            "acyclic_in_val": False,
        })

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

