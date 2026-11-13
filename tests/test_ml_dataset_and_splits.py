"""
Tests for Plan 4.2: Machine Learning Dataset Preparation, Sample Weighting,
and Bemis-Murcko Scaffold Splitting.

Verifies:
1. Primary ML dataset dimensions, dtypes, and structure-aware sample weights.
2. Exact exclusion of zinc dication and discordant duplicates from primary dataset.
3. Retention of acyclic Sulforaphane with valid Morgan bit count.
4. Correctness of sensitivity dataset loaders (zinc inclusion, consensus averaging).
5. Deterministic Bemis-Murcko scaffold extraction and acyclic molecule handling.
6. Zero scaffold and zero structure leakage in 80/20 outer scaffold split.
7. Custom ScaffoldGroupKFold: 5 folds, disjoint validation scaffolds and structures,
   balanced fold weights, and exclusion of Sulforaphane from validation scoring.
8. Grouped random split property verification.
9. Persisted JSON manifest integrity in data/ml/egfr/.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from backend.ml.dataset import (
    load_primary_ml_dataset,
    load_sensitivity_dataset_with_zinc,
    load_consensus_averaged_dataset,
    MLDataset
)
from backend.ml.scaffold import (
    extract_bemis_murcko_scaffold,
    scaffold_train_test_split,
    grouped_random_train_test_split,
    ScaffoldGroupKFold
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def primary_dataset() -> MLDataset:
    return load_primary_ml_dataset(PROJECT_ROOT)


# ============================================================================
# 1. Primary Dataset Dimensions & Types
# ============================================================================

def test_primary_dataset_dimensions(primary_dataset: MLDataset):
    ds = primary_dataset
    assert ds.X.shape == (5563, 2048), f"Expected (5563, 2048), got {ds.X.shape}"
    assert ds.X.dtype == np.uint8, f"Expected uint8 dtype, got {ds.X.dtype}"
    assert ds.y.shape == (5563,), f"Expected (5563,), got {ds.y.shape}"
    assert ds.y.dtype == np.float64, f"Expected float64 dtype, got {ds.y.dtype}"
    assert ds.weights.shape == (5563,), f"Expected (5563,), got {ds.weights.shape}"
    assert len(ds.structure_hashes) == 5563
    assert len(ds.scaffolds) == 5563
    assert len(ds.molecule_ids) == 5563
    assert len(set(ds.scaffolds) - {""}) == 1914, "Expected exactly 1,914 unique cyclic Bemis-Murcko scaffolds"


def test_primary_dataset_binary_features(primary_dataset: MLDataset):
    ds = primary_dataset
    unique_vals = np.unique(ds.X)
    assert set(unique_vals).issubset({0, 1}), f"Non-binary values in X: {unique_vals}"


def test_primary_dataset_potency_range(primary_dataset: MLDataset):
    ds = primary_dataset
    assert np.isclose(ds.y.min(), 1.60205999, atol=1e-4)
    assert np.isclose(ds.y.max(), 11.52287875, atol=1e-4)
    assert 6.65 < ds.y.mean() < 6.66


# ============================================================================
# 2. Structure-Aware Sample Weighting & Invariants
# ============================================================================

def test_structure_aware_sample_weights(primary_dataset: MLDataset):
    ds = primary_dataset
    # Aggregate sum of weights must equal the number of unique structures
    n_unique_structs = len(set(ds.structure_hashes))
    assert n_unique_structs == 5528
    assert np.isclose(ds.weights.sum(), 5528.0, atol=1e-5)

    # Every unique structure must sum to exactly 1.0
    weights_by_hash = {}
    for h, w in zip(ds.structure_hashes, ds.weights):
        weights_by_hash[h] = weights_by_hash.get(h, 0.0) + w

    for h, total_w in weights_by_hash.items():
        assert np.isclose(total_w, 1.0, atol=1e-5), f"Structure {h} weight sum is {total_w}, expected 1.0"

    # Single-record structures have w == 1.0; duplicates have w < 1.0
    single_records = ds.weights == 1.0
    assert single_records.sum() == 5493  # 5528 - 35 = 5493 single-record structures
    duplicate_records = ds.weights < 1.0
    assert duplicate_records.sum() == 70   # 35 pairs = 70 duplicate records


# ============================================================================
# 3. Exact Exclusions and Edge Cases
# ============================================================================

def test_exclusions_and_retained_edge_cases(primary_dataset: MLDataset):
    ds = primary_dataset
    discordant_hashes = {
        "f4b877127ce4b7d8ea0abbe1c8f4ce043783ece1ae88204a5d379d224fc03389",
        "54742dcd53e7a3a4a2fb556b3d64375784c09ca708f21b15d99afd4a1117b049"
    }
    zinc_hash = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"
    sulforaphane_hash = "9233d629f7b049d25379d72efe09981803c214fdc1661867920888f6c5f8103e"

    current_hashes = set(ds.structure_hashes)

    # Exclusions
    for dh in discordant_hashes:
        assert dh not in current_hashes, f"Discordant duplicate {dh} should be excluded from primary dataset"
    assert zinc_hash not in current_hashes, "Zinc dication should be excluded from primary dataset"

    # Retained edge case
    assert sulforaphane_hash in current_hashes, "Sulforaphane must be retained in primary dataset"

    # Verify Sulforaphane properties
    s_idx = [i for i, h in enumerate(ds.structure_hashes) if h == sulforaphane_hash][0]
    assert ds.molecule_ids[s_idx] == "CHEMBL48802"
    assert ds.scaffolds[s_idx] == "", "Sulforaphane must have empty scaffold"
    assert ds.X[s_idx].sum() == 23, "Sulforaphane must have exactly 23 active Morgan bits"
    assert ds.weights[s_idx] == 1.0, "Sulforaphane is a single-record structure with weight 1.0"


# ============================================================================
# 4. Sensitivity Dataset Loaders
# ============================================================================

def test_sensitivity_dataset_with_zinc():
    ds_zinc = load_sensitivity_dataset_with_zinc(PROJECT_ROOT)
    assert ds_zinc.X.shape == (5564, 2048)
    assert ds_zinc.y.shape == (5564,)
    assert np.isclose(ds_zinc.weights.sum(), 5529.0)
    assert len(set(ds_zinc.structure_hashes)) == 5529

    zinc_hash = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"
    assert zinc_hash in set(ds_zinc.structure_hashes)
    z_idx = [i for i, h in enumerate(ds_zinc.structure_hashes) if h == zinc_hash][0]
    assert ds_zinc.X[z_idx].sum() == 1, "Zinc dication has exactly 1 active bit"


def test_consensus_averaged_dataset():
    ds_cons = load_consensus_averaged_dataset(PROJECT_ROOT)
    assert ds_cons.X.shape == (5528, 2048)
    assert ds_cons.y.shape == (5528,)
    assert np.all(ds_cons.weights == 1.0)
    assert len(set(ds_cons.structure_hashes)) == 5528


# ============================================================================
# 5. Bemis-Murcko Scaffold Extraction
# ============================================================================

def test_bemis_murcko_scaffold_extraction():
    # Benzene
    assert extract_bemis_murcko_scaffold("c1ccccc1") == "c1ccccc1"
    # Toluene -> Benzene core
    assert extract_bemis_murcko_scaffold("Cc1ccccc1") == "c1ccccc1"
    # Acyclic ethane -> empty string
    assert extract_bemis_murcko_scaffold("CC") == ""
    # Sulforaphane -> empty string
    assert extract_bemis_murcko_scaffold("CS(=O)CCCCN=C=S") == ""
    # Zinc dication -> empty string
    assert extract_bemis_murcko_scaffold("[Zn+2]") == ""
    # Invalid SMILES -> empty string
    assert extract_bemis_murcko_scaffold("invalid_smiles") == ""


# ============================================================================
# 6. Outer Scaffold Train/Test Split (80/20)
# ============================================================================

def test_outer_scaffold_split_leakage_and_invariants(primary_dataset: MLDataset):
    ds = primary_dataset
    train_idx, test_idx = scaffold_train_test_split(ds, test_size=0.2, random_state=42)

    assert len(train_idx) + len(test_idx) == len(ds)
    assert len(set(train_idx).intersection(set(test_idx))) == 0

    # 1. Zero non-empty scaffold overlap
    train_scaffolds = set(ds.scaffolds[train_idx]) - {""}
    test_scaffolds = set(ds.scaffolds[test_idx]) - {""}
    assert len(train_scaffolds.intersection(test_scaffolds)) == 0, "Non-empty scaffold leaked between train and test!"
    assert len(train_scaffolds) == 1676, f"Expected 1,676 train scaffolds, got {len(train_scaffolds)}"
    assert len(test_scaffolds) == 238, f"Expected 238 test scaffolds, got {len(test_scaffolds)}"
    assert len(train_scaffolds) + len(test_scaffolds) == 1914, "Scaffold partition sum must equal 1,914"

    # 2. Zero structure leakage
    train_hashes = set(ds.structure_hashes[train_idx])
    test_hashes = set(ds.structure_hashes[test_idx])
    assert len(train_hashes.intersection(test_hashes)) == 0, "Structure leaked between train and test!"

    # 3. Duplicate record cohesion
    struct_to_parts = {}
    for idx in train_idx:
        struct_to_parts.setdefault(ds.structure_hashes[idx], set()).add("train")
    for idx in test_idx:
        struct_to_parts.setdefault(ds.structure_hashes[idx], set()).add("test")
    for h, parts in struct_to_parts.items():
        assert len(parts) == 1, f"Structure {h} split across partitions: {parts}"

    # 4. Sulforaphane placement
    sulforaphane_hash = "9233d629f7b049d25379d72efe09981803c214fdc1661867920888f6c5f8103e"
    assert sulforaphane_hash in train_hashes, "Sulforaphane must be in train partition"
    assert sulforaphane_hash not in test_hashes, "Sulforaphane must not be in test partition"

    # 5. Weight balance (~80% train, ~20% test)
    train_weight = ds.weights[train_idx].sum()
    test_weight = ds.weights[test_idx].sum()
    assert np.isclose(train_weight + test_weight, 5528.0)
    assert 0.78 < (train_weight / 5528.0) < 0.82
    assert 0.18 < (test_weight / 5528.0) < 0.22


# ============================================================================
# 7. ScaffoldGroupKFold Cross-Validation
# ============================================================================

def test_scaffold_group_kfold(primary_dataset: MLDataset):
    ds = primary_dataset
    cv = ScaffoldGroupKFold(n_splits=5, shuffle=True, random_state=42)

    val_scaffolds_list = []
    val_hashes_list = []
    sulforaphane_hash = "9233d629f7b049d25379d72efe09981803c214fdc1661867920888f6c5f8103e"

    splits = list(cv.split(ds.X, ds.y, groups=ds.scaffolds, sample_weight=ds.weights, structure_hashes=ds.structure_hashes))
    assert len(splits) == 5

    total_val_records = 0
    total_val_weight = 0.0

    for fold_idx, (trn_idx, val_idx) in enumerate(splits, start=1):
        # 1. No overlap between train and val within fold
        assert len(set(trn_idx).intersection(set(val_idx))) == 0

        val_scaffolds = set(ds.scaffolds[val_idx])
        val_hashes = set(ds.structure_hashes[val_idx])
        trn_hashes = set(ds.structure_hashes[trn_idx])

        # 2. Sulforaphane excluded from validation
        assert "" not in val_scaffolds, f"Fold {fold_idx}: Acyclic scaffold in validation set!"
        assert sulforaphane_hash not in val_hashes, f"Fold {fold_idx}: Sulforaphane in validation set!"
        assert sulforaphane_hash in trn_hashes, f"Fold {fold_idx}: Sulforaphane must be in training fit fold!"

        # 3. Zero structure leakage within fold
        assert len(trn_hashes.intersection(val_hashes)) == 0, f"Fold {fold_idx}: Structure leakage!"

        val_scaffolds_list.append(val_scaffolds)
        val_hashes_list.append(val_hashes)

        total_val_records += len(val_idx)
        val_weight = ds.weights[val_idx].sum()
        total_val_weight += val_weight

        # Each fold weight should be balanced near 1105.6
        assert 1050.0 <= val_weight <= 1150.0, f"Fold {fold_idx} weight {val_weight} outside expected range"

    # 4. Disjoint validation scaffolds and structures across folds
    for i in range(5):
        for j in range(i + 1, 5):
            scaff_inter = val_scaffolds_list[i].intersection(val_scaffolds_list[j])
            assert len(scaff_inter) == 0, f"Scaffolds leaked between Fold {i+1} and {j+1}: {scaff_inter}"
            hash_inter = val_hashes_list[i].intersection(val_hashes_list[j])
            assert len(hash_inter) == 0, f"Structures leaked between Fold {i+1} and {j+1}: {hash_inter}"

    # Total cyclic structure weight in validation is 5527.0 (5528.0 minus Sulforaphane 1.0)
    assert np.isclose(total_val_weight, 5527.0, atol=1e-4)

    # 5. Exact scaffold partition counts across folds
    val_scaffold_counts = [len(s) for s in val_scaffolds_list]
    assert val_scaffold_counts == [365, 387, 387, 387, 388], f"Unexpected fold scaffold counts: {val_scaffold_counts}"
    assert sum(val_scaffold_counts) == 1914, "Sum of validation scaffolds across 5 folds must equal 1,914"


# ============================================================================
# 8. Grouped Random Split Property Verification
# ============================================================================

def test_grouped_random_split(primary_dataset: MLDataset):
    ds = primary_dataset
    trn_idx, tst_idx = grouped_random_train_test_split(ds, test_size=0.2, random_state=42)

    # In random split, structure hashes are disjoint
    trn_hashes = set(ds.structure_hashes[trn_idx])
    tst_hashes = set(ds.structure_hashes[tst_idx])
    assert len(trn_hashes.intersection(tst_hashes)) == 0

    # But scaffolds WILL overlap substantially (>50% of test scaffolds present in train)
    trn_scaffs = set(ds.scaffolds[trn_idx]) - {""}
    tst_scaffs = set(ds.scaffolds[tst_idx]) - {""}
    overlap = trn_scaffs.intersection(tst_scaffs)
    overlap_pct = len(overlap) / len(tst_scaffs) * 100
    assert overlap_pct > 50.0, f"Expected >50% scaffold overlap in random split, got {overlap_pct:.1f}%"


# ============================================================================
# 9. Persisted Manifest Verification
# ============================================================================

def test_persisted_manifest_files():
    manifest_dir = PROJECT_ROOT / "data" / "ml" / "egfr"
    scaff_file = manifest_dir / "scaffold_split_indices.json"
    rand_file = manifest_dir / "random_split_indices.json"
    meta_file = manifest_dir / "dataset_metadata.json"

    assert scaff_file.exists()
    assert rand_file.exists()
    assert meta_file.exists()

    with open(scaff_file, "r") as f:
        scaff_data = json.load(f)
    assert scaff_data["zero_scaffold_leakage"] is True
    assert scaff_data["zero_structure_leakage"] is True
    assert scaff_data["sulforaphane_in_train"] is True
    assert scaff_data["train_samples"] == 4432
    assert scaff_data["test_samples"] == 1131
    assert scaff_data["train_weight_sum"] == 4423.0
    assert scaff_data["test_weight_sum"] == 1105.0

    with open(rand_file, "r") as f:
        rand_data = json.load(f)
    assert rand_data["zero_structure_leakage"] is True
    assert rand_data["train_samples"] == 4448
    assert rand_data["test_samples"] == 1115

    with open(meta_file, "r") as f:
        meta_data = json.load(f)
    assert meta_data["dataset_dimensions"]["n_records"] == 5563
    assert meta_data["dataset_dimensions"]["n_unique_structures"] == 5528
    assert meta_data["dataset_dimensions"]["sample_weight_sum"] == 5528.0
    assert meta_data["exclusions"]["total_excluded_records"] == 5
    assert meta_data["exclusions"]["total_excluded_structures"] == 3
    assert meta_data["cross_validation"]["n_splits"] == 5

