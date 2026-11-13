"""
Bemis-Murcko Scaffold Splitting & Custom ScaffoldGroupKFold Cross-Validator.

Enforces zero-scaffold and zero-structure leakage across train, validation, and test sets.
Implements the approved Phase 4 acyclic compound isolation policy for Sulforaphane.
"""

from typing import Any, Dict, Generator, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def extract_bemis_murcko_scaffold(smiles: str) -> str:
    """
    Extract canonical Bemis-Murcko scaffold SMILES string from input SMILES.
    Returns empty string for acyclic molecules.
    """
    if not smiles or not isinstance(smiles, str):
        return ""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf)


def scaffold_train_test_split(
    dataset,  # MLDataset
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Partition MLDataset into train and test indices based on Bemis-Murcko scaffolds.

    Guarantees:
    1. Zero non-empty scaffold overlap between train and test sets.
    2. Zero identical structure hash overlap between train and test sets.
    3. All duplicate experimental records for the same structure stay in the same set.
    4. Acyclic compounds (e.g. Sulforaphane) are deterministically allocated to train.
    5. Deterministic reproducibility via random_state.

    Returns:
        (train_indices, test_indices) as 1D NumPy arrays of integer row indices.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0.0 and 1.0, got {test_size}")

    df = dataset.records_df
    scaffolds = dataset.scaffolds
    weights = dataset.weights

    scaffold_to_indices: Dict[str, List[int]] = {}
    acyclic_indices: List[int] = []

    for idx, scaf in enumerate(scaffolds):
        if not scaf:
            acyclic_indices.append(idx)
        else:
            scaffold_to_indices.setdefault(scaf, []).append(idx)

    # Compute target test weight: test_size fraction of total cyclic weight
    total_cyclic_weight = sum(weights[idx] for idx in range(len(weights)) if scaffolds[idx])
    target_test_weight = total_cyclic_weight * test_size

    # Sort scaffolds deterministically with shuffle
    rng = np.random.RandomState(random_state)
    scaf_keys = sorted(scaffold_to_indices.keys())
    rng.shuffle(scaf_keys)

    test_indices_list: List[int] = []
    train_indices_list: List[int] = []
    current_test_weight = 0.0

    for scaf in scaf_keys:
        idxs = scaffold_to_indices[scaf]
        w = float(np.sum(weights[idxs]))
        if (current_test_weight + w <= target_test_weight) or len(test_indices_list) == 0:
            test_indices_list.extend(idxs)
            current_test_weight += w
        else:
            train_indices_list.extend(idxs)

    # Acyclic compounds assigned deterministically to outer training partition
    train_indices_list.extend(acyclic_indices)

    train_idx = np.sort(np.array(train_indices_list, dtype=int))
    test_idx = np.sort(np.array(test_indices_list, dtype=int))

    # Rigorous invariant verification
    train_structs = set(dataset.structure_hashes[train_idx])
    test_structs = set(dataset.structure_hashes[test_idx])
    struct_overlap = train_structs.intersection(test_structs)
    if struct_overlap:
        raise RuntimeError(f"Structure leakage detected across train/test split: {len(struct_overlap)} structures!")

    train_scafs = set(s for s in dataset.scaffolds[train_idx] if s)
    test_scafs = set(s for s in dataset.scaffolds[test_idx] if s)
    scaf_overlap = train_scafs.intersection(test_scafs)
    if scaf_overlap:
        raise RuntimeError(f"Scaffold leakage detected across train/test split: {len(scaf_overlap)} scaffolds!")

    # Verify acyclic compound in train
    for idx in acyclic_indices:
        if idx in test_idx:
            raise RuntimeError(f"Acyclic compound at index {idx} leaked into test partition!")

    return train_idx, test_idx


def grouped_random_train_test_split(
    dataset,  # MLDataset
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Partition MLDataset into train and test indices by random grouping on structure_hash.
    Ensures duplicate records stay together, but scaffolds are randomly intermixed.
    Serves as the internal benchmark to quantify the Bemis-Murcko generalization gap.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0.0 and 1.0, got {test_size}")

    df = dataset.records_df
    weights = dataset.weights
    hashes = dataset.structure_hashes

    struct_to_indices: Dict[str, List[int]] = {}
    for idx, h in enumerate(hashes):
        struct_to_indices.setdefault(h, []).append(idx)

    rng = np.random.RandomState(random_state)
    unique_structs = sorted(struct_to_indices.keys())
    rng.shuffle(unique_structs)

    target_test_weight = float(np.sum(weights)) * test_size
    test_indices_list: List[int] = []
    train_indices_list: List[int] = []
    current_test_weight = 0.0

    for h in unique_structs:
        idxs = struct_to_indices[h]
        w = float(np.sum(weights[idxs]))
        if (current_test_weight + w <= target_test_weight) or len(test_indices_list) == 0:
            test_indices_list.extend(idxs)
            current_test_weight += w
        else:
            train_indices_list.extend(idxs)

    train_idx = np.sort(np.array(train_indices_list, dtype=int))
    test_idx = np.sort(np.array(test_indices_list, dtype=int))

    # Invariant verification
    train_structs = set(hashes[train_idx])
    test_structs = set(hashes[test_idx])
    struct_overlap = train_structs.intersection(test_structs)
    if struct_overlap:
        raise RuntimeError(f"Structure leakage in grouped random split: {len(struct_overlap)} structures!")

    return train_idx, test_idx


class ScaffoldGroupKFold:
    """
    Custom deterministic cross-validator ensuring zero scaffold and zero structure leakage.

    Guarantees:
    1. Zero non-empty scaffold overlap across folds.
    2. Zero identical standardized structure overlap across folds.
    3. All experimental records belonging to the same structure hash remain in the same fold.
    4. Deterministic assignment using a fixed seed (default 42).
    5. Explicit acyclic compound handling: acyclic compounds (e.g. Sulforaphane) remain
       in fitting subsets (train_idx) and are excluded from validation scoring (val_idx).
    6. No silent fallback to ordinary random K-fold under any circumstance.
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be at least 2, got {n_splits}")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(
        self,
        X,
        y=None,
        groups=None,  # Expected: array-like of scaffold strings, or tuple/dict of (scaffolds, structure_hashes)
        sample_weight: Optional[np.ndarray] = None,
        structure_hashes: Optional[np.ndarray] = None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and validation sets.

        Args:
            X: Array-like of shape (n_samples, n_features)
            y: Array-like of shape (n_samples,), optional
            groups: Array-like of shape (n_samples,) representing Bemis-Murcko scaffolds.
            sample_weight: Optional array of sample weights for balanced fold assignment.
            structure_hashes: Optional array of structure hashes to verify zero structure leakage.

        Yields:
            (train_indices, val_indices) as 1D NumPy arrays.
        """
        n_samples = len(X)
        if groups is None:
            raise ValueError("ScaffoldGroupKFold requires 'groups' containing Bemis-Murcko scaffold strings.")

        scaffolds = np.asarray(groups)
        if len(scaffolds) != n_samples:
            raise ValueError(f"Length of groups ({len(scaffolds)}) does not match n_samples ({n_samples})")

        # Auto-detect if structure_hashes was passed as 4th positional argument
        if sample_weight is not None and len(sample_weight) > 0:
            sw_arr = np.asarray(sample_weight)
            if sw_arr.dtype.kind in ('U', 'S', 'O') and not np.issubdtype(sw_arr.dtype, np.number):
                temp_hashes = sample_weight
                sample_weight = structure_hashes
                structure_hashes = temp_hashes

        weights = np.ones(n_samples, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        # Separate acyclic (empty scaffold) from cyclic scaffolds
        scaffold_to_indices: Dict[str, List[int]] = {}
        acyclic_indices: List[int] = []

        for idx in range(n_samples):
            scaf = scaffolds[idx]
            if not scaf or str(scaf).strip() == "":
                acyclic_indices.append(idx)
            else:
                scaffold_to_indices.setdefault(str(scaf).strip(), []).append(idx)

        # Distribute cyclic scaffolds across n_splits folds using balanced bin packing
        fold_val_indices: List[List[int]] = [[] for _ in range(self.n_splits)]
        fold_weights: List[float] = [0.0 for _ in range(self.n_splits)]

        scaf_keys = sorted(scaffold_to_indices.keys())
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(scaf_keys)

        # Sort scaffolds descending by group weight to optimize bin-packing balance
        scaf_keys_sorted = sorted(
            scaf_keys,
            key=lambda s: float(np.sum(weights[scaffold_to_indices[s]])),
            reverse=True,
        )

        for scaf in scaf_keys_sorted:
            idxs = scaffold_to_indices[scaf]
            w = float(np.sum(weights[idxs]))
            min_fold = int(np.argmin(fold_weights))
            fold_val_indices[min_fold].extend(idxs)
            fold_weights[min_fold] += w

        all_cyclic_indices = set(idx for idx in range(n_samples) if idx not in acyclic_indices)

        # Yield each fold
        for fold_idx in range(self.n_splits):
            val_idx = np.sort(np.array(fold_val_indices[fold_idx], dtype=int))
            # Training indices include all other cyclic indices PLUS all acyclic indices (fitting subset)
            other_cyclic = all_cyclic_indices - set(val_idx)
            train_idx = np.sort(np.array(list(other_cyclic) + acyclic_indices, dtype=int))

            # Leakage sanity checks
            val_scafs = set(scaffolds[val_idx])
            train_scafs = set(scaffolds[train_idx])
            overlap_scafs = (val_scafs.intersection(train_scafs)) - {""}
            if overlap_scafs:
                raise RuntimeError(f"Scaffold leakage in fold {fold_idx}: {len(overlap_scafs)} overlapping scaffolds!")

            if structure_hashes is not None:
                val_hashes = set(structure_hashes[val_idx])
                train_hashes = set(structure_hashes[train_idx])
                overlap_hashes = val_hashes.intersection(train_hashes)
                if overlap_hashes:
                    raise RuntimeError(f"Structure leakage in fold {fold_idx}: {len(overlap_hashes)} overlapping structures!")

            # Verify acyclic exclusion from validation scoring
            for ac_idx in acyclic_indices:
                if ac_idx in val_idx:
                    raise RuntimeError(f"Acyclic index {ac_idx} leaked into validation set of fold {fold_idx}!")

            yield train_idx, val_idx


def inner_scaffold_cv_split(
    dataset: Any,
    outer_train_indices: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    Generate nested 5-fold cross-validation splits STRICTLY within the outer training partition.

    Guarantees:
    1. Outer Test Isolation: Every yielded train and validation index is a member of outer_train_indices.
       Not a single outer test sample, structure, or scaffold enters any inner training or validation fold.
    2. Zero Inner Scaffold Leakage: No non-empty scaffold appears in both inner train and inner val.
    3. Zero Inner Structure Leakage: Replicate records for any structure stay in the same fold.
    4. Acyclic Policy: Acyclic compounds (Sulforaphane) remain in inner training fit subsets and are
       omitted from inner validation sets.
    5. Disjoint Validation Scaffolds: The 5 validation folds partition all outer-training cyclic scaffolds.

    Yields:
        (inner_train_indices, inner_val_indices) as 1D NumPy arrays of global dataset record indices.
    """
    train_idx = np.asarray(outer_train_indices, dtype=int)
    X_sub = dataset.X[train_idx]
    y_sub = dataset.y[train_idx]
    scaff_sub = dataset.scaffolds[train_idx]
    weights_sub = dataset.weights[train_idx]
    hashes_sub = dataset.structure_hashes[train_idx]

    cv = ScaffoldGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for sub_trn, sub_val in cv.split(
        X_sub,
        y_sub,
        groups=scaff_sub,
        sample_weight=weights_sub,
        structure_hashes=hashes_sub,
    ):
        global_inner_train = np.sort(train_idx[sub_trn])
        global_inner_val = np.sort(train_idx[sub_val])
        yield global_inner_train, global_inner_val

