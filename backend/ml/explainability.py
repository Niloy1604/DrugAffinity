"""
Explainability, Feature Importance and Substructure Attribution Framework.

Implements:
1. 5-Fold Cross-Validated Mean Decrease in Impurity (MDI) across inner fold models.
2. Structure-Cohesive 5-Fold Inner Validation Permutation Importance across all 2,048 bits.
3. RDKit Morgan circular atom environment extraction and bit collision auditing.
4. Mandatory non-causal scientific disclaimers.
"""

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from backend.ml.evaluation import compute_weighted_metrics

logger = logging.getLogger(__name__)

SCIENTIFIC_DISCLAIMER: str = (
    "A folded Morgan fingerprint bit represents a hashed circular environment and does not "
    "possess a single unique chemical interpretation. Statistical association of a bit with "
    "potency does not establish a causal pharmacophore or physical binding mechanism with "
    "EGFR kinase residues."
)


@dataclass
class CrossValidatedMDIResult:
    """Container for 5-fold cross-validated MDI feature importances."""
    fold_importances: np.ndarray        # (n_folds, 2048)
    mean_mdi: np.ndarray                # (2048,)
    std_mdi: np.ndarray                 # (2048,)
    ranked_bit_indices: np.ndarray      # (2048,) ranked descending by mean_mdi

    def get_top_bits(self, top_n: int = 20) -> List[Dict[str, Any]]:
        """Return structured summary for top predictive bits."""
        results = []
        for rank, bit_idx in enumerate(self.ranked_bit_indices[:top_n], start=1):
            results.append({
                "rank": rank,
                "bit_index": int(bit_idx),
                "mean_mdi": float(self.mean_mdi[bit_idx]),
                "std_mdi": float(self.std_mdi[bit_idx]),
                "fold_values": [float(self.fold_importances[k, bit_idx]) for k in range(len(self.fold_importances))],
            })
        return results


@dataclass
class StructureCohesivePermutationResult:
    """Container for structure-cohesive validation permutation importance."""
    fold_degradations: np.ndarray       # (n_folds, 2048) in weighted MAE log units
    mean_degradation: np.ndarray        # (2048,)
    std_degradation: np.ndarray         # (2048,)
    positive_folds_count: np.ndarray    # (2048,) number of folds where delta > 0
    zero_folds_count: np.ndarray        # (2048,) number of folds where delta == 0
    negative_folds_count: np.ndarray    # (2048,) number of folds where delta < 0
    ranked_bit_indices: np.ndarray      # (2048,) ranked descending by mean_degradation

    def get_top_bits(self, top_n: int = 20) -> List[Dict[str, Any]]:
        """Return structured summary for top predictive bits by permutation degradation."""
        results = []
        for rank, bit_idx in enumerate(self.ranked_bit_indices[:top_n], start=1):
            results.append({
                "rank": rank,
                "bit_index": int(bit_idx),
                "mean_mae_degradation": float(self.mean_degradation[bit_idx]),
                "std_mae_degradation": float(self.std_degradation[bit_idx]),
                "positive_folds": int(self.positive_folds_count[bit_idx]),
                "zero_folds": int(self.zero_folds_count[bit_idx]),
                "negative_folds": int(self.negative_folds_count[bit_idx]),
                "fold_values": [float(self.fold_degradations[k, bit_idx]) for k in range(len(self.fold_degradations))],
            })
        return results


def compute_cross_validated_mdi(
    fold_models: List[RandomForestRegressor],
) -> CrossValidatedMDIResult:
    """
    Compute 5-fold cross-validated Mean Decrease in Impurity (MDI).

    Args:
        fold_models: List of 5 fitted RandomForestRegressor models trained
                     on inner training partitions.

    Returns:
        CrossValidatedMDIResult dataclass.
    """
    n_folds = len(fold_models)
    if n_folds == 0:
        raise ValueError("fold_models list cannot be empty")

    n_features = 2048
    fold_importances = np.zeros((n_folds, n_features), dtype=np.float64)

    for k, model in enumerate(fold_models):
        if not hasattr(model, "feature_importances_"):
            raise ValueError(f"Fold model {k} does not possess feature_importances_")
        importances = model.feature_importances_
        if len(importances) != n_features:
            raise ValueError(f"Fold {k} features mismatch: expected {n_features}, got {len(importances)}")
        fold_importances[k] = importances

    mean_mdi = np.mean(fold_importances, axis=0)
    std_mdi = np.std(fold_importances, axis=0, ddof=1 if n_folds > 1 else 0)
    ranked_indices = np.argsort(-mean_mdi)

    return CrossValidatedMDIResult(
        fold_importances=fold_importances,
        mean_mdi=mean_mdi,
        std_mdi=std_mdi,
        ranked_bit_indices=ranked_indices,
    )


def compute_structure_cohesive_permutation_importance(
    fold_models: List[RandomForestRegressor],
    fold_validation_data: List[Dict[str, Any]],
    random_state: int = 42,
) -> StructureCohesivePermutationResult:
    """
    Compute 5-fold inner validation permutation importance across all 2,048 bits,
    strictly preserving molecular structure cohesion.

    For each fold:
    1. Identify unique structures using structure_hashes.
    2. For each of the 2,048 bits, permute bit values across unique structures.
    3. Broadcast the permuted bit value to ALL replicate records of that structure.
    4. Measure weighted MAE degradation using structure weights:
       delta_MAE_w = MAE_w(permuted) - MAE_w(baseline).

    Args:
        fold_models: List of 5 fitted fold models.
        fold_validation_data: List of 5 dicts, each containing:
            - 'X': (N_val, 2048)
            - 'y': (N_val,)
            - 'weights': (N_val,)
            - 'structure_hashes': (N_val,)
        random_state: Base random seed for reproducible permutations.

    Returns:
        StructureCohesivePermutationResult dataclass.
    """
    n_folds = len(fold_models)
    if n_folds != len(fold_validation_data):
        raise ValueError(f"Fold count mismatch: {n_folds} models vs {len(fold_validation_data)} validation sets")

    n_features = 2048
    fold_degradations = np.zeros((n_folds, n_features), dtype=np.float64)
    positive_counts = np.zeros(n_features, dtype=np.int32)
    zero_counts = np.zeros(n_features, dtype=np.int32)
    negative_counts = np.zeros(n_features, dtype=np.int32)

    for k in range(n_folds):
        model = fold_models[k]
        val_data = fold_validation_data[k]
        X_val = np.asarray(val_data["X"], dtype=np.float64)
        y_val = np.asarray(val_data["y"], dtype=np.float64)
        weights_val = np.asarray(val_data["weights"], dtype=np.float64)
        hashes_val = np.asarray(val_data["structure_hashes"])

        # Compute baseline validation MAE_w
        baseline_preds = model.predict(X_val)
        baseline_metrics = compute_weighted_metrics(y_val, baseline_preds, sample_weight=weights_val)
        baseline_mae = baseline_metrics.mae_w

        # Identify unique structures and record indices
        unique_hashes, inverse_indices = np.unique(hashes_val, return_inverse=True)
        n_unique_structures = len(unique_hashes)

        # Setup deterministic fold RNG
        rng = np.random.default_rng(random_state + k * 1000)

        # Structure-level fingerprint matrix: take first occurrence of each structure
        # (guaranteed identical for all replicate records of the same structure)
        _, first_indices = np.unique(hashes_val, return_index=True)
        X_unique = X_val[first_indices]  # (n_unique_structures, 2048)

        # Copy X_val for permutation evaluation
        X_perm = X_val.copy()

        for j in range(n_features):
            # Check if feature has variance in this fold
            unique_bit_vals = X_unique[:, j]
            if np.all(unique_bit_vals == unique_bit_vals[0]):
                # Constant bit in this validation fold: zero degradation
                delta = 0.0
            else:
                # Permute bit j across unique structures
                perm_unique = rng.permutation(unique_bit_vals)

                # Broadcast permuted unique bit value to all rows of each structure
                perm_broadcast = perm_unique[inverse_indices]

                # Substitute column j
                X_perm[:, j] = perm_broadcast

                # Predict with permuted feature
                perm_preds = model.predict(X_perm)
                perm_metrics = compute_weighted_metrics(y_val, perm_preds, sample_weight=weights_val)
                delta = float(perm_metrics.mae_w - baseline_mae)

                # Restore original column j
                X_perm[:, j] = X_val[:, j]

            fold_degradations[k, j] = delta
            if delta > 1e-9:
                positive_counts[j] += 1
            elif delta < -1e-9:
                negative_counts[j] += 1
            else:
                zero_counts[j] += 1

    mean_degradation = np.mean(fold_degradations, axis=0)
    std_degradation = np.std(fold_degradations, axis=0, ddof=1 if n_folds > 1 else 0)
    ranked_indices = np.argsort(-mean_degradation)

    return StructureCohesivePermutationResult(
        fold_degradations=fold_degradations,
        mean_degradation=mean_degradation,
        std_degradation=std_degradation,
        positive_folds_count=positive_counts,
        zero_folds_count=zero_counts,
        negative_folds_count=negative_counts,
        ranked_bit_indices=ranked_indices,
    )


class MorganBitExtractor:
    """
    RDKit Morgan Bit Environment Extractor with Collision Auditing.
    Enforces exact Plan 3 configuration parity: radius 2, 2,048 bits, includeChirality=True.
    """

    def __init__(
        self,
        radius: int = 2,
        n_bits: int = 2048,
        include_chirality: bool = True,
    ) -> None:
        self.radius = radius
        self.n_bits = n_bits
        self.include_chirality = include_chirality
        self._generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius,
            fpSize=self.n_bits,
            includeChirality=self.include_chirality,
        )

    def extract_bit_environments(
        self,
        smiles_list: List[str],
        molecule_ids: Optional[List[str]] = None,
        target_bit: int = 0,
    ) -> Dict[str, Any]:
        """
        Extract all atom environments activating a target bit across a library of molecules,
        audit bit collision frequency, and identify the representative environment.

        Args:
            smiles_list: List of standardized canonical SMILES.
            molecule_ids: Optional list of compound identifiers (e.g. molecule_chembl_id).
            target_bit: The 0-indexed Morgan fingerprint bit index (0 to 2047).

        Returns:
            Dictionary containing collision audit, representative environment, and supporting molecules.
        """
        if not (0 <= target_bit < self.n_bits):
            raise ValueError(f"target_bit must be in [0, {self.n_bits - 1}], got {target_bit}")

        ids = molecule_ids or [f"MOL_{i}" for i in range(len(smiles_list))]
        supporting_instances = []
        environment_counts: Dict[str, int] = {}
        env_details: Dict[str, Dict[str, Any]] = {}

        for smi, mol_id in zip(smiles_list, ids):
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            # Allocate AdditionalOutput with BitInfoMap
            ao = rdFingerprintGenerator.AdditionalOutput()
            ao.AllocateBitInfoMap()

            # Generate fingerprint with BitInfoMap tracking
            _ = self._generator.GetFingerprint(mol, additionalOutput=ao)
            bit_info = ao.GetBitInfoMap()

            if target_bit in bit_info:
                # bit_info[target_bit] is a tuple of (central_atom_idx, radius)
                for central_atom, rad in bit_info[target_bit]:
                    # Extract local sub-environment atom indices
                    env_atoms = Chem.FindAtomEnvironmentOfRadiusN(mol, rad, central_atom)
                    amap = {}
                    submol = Chem.PathToSubmol(mol, env_atoms, atomMap=amap) if env_atoms else None
                    env_smarts = Chem.MolToSmarts(submol) if submol is not None else mol.GetAtomWithIdx(central_atom).GetSymbol()

                    environment_counts[env_smarts] = environment_counts.get(env_smarts, 0) + 1
                    if env_smarts not in env_details:
                        env_details[env_smarts] = {
                            "central_atom_symbol": mol.GetAtomWithIdx(central_atom).GetSymbol(),
                            "radius": rad,
                            "example_molecule_id": mol_id,
                            "example_smiles": smi,
                            "example_central_atom_idx": int(central_atom),
                        }

                    supporting_instances.append({
                        "molecule_id": mol_id,
                        "smiles": smi,
                        "central_atom_idx": int(central_atom),
                        "radius": int(rad),
                        "environment_smarts": env_smarts,
                    })

        # Collision audit
        n_distinct_environments = len(environment_counts)
        if n_distinct_environments == 0:
            return {
                "bit_index": target_bit,
                "n_supporting_molecules": 0,
                "n_distinct_environments": 0,
                "collision_detected": False,
                "representative_environment": None,
                "distinct_environments": [],
                "disclaimer": SCIENTIFIC_DISCLAIMER,
            }

        # Representative environment is the most frequent environment
        rep_smarts = max(environment_counts.keys(), key=lambda k: environment_counts[k])
        rep_info = env_details[rep_smarts]

        distinct_list = [
            {
                "environment_smarts": k,
                "frequency": v,
                "radius": env_details[k]["radius"],
                "central_atom_symbol": env_details[k]["central_atom_symbol"],
                "example_molecule_id": env_details[k]["example_molecule_id"],
            }
            for k, v in sorted(environment_counts.items(), key=lambda item: item[1], reverse=True)
        ]

        return {
            "bit_index": target_bit,
            "n_supporting_molecules": len(set(inst["molecule_id"] for inst in supporting_instances)),
            "n_distinct_environments": n_distinct_environments,
            "collision_detected": n_distinct_environments > 1,
            "representative_environment": {
                "environment_smarts": rep_smarts,
                "frequency": environment_counts[rep_smarts],
                "central_atom_symbol": rep_info["central_atom_symbol"],
                "radius": rep_info["radius"],
                "example_molecule_id": rep_info["example_molecule_id"],
                "example_smiles": rep_info["example_smiles"],
                "example_central_atom_idx": rep_info["example_central_atom_idx"],
            },
            "distinct_environments": distinct_list,
            "disclaimer": SCIENTIFIC_DISCLAIMER,
        }

    def render_bit_depiction_svg(
        self,
        smiles: str,
        target_bit: int,
        mol_size: Tuple[int, int] = (300, 300),
    ) -> Optional[str]:
        """
        Render 2D depiction highlighting the specific Morgan bit environment as SVG text.
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        _ = self._generator.GetFingerprint(mol, additionalOutput=ao)
        bit_info = ao.GetBitInfoMap()

        if target_bit not in bit_info:
            return None

        # Render first environment instance activating target bit
        atom_idx, rad = bit_info[target_bit][0]
        try:
            svg = Draw.DrawMorganBit(mol, target_bit, bit_info, useSVG=True)
            return svg
        except Exception as exc:
            logger.warning(f"Failed to render Morgan bit {target_bit}: {exc}")
            return None
