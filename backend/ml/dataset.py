"""
ML Dataset Ingestion, Feature Matrix Construction & Weighting.

Constructs supervised machine learning datasets from standardized bioactivity records
and precomputed Morgan fingerprints. Enforces the approved Phase 4 duplicate weighting
policy and scientific exclusion criteria.
"""

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

# Canonical SHA-256 hashes for structures excluded from primary training
DISCORDANT_DUPLICATE_HASHES: List[str] = [
    "f4b877127ce4b7d8ea0abbe1c8f4ce043783ece1ae88204a5d379d224fc03389",  # delta=1.835 log units (68.3-fold)
    "54742dcd53e7a3a4a2fb556b3d64375784c09ca708f21b15d99afd4a1117b049",   # delta=1.422 log units (26.4-fold)
]
ZINC_DICATION_HASH: str = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"  # [Zn+2] (CHEMBL1200679)
SULFORAPHANE_HASH: str = "9233d629f7b049d25379d72efe09981803c214fdc1661867920888f6c5f8103e"   # CHEMBL48802

EXCLUDED_STRUCTURE_HASHES: Set[str] = set(DISCORDANT_DUPLICATE_HASHES + [ZINC_DICATION_HASH])


@dataclass
class MLDataset:
    """
    Container for ML feature matrix, target vector, sample weights, and metadata.
    """
    X: np.ndarray                  # (N, n_features) binary fingerprint matrix
    y: np.ndarray                  # (N,) target vector (pIC50)
    weights: np.ndarray            # (N,) structure-aware sample weights
    structure_hashes: np.ndarray   # (N,) standardized structure hashes for grouping
    scaffolds: np.ndarray          # (N,) Bemis-Murcko scaffolds
    records_df: pd.DataFrame       # Underlying metadata DataFrame
    target_id: str = "egfr"
    dataset_name: str = "primary"

    @property
    def n_samples(self) -> int:
        return len(self.y)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def dataframe(self) -> pd.DataFrame:
        return self.records_df

    @property
    def molecule_ids(self) -> np.ndarray:
        return self.records_df["molecule_chembl_id"].values

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_structures(self) -> int:
        return len(np.unique(self.structure_hashes))

    @property
    def weight_sum(self) -> float:
        return float(np.sum(self.weights))

    @property
    def sample_weights(self) -> np.ndarray:
        return self.weights

    @property
    def sample_weight(self) -> np.ndarray:
        return self.weights


def _find_repo_root() -> Path:
    """Resolve repository root dynamically."""
    cwd = Path.cwd()
    if (cwd / "data").exists():
        return cwd
    for parent in cwd.parents:
        if (parent / "data").exists():
            return parent
    return cwd


def _decode_fingerprints_to_dict(fp_csv_path: Path) -> Dict[str, np.ndarray]:
    """
    Decode base64 binary strings from fingerprints CSV into a dictionary of 1D NumPy arrays.
    """
    df_fp = pd.read_csv(fp_csv_path)
    fp_dict: Dict[str, np.ndarray] = {}
    for _, row in df_fp.iterrows():
        b64_str = row["fp_bytes_b64"]
        raw_bytes = base64.b64decode(b64_str.encode("ascii"))
        fp = DataStructs.CreateFromBinaryText(raw_bytes)
        arr = np.zeros((2048,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fp_dict[row["structure_hash"]] = arr
    return fp_dict


def _compute_bemis_murcko_scaffold(smiles: str) -> str:
    """Extract canonical Bemis-Murcko scaffold SMILES string using RDKit."""
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf)


def load_primary_ml_dataset(
    target_id: Union[str, Path] = "egfr",
    repo_root: Optional[Path] = None,
) -> MLDataset:
    """
    Load the primary supervised ML dataset for a target.

    Applies the approved Phase 4 policy:
    1. Ingests 5,568 standardized records and 5,531 unique structure fingerprints.
    2. Excludes the 2 discordant duplicate structures (4 records) and 1 monatomic zinc dication (1 record).
    3. Retains 5,528 unique structures across 5,563 experimental records.
    4. Computes structure-aware sample weights: w_i = 1 / k_s (sum of weights = 5,528.0).
    5. Retains Sulforaphane as an eligible organic small molecule.
    6. Assembles feature matrix X (5563 x 2048 uint8) and target vector y (5563,).

    Returns:
        MLDataset container.
    """
    if isinstance(target_id, (Path, os.PathLike)):
        repo_root = Path(target_id)
        target_id = "egfr"
    elif repo_root is None and isinstance(target_id, str) and (Path(target_id).is_dir() or "/" in target_id or "\\" in target_id):
        repo_root = Path(target_id)
        target_id = "egfr"

    root = repo_root or _find_repo_root()
    std_path = root / "data" / "processed" / target_id / f"{target_id.upper()}_compounds_standardized.csv"
    fp_path = root / "data" / "fingerprints" / target_id / f"{target_id.upper()}_compounds_fingerprints.csv"

    if not std_path.exists():
        raise FileNotFoundError(f"Standardized dataset missing at: {std_path}")
    if not fp_path.exists():
        raise FileNotFoundError(f"Fingerprints CSV missing at: {fp_path}")

    df_std = pd.read_csv(std_path)
    fp_dict = _decode_fingerprints_to_dict(fp_path)

    # Filter out excluded structures (2 discordant duplicate groups + zinc chloride remnant)
    df_primary = df_std[~df_std["structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)].copy().reset_index(drop=True)

    # Verify counts
    assert len(df_primary) == 5563, f"Expected 5,563 primary records, got {len(df_primary)}"
    assert df_primary["structure_hash"].nunique() == 5528, f"Expected 5,528 primary structures, got {df_primary['structure_hash'].nunique()}"

    # Structure-aware sample weights: w_i = 1.0 / count(structure_hash)
    struct_counts = df_primary.groupby("structure_hash")["structure_hash"].transform("count")
    df_primary["sample_weight"] = 1.0 / struct_counts
    weights = df_primary["sample_weight"].values.astype(np.float64)

    assert abs(weights.sum() - 5528.0) < 1e-6, f"Expected sample weight sum of 5528.0, got {weights.sum()}"

    # Target vector
    y = df_primary["calculated_pIC50"].values.astype(np.float64)

    # Feature matrix X
    hashes = df_primary["structure_hash"].values
    X = np.empty((len(df_primary), 2048), dtype=np.uint8)
    for i, h in enumerate(hashes):
        X[i] = fp_dict[h]

    # Compute Bemis-Murcko scaffolds
    scaffolds_list = [_compute_bemis_murcko_scaffold(smi) for smi in df_primary["standardized_smiles"]]
    df_primary["scaffold"] = scaffolds_list
    scaffolds = np.array(scaffolds_list, dtype=object)

    return MLDataset(
        X=X,
        y=y,
        weights=weights,
        structure_hashes=hashes,
        scaffolds=scaffolds,
        records_df=df_primary,
        target_id=target_id,
        dataset_name="primary",
    )


def load_sensitivity_dataset_with_zinc(
    target_id: Union[str, Path] = "egfr",
    repo_root: Optional[Path] = None,
) -> MLDataset:
    """
    Load sensitivity analysis dataset that includes the monatomic zinc dication [Zn+2].
    Only the 2 substantially discordant duplicate structures are excluded.
    Returns:
        MLDataset with N = 5,564 records, 5,529 unique structures, weight sum = 5,529.0.
    """
    if isinstance(target_id, (Path, os.PathLike)):
        repo_root = Path(target_id)
        target_id = "egfr"
    elif repo_root is None and isinstance(target_id, str) and (Path(target_id).is_dir() or "/" in target_id or "\\" in target_id):
        repo_root = Path(target_id)
        target_id = "egfr"

    root = repo_root or _find_repo_root()
    std_path = root / "data" / "processed" / target_id / f"{target_id.upper()}_compounds_standardized.csv"
    fp_path = root / "data" / "fingerprints" / target_id / f"{target_id.upper()}_compounds_fingerprints.csv"

    df_std = pd.read_csv(std_path)
    fp_dict = _decode_fingerprints_to_dict(fp_path)

    # Exclude only discordant duplicates (keep zinc)
    df_sens = df_std[~df_std["structure_hash"].isin(DISCORDANT_DUPLICATE_HASHES)].copy().reset_index(drop=True)

    assert len(df_sens) == 5564, f"Expected 5,564 records with zinc, got {len(df_sens)}"
    assert df_sens["structure_hash"].nunique() == 5529, f"Expected 5,529 structures with zinc, got {df_sens['structure_hash'].nunique()}"

    struct_counts = df_sens.groupby("structure_hash")["structure_hash"].transform("count")
    df_sens["sample_weight"] = 1.0 / struct_counts
    weights = df_sens["sample_weight"].values.astype(np.float64)

    y = df_sens["calculated_pIC50"].values.astype(np.float64)
    hashes = df_sens["structure_hash"].values
    X = np.empty((len(df_sens), 2048), dtype=np.uint8)
    for i, h in enumerate(hashes):
        X[i] = fp_dict[h]

    scaffolds_list = [_compute_bemis_murcko_scaffold(smi) for smi in df_sens["standardized_smiles"]]
    df_sens["scaffold"] = scaffolds_list
    scaffolds = np.array(scaffolds_list, dtype=object)

    return MLDataset(
        X=X,
        y=y,
        weights=weights,
        structure_hashes=hashes,
        scaffolds=scaffolds,
        records_df=df_sens,
        target_id=target_id,
        dataset_name="sensitivity_with_zinc",
    )


def load_consensus_averaged_dataset(
    target_id: Union[str, Path] = "egfr",
    repo_root: Optional[Path] = None,
) -> MLDataset:
    """
    Load alternative sensitivity dataset where duplicate experimental measurements are
    arithmetic-mean averaged into a single record per unique standardized structure (N = 5,528).

    CRITICAL SCIENTIFIC & METHODOLOGICAL SPECIFICATION:
    1. Sensitivity Analysis Only: This dataset is strictly designated for secondary sensitivity
       experiments to evaluate whether model predictions differ when trained on consensus-averaged
       labels versus structure-weighted individual experimental records. It MUST NOT be used as the
       primary training dataset.
    2. Primary Dataset Sanctity: The primary supervised ML dataset remains load_primary_ml_dataset()
       (N = 5,563 records, 5,528 unique structures, total sample weight = 5,528.0), which preserves
       all individual experimental records and their observed variance.
    3. Not Verified Biological Consensus: Simple arithmetic averaging of pIC50 values across
       independent literature reports does NOT constitute a biologically verified consensus potency.
       Because primary assay metadata (e.g., ATP concentration, incubation time, construct, cell line)
       are not standardized across source publications, arithmetic averaging is an empirical heuristic
       rather than a biological ground truth.
    4. Limitations & Assumptions: This sensitivity baseline assumes equal reliability across duplicate
       assay sources and discards inter-laboratory variance. Its sole purpose is methodological
       comparison against the approved structure-aware sample-weighted protocol.

    Returns:
        MLDataset container with N = 5,528 unweighted structures (weights = 1.0).
    """
    if isinstance(target_id, (Path, os.PathLike)):
        repo_root = Path(target_id)
        target_id = "egfr"
    elif repo_root is None and isinstance(target_id, str) and (Path(target_id).is_dir() or "/" in target_id or "\\" in target_id):
        repo_root = Path(target_id)
        target_id = "egfr"

    primary = load_primary_ml_dataset(target_id=target_id, repo_root=repo_root)
    df = primary.records_df.copy()

    # Aggregate by structure_hash
    agg_df = df.groupby("structure_hash", as_index=False).agg({
        "molecule_chembl_id": "first",
        "standardized_smiles": "first",
        "calculated_pIC50": "mean",
        "scaffold": "first",
    })

    assert len(agg_df) == 5528, f"Expected 5,528 unique consensus structures, got {len(agg_df)}"

    hashes = agg_df["structure_hash"].values
    y = agg_df["calculated_pIC50"].values.astype(np.float64)
    weights = np.ones(len(agg_df), dtype=np.float64)

    # Reconstruct X for the 5528 unique structures
    root = repo_root or _find_repo_root()
    fp_path = root / "data" / "fingerprints" / target_id / f"{target_id.upper()}_compounds_fingerprints.csv"
    fp_dict = _decode_fingerprints_to_dict(fp_path)

    X = np.empty((len(agg_df), 2048), dtype=np.uint8)
    for i, h in enumerate(hashes):
        X[i] = fp_dict[h]

    scaffolds = agg_df["scaffold"].values.astype(object)

    return MLDataset(
        X=X,
        y=y,
        weights=weights,
        structure_hashes=hashes,
        scaffolds=scaffolds,
        records_df=agg_df,
        target_id=target_id,
        dataset_name="sensitivity_consensus_averaged",
    )

