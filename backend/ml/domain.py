"""
Applicability Domain (AD) Calibration and Ensemble Disagreement Engine.

Implements the approved training-calibrated nearest-neighbor Tanimoto distance
applicability domain and tree ensemble disagreement indicator for bioactivity models.

Guarantees:
1. Distance metric is D(q) = 1 - S_max(q, Train), where S_max is maximum Tanimoto similarity.
2. Calibration operates strictly on unique training structures, with self-similarity
   (T(i, i) = 1.0) strictly excluded.
3. Categorization boundaries:
   - IN_DOMAIN: D(q) <= D_90
   - BORDERLINE: D_90 < D(q) <= D_99
   - OUT_OF_DOMAIN: D(q) > D_99
4. Ensemble disagreement indicator: Standard deviation across individual tree predictions.
   Structural similarity to the training set does not establish calibrated prediction
   confidence, and tree-to-tree standard deviation is an empirical measure of
   ensemble disagreement, not calibrated predictive uncertainty or confidence.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class ApplicabilityDomainStatus(str, Enum):
    """Domain classification status for candidate compounds."""
    IN_DOMAIN = "IN_DOMAIN"
    BORDERLINE = "BORDERLINE"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


def compute_tanimoto_similarity_matrix(
    A: np.ndarray,
    B: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise Tanimoto similarity matrix between two binary fingerprint matrices.

    Args:
        A: (M, n_features) binary array (0 or 1).
        B: (N, n_features) binary array (0 or 1).

    Returns:
        (M, N) float64 array of Tanimoto similarities in [0.0, 1.0].
    """
    A_bool = np.asarray(A > 0, dtype=np.float64)
    B_bool = np.asarray(B > 0, dtype=np.float64)

    # Intersection: A @ B.T
    intersection = np.dot(A_bool, B_bool.T)

    # Sum of active bits per row
    a_sums = np.sum(A_bool, axis=1, keepdims=True)  # (M, 1)
    b_sums = np.sum(B_bool, axis=1, keepdims=True)  # (N, 1)

    # Denominator: |A| + |B| - |A ∩ B|
    denominator = a_sums + b_sums.T - intersection

    # Avoid division by zero when both vectors have 0 active bits
    similarity = np.zeros_like(intersection, dtype=np.float64)
    nonzero_mask = denominator > 0
    similarity[nonzero_mask] = intersection[nonzero_mask] / denominator[nonzero_mask]

    # Clean floating point rounding errors to exact [0.0, 1.0] interval
    return np.clip(similarity, 0.0, 1.0)


def compute_ensemble_disagreement(
    model: Any,
    X: np.ndarray,
) -> np.ndarray:
    """
    Compute tree ensemble disagreement indicator across individual tree predictions.

    Args:
        model: Fitted tree ensemble (e.g. RandomForestRegressor, ExtraTreesRegressor)
               having an `estimators_` attribute.
        X: (N, n_features) feature matrix.

    Returns:
        (N,) float64 array representing the standard deviation across tree predictions.
        Formally designated as an ensemble disagreement indicator, NOT a calibrated
        predictive uncertainty, prediction confidence, Bayesian credible interval,
        or conformal prediction interval.
    """
    if not hasattr(model, "estimators_"):
        raise ValueError(f"Model of type {type(model)} does not possess an 'estimators_' attribute")

    estimators = model.estimators_
    n_trees = len(estimators)
    if n_trees == 0:
        raise ValueError("Ensemble contains zero estimators")

    # Collect predictions from each tree: shape (n_trees, N)
    tree_preds = np.array([tree.predict(X) for tree in estimators], dtype=np.float64)

    # Sample standard deviation across trees (ddof=1 for sample standard deviation)
    disagreement = np.std(tree_preds, axis=0, ddof=1 if n_trees > 1 else 0)
    return disagreement


class ApplicabilityDomain:
    """
    Training-calibrated nearest-neighbor Tanimoto applicability domain.
    """

    def __init__(
        self,
        d90: Optional[float] = None,
        d99: Optional[float] = None,
        X_train_ref: Optional[np.ndarray] = None,
    ) -> None:
        self.d90: Optional[float] = float(d90) if d90 is not None else None
        self.d99: Optional[float] = float(d99) if d99 is not None else None
        self.X_train_ref: Optional[np.ndarray] = X_train_ref

    @property
    def is_calibrated(self) -> bool:
        return self.d90 is not None and self.d99 is not None and self.X_train_ref is not None

    def fit(
        self,
        X_train: np.ndarray,
        structure_hashes: Optional[np.ndarray] = None,
    ) -> "ApplicabilityDomain":
        """
        Calibrate AD thresholds (D_90, D_99) strictly on training structures.

        Strict Safeguard: Self-similarity (T(i, i) = 1.0) is excluded from
        the nearest-neighbor distance calculation.

        Args:
            X_train: (N_train, n_features) binary fingerprint matrix.
            structure_hashes: Optional (N_train,) array of structure hashes to
                              deduplicate replicate records before calibration.

        Returns:
            self
        """
        X = np.asarray(X_train > 0, dtype=np.float64)

        # Deduplicate to unique structures if hashes provided
        if structure_hashes is not None:
            hashes = np.asarray(structure_hashes)
            _, unique_idx = np.unique(hashes, return_index=True)
            # Preserve deterministic index order
            unique_idx = np.sort(unique_idx)
            X_unique = X[unique_idx]
        else:
            X_unique = np.unique(X, axis=0)

        n_unique = len(X_unique)
        if n_unique < 2:
            raise ValueError(f"At least 2 unique structures required to calibrate AD, got {n_unique}")

        # Compute pairwise Tanimoto similarity matrix among unique training structures
        sim_matrix = compute_tanimoto_similarity_matrix(X_unique, X_unique)

        # Strict exclusion of self-similarity: set diagonal to -1.0
        np.fill_diagonal(sim_matrix, -1.0)

        # Nearest neighbor similarity is max similarity to any other training structure
        max_sims = np.max(sim_matrix, axis=1)

        # Nearest neighbor distance D(i) = 1 - S_max(i)
        nn_distances = 1.0 - max_sims

        # Compute empirical percentiles
        self.d90 = float(np.percentile(nn_distances, 90.0))
        self.d99 = float(np.percentile(nn_distances, 99.0))
        self.X_train_ref = X_unique

        return self

    def compute_distance(self, X_query: np.ndarray) -> np.ndarray:
        """
        Compute nearest-neighbor distance D(q) = 1 - S_max(q, Train) for query molecules.

        Args:
            X_query: (M, n_features) binary fingerprint matrix.

        Returns:
            (M,) float64 array of nearest-neighbor distances in [0.0, 1.0].
        """
        if not self.is_calibrated or self.X_train_ref is None:
            raise RuntimeError("ApplicabilityDomain must be calibrated via fit() before computing distance")

        X_q = np.asarray(X_query > 0, dtype=np.float64)
        # Cache transposed float64 reference matrix and bit counts once per instance
        # to avoid re-allocating large (N, 2048) float64 arrays on every single query.
        cached_ref_id = getattr(self, "_cached_ref_id", None)
        if cached_ref_id != id(self.X_train_ref):
            ref_bool = np.asarray(self.X_train_ref > 0, dtype=np.float64)
            self._cached_train_bool_T = np.ascontiguousarray(ref_bool.T)
            self._cached_train_sums = np.sum(ref_bool, axis=1, keepdims=True).T
            self._cached_ref_id = id(self.X_train_ref)

        intersection = np.dot(X_q, self._cached_train_bool_T)
        a_sums = np.sum(X_q, axis=1, keepdims=True)
        denominator = a_sums + self._cached_train_sums - intersection
        sim_matrix = np.zeros_like(intersection, dtype=np.float64)
        nonzero_mask = denominator > 0
        sim_matrix[nonzero_mask] = intersection[nonzero_mask] / denominator[nonzero_mask]
        sim_matrix = np.clip(sim_matrix, 0.0, 1.0)
        max_sims = np.max(sim_matrix, axis=1)
        distances = 1.0 - max_sims
        return np.clip(distances, 0.0, 1.0)

    def classify(
        self,
        X_query: np.ndarray,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Compute distances and classify query compounds into applicability domain tiers.

        Args:
            X_query: (M, n_features) binary fingerprint matrix.

        Returns:
            Tuple of:
            - (M,) float64 array of distances
            - List of M status strings ('IN_DOMAIN', 'BORDERLINE', 'OUT_OF_DOMAIN')
        """
        distances = self.compute_distance(X_query)
        assert self.d90 is not None and self.d99 is not None

        statuses: List[str] = []
        for d in distances:
            if d <= self.d90:
                statuses.append(ApplicabilityDomainStatus.IN_DOMAIN.value)
            elif d <= self.d99:
                statuses.append(ApplicabilityDomainStatus.BORDERLINE.value)
            else:
                statuses.append(ApplicabilityDomainStatus.OUT_OF_DOMAIN.value)

        return distances, statuses

    def to_dict(self) -> Dict[str, Any]:
        """Serialize calibrated thresholds to dictionary."""
        return {
            "d90": self.d90,
            "d99": self.d99,
            "n_training_structures": len(self.X_train_ref) if self.X_train_ref is not None else 0,
            "is_calibrated": self.is_calibrated,
        }

    @classmethod
    def from_dict(
        cls,
        d: Dict[str, Any],
        X_train_ref: Optional[np.ndarray] = None,
    ) -> "ApplicabilityDomain":
        """Deserialize from dictionary."""
        return cls(
            d90=d.get("d90"),
            d99=d.get("d99"),
            X_train_ref=X_train_ref,
        )
