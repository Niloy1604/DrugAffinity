"""Endpoint-Specific Applicability Domain (Stage 6.3.3, Plan 6.3 v2.0.8)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from backend.ml.domain import ApplicabilityDomain, compute_tanimoto_similarity_matrix


@dataclass(frozen=True)
class EndpointAdResult:
    """Applicability-domain evaluation for one query under an endpoint's own AD."""

    endpoint_id: str
    ad_distance: float
    ad_status: str
    d90_threshold: float
    d99_threshold: float
    n_train_reference_structures: int


class EndpointApplicabilityDomain:
    """
    Wraps backend.ml.domain.ApplicabilityDomain calibrated strictly on a single
    endpoint's own training split structures (never reusing EGFR D90/D99).
    """

    def __init__(self, endpoint_id: str, ad: ApplicabilityDomain) -> None:
        if ad.d90 is None or ad.d99 is None or ad.X_train_ref is None:
            raise ValueError(f"ApplicabilityDomain for '{endpoint_id}' is not fitted.")
        self.endpoint_id = endpoint_id
        self._ad = ad

    @classmethod
    def fit_from_train(
        cls,
        endpoint_id: str,
        X_train: np.ndarray,
        structure_hashes: np.ndarray | None = None,
    ) -> "EndpointApplicabilityDomain":
        ad = ApplicabilityDomain().fit(X_train, structure_hashes=structure_hashes)
        return cls(endpoint_id=endpoint_id, ad=ad)

    @property
    def d90(self) -> float:
        assert self._ad.d90 is not None
        return float(self._ad.d90)

    @property
    def d99(self) -> float:
        assert self._ad.d99 is not None
        return float(self._ad.d99)

    @property
    def n_reference_structures(self) -> int:
        assert self._ad.X_train_ref is not None
        return int(len(self._ad.X_train_ref))

    def score(self, X_query: np.ndarray) -> EndpointAdResult:
        """Compute nearest-neighbor Tanimoto distance and AD status for a single query row."""
        q = np.asarray(X_query > 0, dtype=np.float64)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        distances, labels = self._ad.classify(q)
        dist = float(distances[0])
        status = str(labels[0])
        return EndpointAdResult(
            endpoint_id=self.endpoint_id,
            ad_distance=dist,
            ad_status=status,
            d90_threshold=self.d90,
            d99_threshold=self.d99,
            n_train_reference_structures=self.n_reference_structures,
        )
