"""
Unit tests for Applicability Domain (AD) and Ensemble Disagreement Engine.
"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from backend.ml.domain import (
    ApplicabilityDomain,
    ApplicabilityDomainStatus,
    compute_ensemble_disagreement,
    compute_tanimoto_similarity_matrix,
)


def test_tanimoto_similarity_matrix_known_cases():
    """Verify pairwise Tanimoto calculation on known synthetic bit vectors."""
    # A has bits 0, 1 active; B has bits 1, 2 active; C has bits 0, 1 active (identical to A)
    A = np.array([
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [1, 1, 0, 0],
    ])
    sim = compute_tanimoto_similarity_matrix(A, A)

    # Diagonal is 1.0
    assert np.isclose(sim[0, 0], 1.0)
    assert np.isclose(sim[1, 1], 1.0)
    assert np.isclose(sim[2, 2], 1.0)

    # A[0] vs A[1]: intersection = 1 (bit 1), union = 3 (bits 0, 1, 2) -> 1/3 = 0.3333
    assert np.isclose(sim[0, 1], 1.0 / 3.0)
    assert np.isclose(sim[1, 0], 1.0 / 3.0)

    # A[0] vs A[2]: identical -> 1.0
    assert np.isclose(sim[0, 2], 1.0)


def test_applicability_domain_calibration_excludes_self_similarity():
    """Verify that calibration strictly excludes self-similarity T(i, i) = 1.0."""
    # 4 compounds with known pairwise distances
    # Comp 0: [1, 1, 0, 0]
    # Comp 1: [1, 1, 0, 0] (exact duplicate structure)
    # Comp 2: [0, 1, 1, 0]
    # Comp 3: [0, 0, 0, 1] (remote)
    X = np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 1],
    ])
    hashes = np.array(["H1", "H1", "H2", "H3"])

    ad = ApplicabilityDomain()
    ad.fit(X, structure_hashes=hashes)

    assert ad.is_calibrated
    assert ad.d90 is not None and ad.d99 is not None
    # Deduplication leaves 3 unique structures: H1, H2, H3
    assert len(ad.X_train_ref) == 3

    # Check nearest neighbor distances for unique structures:
    # H1: nearest is H2 (sim = 1/3, dist = 2/3)
    # H2: nearest is H1 (sim = 1/3, dist = 2/3)
    # H3: nearest is H1 or H2 (sim = 0.0, dist = 1.0)
    # Distances are [2/3, 2/3, 1.0] -> none of them are 0.0 (self-similarity excluded!)
    # If self-similarity were included, max sim would be 1.0 and dist 0.0.
    distances = ad.compute_distance(ad.X_train_ref)
    # Note: query against full training reference includes exact self-matches, so dist = 0.0
    assert np.all(distances == 0.0)

    # But the calibrated D90 and D99 were derived from the nearest-OTHER-neighbor distribution
    assert ad.d90 > 0.5
    assert ad.d99 >= ad.d90


def test_applicability_domain_classification_boundaries():
    """Verify categorization into INSIDE_DOMAIN, BORDERLINE, and OUTSIDE_DOMAIN."""
    ad = ApplicabilityDomain(d90=0.30, d99=0.60)
    ad.X_train_ref = np.array([
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
    ])

    # Query 0: Identical to training [1, 1, 1, 0, 0] -> dist = 0.0 <= 0.30 -> INSIDE_DOMAIN
    # Query 1: [1, 1, 0, 0, 0] -> sim = 2/3, dist = 1/3 = 0.3333 -> BORDERLINE (0.30 < d <= 0.60)
    # Query 2: [0, 0, 0, 0, 1] -> sim = 0.0, dist = 1.0 -> OUTSIDE_DOMAIN (d > 0.60)
    queries = np.array([
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
    ])

    dists, statuses = ad.classify(queries)
    assert len(dists) == 3
    assert len(statuses) == 3

    assert np.isclose(dists[0], 0.0)
    assert statuses[0] == ApplicabilityDomainStatus.INSIDE_DOMAIN.value

    assert np.isclose(dists[1], 1.0 / 3.0)
    assert statuses[1] == ApplicabilityDomainStatus.BORDERLINE.value

    assert np.isclose(dists[2], 1.0)
    assert statuses[2] == ApplicabilityDomainStatus.OUTSIDE_DOMAIN.value


def test_ensemble_disagreement_calculation():
    """Verify calculation of tree ensemble standard deviation."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 2, size=(20, 50))
    y = rng.normal(7.0, 1.0, size=20)

    rf = RandomForestRegressor(n_estimators=10, random_state=42)
    rf.fit(X, y)

    disagreement = compute_ensemble_disagreement(rf, X)
    assert len(disagreement) == 20
    assert np.all(disagreement >= 0.0)
    # Individual tree predictions have non-zero variance
    assert np.mean(disagreement) > 0.0


def test_applicability_domain_serialization():
    """Verify dictionary serialization and deserialization."""
    ad = ApplicabilityDomain(d90=0.25, d99=0.55)
    ad.X_train_ref = np.zeros((10, 20))
    d = ad.to_dict()

    assert d["d90"] == 0.25
    assert d["d99"] == 0.55
    assert d["n_training_structures"] == 10
    assert d["is_calibrated"] is True

    ad2 = ApplicabilityDomain.from_dict(d, X_train_ref=ad.X_train_ref)
    assert ad2.is_calibrated
    assert ad2.d90 == 0.25
    assert ad2.d99 == 0.55
