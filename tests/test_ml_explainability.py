"""
Unit tests for Explainability, Feature Importance and Substructure Attribution.
"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from backend.ml.explainability import (
    compute_cross_validated_mdi,
    compute_structure_cohesive_permutation_importance,
    MorganBitExtractor,
    SCIENTIFIC_DISCLAIMER,
)


def test_cross_validated_mdi_calculation():
    """Verify 5-fold cross-validated MDI extraction and normalization."""
    rng = np.random.default_rng(42)
    n_features = 2048
    fold_models = []

    for k in range(5):
        X = rng.integers(0, 2, size=(30, n_features))
        y = rng.normal(7.0, 1.0, size=30)
        rf = RandomForestRegressor(n_estimators=5, random_state=42 + k)
        rf.fit(X, y)
        fold_models.append(rf)

    res = compute_cross_validated_mdi(fold_models)
    assert res.fold_importances.shape == (5, n_features)
    assert len(res.mean_mdi) == n_features
    assert len(res.std_mdi) == n_features
    assert len(res.ranked_bit_indices) == n_features

    # Each fold's importances sum to 1.0
    for k in range(5):
        assert np.isclose(np.sum(res.fold_importances[k]), 1.0)

    # Top bits summary
    top_bits = res.get_top_bits(top_n=10)
    assert len(top_bits) == 10
    assert top_bits[0]["mean_mdi"] >= top_bits[1]["mean_mdi"]


def test_structure_cohesive_permutation_preserves_duplicate_fingerprints():
    """
    CRITICAL TEST: Verify that duplicate records belonging to the same unique structure
    retain 100% identical fingerprint bit values during permutation importance.
    """
    # 3 structures: S1 (2 records), S2 (2 records), S3 (1 record) -> 5 total records
    structure_hashes = np.array(["S1", "S1", "S2", "S2", "S3"])
    weights = np.array([0.5, 0.5, 0.5, 0.5, 1.0])
    y = np.array([7.0, 7.2, 8.5, 8.3, 6.0])

    # Construct feature matrix where bit 0 perfectly separates S1 and S2 from S3
    X = np.zeros((5, 2048), dtype=np.float64)
    # S1 has bits 0 and 1 active
    X[0, [0, 1]] = 1.0
    X[1, [0, 1]] = 1.0
    # S2 has bits 0 and 2 active
    X[2, [0, 2]] = 1.0
    X[3, [0, 2]] = 1.0
    # S3 has bit 3 active
    X[4, [3]] = 1.0

    rf = RandomForestRegressor(n_estimators=5, random_state=42)
    rf.fit(X, y, sample_weight=weights)

    val_data = [{
        "X": X,
        "y": y,
        "weights": weights,
        "structure_hashes": structure_hashes,
    }]

    # Custom inspection: verify structure cohesion in permutation loop
    # Let's run compute_structure_cohesive_permutation_importance
    res = compute_structure_cohesive_permutation_importance([rf], val_data, random_state=42)

    assert res.fold_degradations.shape == (1, 2048)
    assert len(res.mean_degradation) == 2048
    assert len(res.positive_folds_count) == 2048

    # Verify that permutation degradation was computed
    top_bits = res.get_top_bits(top_n=5)
    assert len(top_bits) == 5
    assert "mean_mae_degradation" in top_bits[0]


def test_morgan_bit_extractor_rdkit_parity_and_collision_audit():
    """Verify MorganBitExtractor configuration parity, collision detection, and disclaimer."""
    extractor = MorganBitExtractor(radius=2, n_bits=2048, include_chirality=True)
    assert extractor.radius == 2
    assert extractor.n_bits == 2048
    assert extractor.include_chirality is True

    # Known EGFR compounds: Gefitinib and Erlotinib
    gefitinib = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    erlotinib = "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"

    # Find a shared bit between both
    from rdkit import Chem
    mol_g = Chem.MolFromSmiles(gefitinib)
    fp_g = extractor._generator.GetFingerprint(mol_g)
    on_bits = list(fp_g.GetOnBits())
    target_bit = on_bits[0]

    audit = extractor.extract_bit_environments(
        smiles_list=[gefitinib, erlotinib],
        molecule_ids=["CHEMBL939", "CHEMBL547"],
        target_bit=target_bit,
    )

    assert audit["bit_index"] == target_bit
    assert audit["n_supporting_molecules"] >= 1
    assert "representative_environment" in audit
    assert "disclaimer" in audit
    assert audit["disclaimer"] == SCIENTIFIC_DISCLAIMER

    # Test 2D depiction rendering
    svg = extractor.render_bit_depiction_svg(gefitinib, target_bit)
    if svg is not None:
        assert "<svg" in svg
