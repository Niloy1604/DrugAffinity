"""
Unit tests for Production Model Artifact Bundle Serialization and Integrity Verification.
"""

from pathlib import Path
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from backend.ml.artifacts import (
    ModelArtifactBundle,
    save_model_artifact,
    load_model_artifact,
)


def test_save_and_load_model_artifact_bundle(tmp_path):
    """Verify serialization, checksum calculation, and deserialization consistency."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 2, size=(30, 20))
    y = rng.normal(7.0, 1.0, size=30)

    rf = RandomForestRegressor(n_estimators=5, random_state=42)
    rf.fit(X, y)

    preds_original = rf.predict(X)

    metadata = {
        "model_class": "RandomForestRegressor",
        "target": "egfr",
        "n_estimators": 5,
        "training_dataset_sha256": "abcdef123456",
        "ad_thresholds": {"d90": 0.35, "d99": 0.65},
    }
    eval_report = {
        "test_mae_w": 0.68,
        "test_rmse_w": 0.88,
    }

    bundle = save_model_artifact(
        model=rf,
        metadata=metadata,
        directory_path=tmp_path / "models",
        evaluation_report=eval_report,
    )

    assert bundle.artifact_directory.exists()
    assert (bundle.artifact_directory / "model.joblib").exists()
    assert (bundle.artifact_directory / "model_metadata.json").exists()
    assert (bundle.artifact_directory / "evaluation_report.json").exists()
    assert "model.joblib" in bundle.checksums
    assert len(bundle.checksums["model.joblib"]) == 64

    # Load bundle back
    loaded_bundle = load_model_artifact(bundle.artifact_directory, verify_checksums=True)
    assert loaded_bundle.model is not None
    assert loaded_bundle.metadata["model_class"] == "RandomForestRegressor"
    assert loaded_bundle.evaluation_report["test_mae_w"] == 0.68

    # Verify prediction consistency
    preds_loaded = loaded_bundle.model.predict(X)
    assert np.allclose(preds_original, preds_loaded)


def test_model_artifact_checksum_mismatch_detection(tmp_path):
    """Verify that tampering with model.joblib triggers checksum mismatch error."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 2, size=(10, 10))
    y = rng.normal(7.0, 1.0, size=10)

    rf = RandomForestRegressor(n_estimators=2, random_state=42)
    rf.fit(X, y)

    dest = tmp_path / "tamper_test"
    save_model_artifact(rf, {"test": True}, dest)

    # Tamper with model file
    model_file = dest / "model.joblib"
    with open(model_file, "ab") as f:
        f.write(b"TAMPER")

    with pytest.raises(ValueError, match="Model checksum mismatch"):
        load_model_artifact(dest, verify_checksums=True)
