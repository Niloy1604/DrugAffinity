"""
Production Model Bundle Serialization & Provenance Artifact Utilities.

Provides structured serialization and deserialization of finalized bioactivity models,
accompanying metadata, and evaluation reports with embedded SHA-256 provenance hashes.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib

from backend.ml.freeze import compute_file_sha256

logger = logging.getLogger(__name__)


@dataclass
class ModelArtifactBundle:
    """Container for serialized model artifacts and associated metadata."""
    model: Any
    metadata: Dict[str, Any]
    evaluation_report: Optional[Dict[str, Any]] = None
    artifact_directory: Optional[Path] = None
    checksums: Optional[Dict[str, str]] = None


def save_model_artifact(
    model: Any,
    metadata: Dict[str, Any],
    directory_path: Union[str, Path],
    evaluation_report: Optional[Dict[str, Any]] = None,
) -> ModelArtifactBundle:
    """
    Serialize finalized model, metadata, and evaluation report to disk.

    Creates:
    - model.joblib: Serialized scikit-learn model object
    - model_metadata.json: Metadata including hyperparameters, dataset provenance, AD thresholds
    - evaluation_report.json: Evaluation metrics, bootstrap CIs, and residual diagnostics

    Computes SHA-256 checksums for each file.

    Args:
        model: Trained scikit-learn regressor.
        metadata: Metadata dictionary.
        directory_path: Destination directory path.
        evaluation_report: Optional evaluation report dictionary.

    Returns:
        ModelArtifactBundle containing saved paths and checksums.
    """
    dest_dir = Path(directory_path)
    dest_dir.mkdir(parents=True, exist_ok=True)

    model_path = dest_dir / "model.joblib"
    meta_path = dest_dir / "model_metadata.json"
    eval_path = dest_dir / "evaluation_report.json"

    # 1. Serialize model via joblib
    joblib.dump(model, model_path, compress=3)

    # 2. Enrich metadata with serialization timestamp
    meta_copy = dict(metadata)
    meta_copy["serialized_at"] = datetime.now(timezone.utc).isoformat()
    meta_copy["model_file"] = model_path.name
    meta_copy["model_sha256"] = compute_file_sha256(model_path)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_copy, f, indent=2, sort_keys=True)

    # 3. Serialize evaluation report if provided
    if evaluation_report is not None:
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_report, f, indent=2, sort_keys=True)

    # Calculate checksums
    checksums = {
        "model.joblib": compute_file_sha256(model_path),
        "model_metadata.json": compute_file_sha256(meta_path),
    }
    if evaluation_report is not None:
        checksums["evaluation_report.json"] = compute_file_sha256(eval_path)

    return ModelArtifactBundle(
        model=model,
        metadata=meta_copy,
        evaluation_report=evaluation_report,
        artifact_directory=dest_dir,
        checksums=checksums,
    )


def load_model_artifact(
    directory_path: Union[str, Path],
    verify_checksums: bool = True,
) -> ModelArtifactBundle:
    """
    Deserialize model bundle from disk and verify artifact integrity.

    Args:
        directory_path: Directory containing model.joblib and model_metadata.json.
        verify_checksums: If True, verifies model.joblib against checksum in metadata.

    Returns:
        ModelArtifactBundle.
    """
    dest_dir = Path(directory_path)
    model_path = dest_dir / "model.joblib"
    meta_path = dest_dir / "model_metadata.json"
    eval_path = dest_dir / "evaluation_report.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    # Load metadata
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Optional checksum verification
    if verify_checksums and "model_sha256" in metadata:
        act_sha = compute_file_sha256(model_path)
        exp_sha = metadata["model_sha256"]
        if act_sha.lower() != exp_sha.lower():
            raise ValueError(f"Model checksum mismatch: expected {exp_sha}, got {act_sha}")

    # Load model via joblib
    model = joblib.load(model_path)

    # Load evaluation report if exists
    eval_report = None
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_report = json.load(f)

    checksums = {
        "model.joblib": compute_file_sha256(model_path),
        "model_metadata.json": compute_file_sha256(meta_path),
    }
    if eval_path.exists():
        checksums["evaluation_report.json"] = compute_file_sha256(eval_path)

    return ModelArtifactBundle(
        model=model,
        metadata=metadata,
        evaluation_report=eval_report,
        artifact_directory=dest_dir,
        checksums=checksums,
    )
