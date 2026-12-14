"""
Decoupled Bioactivity Inference Service for Plan 4.5.

Loads the frozen Sub-Plan 4.4.3 RandomForestRegressor artifact after strict
fail-closed SHA-256 verification of the freeze manifest, model metadata, and
model binary. Standardizes input SMILES via MolecularCleaner, generates
2048-bit Morgan fingerprints via MorganFingerprintGenerator, predicts pIC50
and estimated IC50 (nM), and computes frozen Applicability Domain status
and ensemble disagreement.
"""

import base64
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs

from backend.cheminformatics.fingerprints import MorganFingerprintGenerator
from backend.cheminformatics.models import FingerprintConfig
from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES
from backend.ml.domain import ApplicabilityDomain, compute_ensemble_disagreement
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus

APPROVED_MANIFEST_SHA256 = "e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337"
APPROVED_MODEL_SHA256 = "49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d"
EXPECTED_TRAIN_UNIQUE_STRUCTURES = 4423

DISAGREEMENT_INTERPRETATION_NOTE = (
    "Empirical standard deviation across the 100 Random Forest tree predictions (ddof=1); "
    "NOT calibrated predictive uncertainty, prediction confidence, or a credible/conformal interval."
)
MODEL_STATUS_VALIDITY_NOTICE = (
    "Model artifact availability and SHA-256 verification confirm file integrity only; "
    "they do not establish clinical efficacy or prospective experimental validity."
)


class InvalidSmilesError(ValueError):
    """Raised when input SMILES is empty, syntactically invalid, or fails valence sanitization."""


class UnsupportedTargetError(KeyError):
    """Raised when a prediction is requested for an unsupported biological target."""


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when a required model, metadata, manifest, or AD reference artifact is missing."""


class ModelIntegrityError(RuntimeError):
    """Raised when manifest, metadata, or model SHA-256 / parameter verification fails."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured computational bioactivity prediction result."""

    target_id: str
    original_smiles: str
    canonical_smiles: Optional[str]
    standardized_smiles: str
    standardization_status: str
    transformations_applied: List[str]
    predicted_pIC50: float
    estimated_ic50_nM: float
    ad_distance: float
    ad_status: str
    ad_d90_threshold: float
    ad_d99_threshold: float
    ensemble_disagreement: float
    disagreement_interpretation_note: str
    model_artifact_sha256: str
    manifest_sha256: str
    is_experimental_measurement: bool = False


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BioactivityInferenceService:
    """
    Fail-closed inference service wrapping the frozen Sub-Plan 4.4.3 EGFR model.
    """

    def __init__(
        self,
        workspace_root: Optional[Path] = None,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        manifest_path: Optional[Path] = None,
        standardized_csv_path: Optional[Path] = None,
        fingerprints_csv_path: Optional[Path] = None,
        split_indices_path: Optional[Path] = None,
        expected_manifest_sha256: str = APPROVED_MANIFEST_SHA256,
        expected_model_sha256: str = APPROVED_MODEL_SHA256,
    ) -> None:
        root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._model_path = (model_path or root / "models" / "final_rf_model.joblib").resolve()
        self._metadata_path = (metadata_path or root / "models" / "final_rf_model.meta.json").resolve()
        self._manifest_path = (
            manifest_path or root / "data" / "ml" / "egfr" / "pre_test_freeze_manifest_py313_17.json"
        ).resolve()
        self._standardized_csv_path = (
            standardized_csv_path or root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv"
        ).resolve()
        self._fingerprints_csv_path = (
            fingerprints_csv_path or root / "data" / "fingerprints" / "egfr" / "EGFR_compounds_fingerprints.csv"
        ).resolve()
        self._split_indices_path = (
            split_indices_path or root / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
        ).resolve()
        self._expected_manifest_sha256 = expected_manifest_sha256.lower()
        self._expected_model_sha256 = expected_model_sha256.lower()

        self._cleaner = MolecularCleaner(
            strip_salts=True,
            neutralize_charges=True,
            preserve_stereochemistry=True,
        )
        self._fp_generator = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

        self._manifest: Dict[str, Any] = {}
        self._metadata: Dict[str, Any] = {}
        self._manifest_sha256: str = ""
        self._model_sha256: str = ""
        self._model: Any = None
        self._ad: Optional[ApplicabilityDomain] = None
        self._d90: float = 0.0
        self._d99: float = 0.0

        self._load_and_verify()

    def _require_file(self, path: Path, label: str) -> None:
        if not path.exists() or not path.is_file():
            raise ModelArtifactNotFoundError(f"Required {label} artifact is missing.")

    def _load_and_verify(self) -> None:
        """Verify manifest, metadata, and model SHA-256 before loading into memory."""
        self._require_file(self._manifest_path, "freeze manifest")
        self._require_file(self._metadata_path, "model metadata")
        self._require_file(self._model_path, "model")
        self._require_file(self._standardized_csv_path, "standardized dataset")
        self._require_file(self._fingerprints_csv_path, "fingerprint library")
        self._require_file(self._split_indices_path, "scaffold split")

        # 1. Verify freeze manifest SHA-256
        actual_manifest_sha = _sha256_bytes(self._manifest_path).lower()
        if actual_manifest_sha != self._expected_manifest_sha256:
            raise ModelIntegrityError("Freeze manifest SHA-256 verification failed.")
        self._manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        self._manifest_sha256 = actual_manifest_sha

        # 2. Verify metadata consistency against approved model and manifest hashes
        self._metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
        meta_model_sha = str(self._metadata.get("model_artifact_sha256", "")).lower()
        meta_manifest_sha = str(
            self._metadata.get("environment_reference", {}).get("manifest_sha256", "")
        ).lower()
        if meta_model_sha != self._expected_model_sha256:
            raise ModelIntegrityError("Model metadata artifact SHA-256 mismatch.")
        if meta_manifest_sha != self._expected_manifest_sha256:
            raise ModelIntegrityError("Model metadata manifest SHA-256 mismatch.")

        # 3. Verify model artifact SHA-256 on disk before joblib.load()
        actual_model_sha = _sha256_bytes(self._model_path).lower()
        if actual_model_sha != self._expected_model_sha256:
            raise ModelIntegrityError("Model binary SHA-256 verification failed.")
        self._model_sha256 = actual_model_sha

        # 4. Load frozen model and verify structural invariants
        model = joblib.load(self._model_path)
        if not hasattr(model, "estimators_") or len(model.estimators_) != 100:
            raise ModelIntegrityError("Loaded model does not contain exactly 100 estimators.")
        if getattr(model, "n_features_in_", None) != 2048:
            raise ModelIntegrityError("Loaded model does not expect 2048 input features.")
        if model.get_params(deep=False) != self._metadata.get("hyperparameters"):
            raise ModelIntegrityError("Loaded model hyperparameters do not match metadata.")
        self._model = model

        # 5. Load frozen D90/D99 thresholds and 4,423 unique outer-training reference FPs
        ad_cfg = self._manifest["applicability_domain"]
        self._d90 = float(ad_cfg["d90_threshold"])
        self._d99 = float(ad_cfg["d99_threshold"])
        X_train_ref = self._load_outer_training_reference_fingerprints()
        self._ad = ApplicabilityDomain.from_dict(
            {"d90": self._d90, "d99": self._d99},
            X_train_ref=X_train_ref,
        )

    def _load_outer_training_reference_fingerprints(self) -> np.ndarray:
        """
        Load ONLY the 4,423 unique outer-training fingerprints for Applicability Domain
        distance computation. Never accesses outer-test or validation structures and
        never recalibrates D90/D99.
        """
        split_data = json.loads(self._split_indices_path.read_text(encoding="utf-8"))
        train_indices = split_data["train_indices"]

        df_hashes = pd.read_csv(self._standardized_csv_path, usecols=["structure_hash"])
        primary_mask = ~df_hashes["structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)
        primary_indices = df_hashes[primary_mask].index.to_numpy()
        train_physical_rows = sorted(set(primary_indices[train_indices]))
        train_unique_hashes = set(df_hashes.iloc[train_physical_rows]["structure_hash"].tolist())
        if len(train_unique_hashes) != EXPECTED_TRAIN_UNIQUE_STRUCTURES:
            raise ModelIntegrityError(
                f"Expected {EXPECTED_TRAIN_UNIQUE_STRUCTURES} unique training structures for AD, "
                f"found {len(train_unique_hashes)}."
            )

        fp_lookup: Dict[str, np.ndarray] = {}
        with open(self._fingerprints_csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sh = row["structure_hash"]
                if sh in train_unique_hashes and sh not in fp_lookup:
                    raw_bytes = base64.b64decode(row["fp_bytes_b64"], validate=True)
                    raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
                    fp_lookup[sh] = np.unpackbits(raw_u8, bitorder="little")

        if len(fp_lookup) != EXPECTED_TRAIN_UNIQUE_STRUCTURES:
            raise ModelIntegrityError("Incomplete outer-training fingerprint reference set for AD.")

        ordered_hashes = sorted(train_unique_hashes)
        X_ref = np.empty((EXPECTED_TRAIN_UNIQUE_STRUCTURES, 2048), dtype=np.uint8, order="C")
        for idx, sh in enumerate(ordered_hashes):
            X_ref[idx, :] = fp_lookup[sh]
        return X_ref

    def predict_smiles(self, smiles: str, target_id: str = "egfr") -> PredictionResult:
        """Validate, standardize, fingerprint, and predict pIC50 / IC50 for a single SMILES."""
        clean_target = (target_id or "").strip().lower()
        if clean_target != "egfr":
            raise UnsupportedTargetError(f"Unsupported target_id '{target_id}'. Only 'egfr' is available.")

        raw_smiles = "" if smiles is None else str(smiles)
        cleaned = self._cleaner.clean_smiles(raw_smiles)
        if (
            cleaned.status
            in (
                StandardizationStatus.FAILED_INVALID_SMILES,
                StandardizationStatus.FAILED_VALENCE_ERROR,
            )
            or not cleaned.standardized_smiles
        ):
            raise InvalidSmilesError(cleaned.error_message or "Invalid SMILES structure.")

        bitvect = self._fp_generator.generate_bitvect(cleaned.standardized_smiles)
        fp_u8 = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bitvect, fp_u8)

        X_u8 = np.ascontiguousarray(fp_u8.reshape(1, 2048), dtype=np.uint8)
        X_rf = np.ascontiguousarray(X_u8.astype(np.float32, order="C"))

        predicted_pic50 = float(self._model.predict(X_rf)[0])
        estimated_ic50_nm = float(10.0 ** (9.0 - predicted_pic50))

        assert self._ad is not None
        ad_distances, ad_statuses = self._ad.classify(X_u8)
        disagreement = compute_ensemble_disagreement(self._model, X_rf)

        return PredictionResult(
            target_id="egfr",
            original_smiles=raw_smiles,
            canonical_smiles=cleaned.canonical_smiles,
            standardized_smiles=cleaned.standardized_smiles,
            standardization_status=cleaned.status.value,
            transformations_applied=[t.step for t in cleaned.transformations_applied],
            predicted_pIC50=predicted_pic50,
            estimated_ic50_nM=estimated_ic50_nm,
            ad_distance=float(ad_distances[0]),
            ad_status=ad_statuses[0],
            ad_d90_threshold=self._d90,
            ad_d99_threshold=self._d99,
            ensemble_disagreement=float(disagreement[0]),
            disagreement_interpretation_note=DISAGREEMENT_INTERPRETATION_NOTE,
            model_artifact_sha256=self._model_sha256,
            manifest_sha256=self._manifest_sha256,
            is_experimental_measurement=False,
        )

    def get_model_status(self) -> Dict[str, Any]:
        """Return verified model provenance and AD thresholds without exposing local paths."""
        return {
            "target": self._metadata.get("target", "EGFR"),
            "target_id": "egfr",
            "chembl_target_id": self._metadata.get("chembl_target_id", "CHEMBL203"),
            "uniprot_id": self._metadata.get("uniprot_id", "P00533"),
            "model_name": self._metadata.get("model_name", "RandomForestRegressor"),
            "model_version": self._metadata.get("manifest_version", "1.0"),
            "manifest_version": self._manifest.get("manifest_version", "1.4.0"),
            "model_artifact_sha256": self._model_sha256,
            "manifest_sha256": self._manifest_sha256,
            "fingerprint_configuration": dict(self._metadata.get("fingerprint_configuration", {})),
            "applicability_domain": {
                "d90_threshold": self._d90,
                "d99_threshold": self._d99,
                "n_reference_training_structures": EXPECTED_TRAIN_UNIQUE_STRUCTURES,
                "calibration_policy": "frozen_outer_training_only",
            },
            "validity_notice": MODEL_STATUS_VALIDITY_NOTICE,
        }
