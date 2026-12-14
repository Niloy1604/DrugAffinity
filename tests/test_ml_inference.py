"""
Unit tests for Plan 4.5 BioactivityInferenceService (fail-closed integrity,
standardization, Morgan FP, AD classification, and determinism).
"""

import json
import math
from pathlib import Path
import shutil
import pytest

from backend.ml.inference import (
    APPROVED_MANIFEST_SHA256,
    APPROVED_MODEL_SHA256,
    BioactivityInferenceService,
    InvalidSmilesError,
    ModelArtifactNotFoundError,
    ModelIntegrityError,
    UnsupportedTargetError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"


@pytest.fixture(scope="module")
def inference_service() -> BioactivityInferenceService:
    return BioactivityInferenceService(workspace_root=REPO_ROOT)


def test_predict_valid_smiles_and_ic50_conversion(inference_service: BioactivityInferenceService):
    res = inference_service.predict_smiles(GEFITINIB_SMILES)

    assert res.target_id == "egfr"
    assert res.original_smiles == GEFITINIB_SMILES
    assert res.standardized_smiles
    assert res.is_experimental_measurement is False
    assert math.isfinite(res.predicted_pIC50)
    assert res.estimated_ic50_nM == pytest.approx(10.0 ** (9.0 - res.predicted_pIC50), rel=1e-12)
    assert res.ad_status in {"IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"}
    assert 0.0 <= res.ad_distance <= 1.0
    assert res.ensemble_disagreement >= 0.0
    assert "NOT calibrated" in res.disagreement_interpretation_note
    assert res.model_artifact_sha256 == APPROVED_MODEL_SHA256
    assert res.manifest_sha256 == APPROVED_MANIFEST_SHA256


def test_predict_preserves_original_smiles_on_salt_stripping(inference_service: BioactivityInferenceService):
    salted = f"{GEFITINIB_SMILES}.Cl"
    res = inference_service.predict_smiles(salted)
    assert res.original_smiles == salted
    assert res.standardized_smiles != salted
    assert "salt" in " ".join(res.transformations_applied).lower() or len(res.transformations_applied) >= 1


def test_predict_deterministic_repeatability(inference_service: BioactivityInferenceService):
    r1 = inference_service.predict_smiles(GEFITINIB_SMILES)
    r2 = inference_service.predict_smiles(GEFITINIB_SMILES)
    assert r1 == r2


def test_predict_rejects_invalid_smiles_and_unsupported_target(inference_service: BioactivityInferenceService):
    with pytest.raises(InvalidSmilesError):
        inference_service.predict_smiles("not_a_valid_smiles")
    with pytest.raises(InvalidSmilesError):
        inference_service.predict_smiles("   ")
    with pytest.raises(UnsupportedTargetError):
        inference_service.predict_smiles(GEFITINIB_SMILES, target_id="her2")


def test_model_status_omits_local_paths_and_validity_claims(inference_service: BioactivityInferenceService):
    status = inference_service.get_model_status()
    serialized = json.dumps(status)
    assert status["target_id"] == "egfr"
    assert status["model_artifact_sha256"] == APPROVED_MODEL_SHA256
    assert status["manifest_sha256"] == APPROVED_MANIFEST_SHA256
    assert status["applicability_domain"]["n_reference_training_structures"] == 4423
    assert "do not establish clinical efficacy" in status["validity_notice"]
    assert "N:" not in serialized and "D:" not in serialized
    assert ".joblib" not in serialized and "models/" not in serialized


def test_fail_closed_on_missing_and_tampered_artifacts(tmp_path: Path):
    orig_model = REPO_ROOT / "models" / "final_rf_model.joblib"
    orig_meta = REPO_ROOT / "models" / "final_rf_model.meta.json"
    orig_manifest = REPO_ROOT / "data" / "ml" / "egfr" / "pre_test_freeze_manifest_py313_17.json"

    # 1. Missing model artifact
    with pytest.raises(ModelArtifactNotFoundError):
        BioactivityInferenceService(
            workspace_root=REPO_ROOT,
            model_path=tmp_path / "missing_model.joblib",
        )

    # 2. Tampered model binary
    tampered_model = tmp_path / "tampered_model.joblib"
    shutil.copy2(orig_model, tampered_model)
    with open(tampered_model, "ab") as f:
        f.write(b"TAMPER")
    with pytest.raises(ModelIntegrityError, match="Model binary SHA-256"):
        BioactivityInferenceService(workspace_root=REPO_ROOT, model_path=tampered_model)

    # 3. Tampered metadata model_artifact_sha256
    tampered_meta = tmp_path / "tampered_meta.json"
    meta_dict = json.loads(orig_meta.read_text(encoding="utf-8"))
    meta_dict["model_artifact_sha256"] = "0" * 64
    tampered_meta.write_text(json.dumps(meta_dict), encoding="utf-8")
    with pytest.raises(ModelIntegrityError, match="Model metadata artifact SHA-256"):
        BioactivityInferenceService(workspace_root=REPO_ROOT, metadata_path=tampered_meta)

    # 4. Tampered freeze manifest
    tampered_manifest = tmp_path / "tampered_manifest.json"
    tampered_manifest.write_bytes(orig_manifest.read_bytes() + b"\n")
    with pytest.raises(ModelIntegrityError, match="Freeze manifest SHA-256"):
        BioactivityInferenceService(workspace_root=REPO_ROOT, manifest_path=tampered_manifest)
