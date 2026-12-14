"""
FastAPI endpoint tests for Plan 4.5 /api/predictions/predict and /api/predictions/model-status.
"""

import json
from fastapi.testclient import TestClient
import pytest

from backend.api.routers import predictions as predictions_router
from backend.main import app
from backend.ml.inference import (
    APPROVED_MANIFEST_SHA256,
    APPROVED_MODEL_SHA256,
    ModelArtifactNotFoundError,
    ModelIntegrityError,
)

client = TestClient(app)
GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"


def test_model_status_endpoint_success():
    resp = client.get("/api/predictions/model-status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["target_id"] == "egfr"
    assert body["model_artifact_sha256"] == APPROVED_MODEL_SHA256
    assert body["manifest_sha256"] == APPROVED_MANIFEST_SHA256
    assert body["applicability_domain"]["n_reference_training_structures"] == 4423
    raw_text = json.dumps(body)
    assert "N:" not in raw_text and ".joblib" not in raw_text


def test_predict_endpoint_valid_smiles():
    resp = client.post("/api/predictions/predict", json={"smiles": GEFITINIB_SMILES, "target_id": "egfr"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["original_smiles"] == GEFITINIB_SMILES
    assert body["is_experimental_measurement"] is False
    assert body["estimated_ic50_nM"] == pytest.approx(10.0 ** (9.0 - body["predicted_pIC50"]), rel=1e-12)
    assert body["ad_status"] in {"IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"}
    assert body["ensemble_disagreement"] >= 0.0
    assert body["model_artifact_sha256"] == APPROVED_MODEL_SHA256


def test_predict_endpoint_error_responses(monkeypatch: pytest.MonkeyPatch):
    # 1. Invalid SMILES -> 400 RFC 7807
    r_bad = client.post("/api/predictions/predict", json={"smiles": "INVALID_SMILES_@@@", "target_id": "egfr"})
    assert r_bad.status_code == 400
    assert r_bad.json()["detail"]["code"] == "INVALID_SMILES"

    # 2. Empty SMILES -> 422 validation error
    r_empty = client.post("/api/predictions/predict", json={"smiles": "", "target_id": "egfr"})
    assert r_empty.status_code == 422

    # 3. Unsupported target -> 404 RFC 7807
    r_target = client.post("/api/predictions/predict", json={"smiles": GEFITINIB_SMILES, "target_id": "her2"})
    assert r_target.status_code == 404
    assert r_target.json()["detail"]["code"] == "UNSUPPORTED_TARGET"

    # 4. Missing artifact -> 503 RFC 7807 (no fallback prediction)
    def _raise_missing():
        raise ModelArtifactNotFoundError("missing")

    monkeypatch.setattr(predictions_router, "get_inference_service", _raise_missing)
    r_missing = client.post("/api/predictions/predict", json={"smiles": GEFITINIB_SMILES})
    assert r_missing.status_code == 503
    assert r_missing.json()["detail"]["code"] == "MODEL_ARTIFACT_MISSING"
    assert "predicted_pIC50" not in r_missing.json()

    # 5. Integrity failure -> 503 RFC 7807 (no fallback prediction)
    def _raise_integrity():
        raise ModelIntegrityError("checksum mismatch")

    monkeypatch.setattr(predictions_router, "get_inference_service", _raise_integrity)
    r_integrity = client.post("/api/predictions/predict", json={"smiles": GEFITINIB_SMILES})
    assert r_integrity.status_code == 503
    assert r_integrity.json()["detail"]["code"] == "MODEL_INTEGRITY_FAILED"

    # 6. Internal inference failure -> 500 RFC 7807
    def _raise_internal():
        raise RuntimeError("boom")

    monkeypatch.setattr(predictions_router, "get_inference_service", _raise_internal)
    r_internal = client.post("/api/predictions/predict", json={"smiles": GEFITINIB_SMILES})
    assert r_internal.status_code == 500
    assert r_internal.json()["detail"]["code"] == "INTERNAL_INFERENCE_ERROR"
