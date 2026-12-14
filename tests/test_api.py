"""
Standard Cross-Phase End-to-End System Tests (Plan 5.4).

Validates software behavior, cross-phase API integration (Phases 1-5),
OpenAPI schema contracts, determinism, and read-only frozen artifact integrity
using representative compounds. Does NOT duplicate unit/router tests already
covered in tests/test_prediction.py and tests/test_api_predictions.py, and does
NOT run the full 5,568-row T001 inference workflow during normal pytest runs
(see scripts/validate_t001_full.py for extended 5,568-row dataset validation).

Note: Scientific model-performance evaluation remains strictly the frozen
Phase 4.4 outer-test evaluation (data/predictions/egfr/outer_test_evaluation_report.json).
"""

import csv
import hashlib
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.main import app
from backend.ml.inference import APPROVED_MANIFEST_SHA256, APPROVED_MODEL_SHA256
from backend.prediction.export import EXPORT_CSV_COLUMNS

client = TestClient(app)

GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
SALTY_ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)[O-].[Na+]"

PHASE_4_4_EXTRA_HASHES = {
    "models/final_rf_model.joblib": APPROVED_MODEL_SHA256,
    "models/final_rf_model.meta.json": "c88fa6e58e85b67c5962b75ba73d0c961a5a0a95bff4fb6f84f8a0fd6abdf259",
    "data/predictions/egfr/outer_test_predictions.csv": "093aadfa2944fec7324cbe8ec4ad4dc4f4fe2f98c735fd362ffbfc43da8070ec",
    "data/predictions/egfr/outer_test_evaluation_report.json": "0119dcae1347fe097c06e0eb4156ce570f056c0018c040574bbc33a5084a0b50",
    "data/predictions/egfr/outer_test_evaluation_provenance.json": "6e43dca755f2228af3fdb71910e043df47e84afe407d4e586b16b0e4f71955bb",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def test_end_to_end_cross_phase_workflow_and_single_batch_parity():
    # Phase 1: Health & EGFR-only target registry
    assert client.get("/health").status_code == 200
    r_targets = client.get("/api/targets")
    assert r_targets.status_code == 200
    target_ids = [t["target_id"] for t in r_targets.json()]
    assert target_ids == ["egfr"]
    assert client.get("/api/targets/her2").status_code == 404

    # Phase 2: Preprocessing status
    assert client.get("/api/preprocessing/status").status_code == 200

    # Phase 3: Default reference & similarity screening
    r_def_ref = client.get("/api/similarity/default-reference")
    assert r_def_ref.status_code == 200
    default_ref_smiles = r_def_ref.json()["reference_compound"]["standardized_smiles"]
    r_screen = client.post(
        "/api/similarity/screen",
        json={"smiles": default_ref_smiles, "target_id": "egfr", "top_k": 3},
    )
    assert r_screen.status_code == 200

    # Phase 4.5: Model status & single-compound prediction
    r_status = client.get("/api/predictions/model-status")
    assert r_status.status_code == 200
    assert r_status.json()["model_artifact_sha256"] == APPROVED_MODEL_SHA256

    r_single = client.post(
        "/api/predictions/predict",
        json={"smiles": GEFITINIB_SMILES, "target_id": "egfr"},
    )
    assert r_single.status_code == 200
    single_body = r_single.json()

    # Phase 5: JSON batch using Phase 3 default reference + mixed valid/invalid rows
    batch_payload = {
        "target_id": "egfr",
        "reference_smiles": default_ref_smiles,
        "sort_by": "predicted_pIC50",
        "candidates": [
            {"compound_id": "INVALID_ROW", "smiles": "not_a_smiles"},
            {"compound_id": "GEF", "smiles": GEFITINIB_SMILES},
            {"compound_id": "ASP_SALT", "smiles": SALTY_ASPIRIN_SMILES},
        ],
    }
    r_batch = client.post("/api/predictions/batch", json=batch_payload)
    assert r_batch.status_code == 200
    batch_body = r_batch.json()
    assert batch_body["summary"]["total_submitted"] == 3
    assert batch_body["summary"]["succeeded"] == 2
    assert batch_body["summary"]["failed"] == 1
    assert batch_body["summary"]["reference_supplied"] is True

    # Single-compound vs batch parity
    gef_row = next(r for r in batch_body["results"] if r["compound_id"] == "GEF")
    assert gef_row["predicted_pIC50"] == pytest.approx(single_body["predicted_pIC50"])
    assert gef_row["estimated_ic50_nM"] == pytest.approx(single_body["estimated_ic50_nM"])
    assert gef_row["ad_distance"] == pytest.approx(single_body["ad_distance"])
    assert gef_row["ad_status"] == single_body["ad_status"]
    assert gef_row["ensemble_disagreement"] == pytest.approx(single_body["ensemble_disagreement"])
    assert gef_row["is_experimental_measurement"] is False

    # Preserved original_smiles and failed-row semantics
    salt_row = next(r for r in batch_body["results"] if r["compound_id"] == "ASP_SALT")
    assert salt_row["original_smiles"] == SALTY_ASPIRIN_SMILES
    fail_row = batch_body["results"][-1]
    assert fail_row["status"] == "FAILED"
    assert fail_row["rank"] is None
    assert fail_row["input_index"] == 0
    assert fail_row["predicted_pIC50"] is None

    # CSV upload & CSV export consistency
    csv_bytes = (
        "compound_id,smiles\n"
        "INVALID_ROW,not_a_smiles\n"
        f"GEF,{GEFITINIB_SMILES}\n"
        f"ASP_SALT,{SALTY_ASPIRIN_SMILES}\n"
    ).encode("utf-8")
    r_csv_export = client.post("/api/predictions/export", json=batch_payload)
    r_batch_csv = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("e2e.csv", csv_bytes, "text/csv")},
        data={
            "target_id": "egfr",
            "reference_smiles": default_ref_smiles,
            "sort_by": "predicted_pIC50",
            "response_format": "csv",
        },
    )
    assert r_csv_export.status_code == 200
    assert r_batch_csv.status_code == 200
    assert r_csv_export.text == r_batch_csv.text

    parsed = list(csv.reader(io.StringIO(r_csv_export.text)))
    assert parsed[0] == EXPORT_CSV_COLUMNS
    assert len(parsed) == 4


def test_end_to_end_api_repeatability():
    payload = {
        "target_id": "egfr",
        "reference_smiles": GEFITINIB_SMILES,
        "candidates": [
            {"compound_id": "C1", "smiles": GEFITINIB_SMILES},
            {"compound_id": "C2", "smiles": SALTY_ASPIRIN_SMILES},
            {"compound_id": "C3", "smiles": "bad_smiles"},
        ],
    }
    r1_json = client.post("/api/predictions/batch", json=payload)
    r2_json = client.post("/api/predictions/batch", json=payload)
    assert r1_json.status_code == 200 and r2_json.status_code == 200
    assert r1_json.json() == r2_json.json()

    r1_csv = client.post("/api/predictions/export", json=payload)
    r2_csv = client.post("/api/predictions/export", json=payload)
    assert r1_csv.status_code == 200 and r2_csv.status_code == 200
    assert r1_csv.text == r2_csv.text


def test_openapi_schema_routes_and_no_local_paths():
    r_openapi = client.get("/openapi.json")
    assert r_openapi.status_code == 200
    schema = r_openapi.json()
    paths = schema["paths"]

    for expected_path in (
        "/health",
        "/api/targets",
        "/api/preprocessing/status",
        "/api/similarity/screen",
        "/api/predictions/model-status",
        "/api/predictions/predict",
        "/api/predictions/batch",
        "/api/predictions/batch-csv",
        "/api/predictions/export",
    ):
        assert expected_path in paths

    cand_schema = schema["components"]["schemas"]["CandidateInputSchema"]
    assert cand_schema.get("additionalProperties") is False
    assert "input_index" not in cand_schema.get("properties", {})

    raw_schema = json.dumps(schema)
    assert "N:\\" not in raw_schema and "C:\\" not in raw_schema and ".joblib" not in raw_schema


def test_all_15_frozen_artifacts_match_approved_sha256():
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = repo_root / "data" / "ml" / "egfr" / "pre_test_freeze_manifest_py313_17.json"
    assert _sha256_file(manifest_path) == APPROVED_MANIFEST_SHA256

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_artifacts = manifest["artifact_checksums"]
    assert len(manifest_artifacts) == 9

    for rel_path, expected_sha in manifest_artifacts.items():
        actual_sha = _sha256_file(repo_root / rel_path)
        assert actual_sha == expected_sha.lower(), f"Frozen artifact mismatch: {rel_path}"

    for rel_path, expected_sha in PHASE_4_4_EXTRA_HASHES.items():
        actual_sha = _sha256_file(repo_root / rel_path)
        assert actual_sha == expected_sha.lower(), f"Phase 4.4 artifact mismatch: {rel_path}"
