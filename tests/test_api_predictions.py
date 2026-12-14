"""
FastAPI endpoint tests for Plan 4.5 & Plan 5.3 prediction endpoints.
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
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
from backend.prediction.export import DEFAULT_MAX_FILE_SIZE_BYTES, EXPORT_CSV_COLUMNS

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


# ---------------------------------------------------------------------------
# Plan 5.3 — Batch, Batch-CSV & Export REST Endpoints
# ---------------------------------------------------------------------------


def test_root_discovery_includes_plan_5_3_prediction_urls():
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["predictions_predict_url"] == "/api/predictions/predict"
    assert body["predictions_model_status_url"] == "/api/predictions/model-status"
    assert body["predictions_batch_url"] == "/api/predictions/batch"
    assert body["predictions_batch_csv_url"] == "/api/predictions/batch-csv"
    assert body["predictions_export_url"] == "/api/predictions/export"


def test_batch_json_endpoint_ranking_row_failures_and_original_smiles():
    salty_gefitinib = f"{GEFITINIB_SMILES}.Cl"
    payload = {
        "target_id": "egfr",
        "reference_smiles": GEFITINIB_SMILES,
        "sort_by": "predicted_pIC50",
        "candidates": [
            {"compound_id": "BAD_1", "smiles": "not_a_valid_smiles"},
            {"compound_id": "GEF_SALT", "smiles": salty_gefitinib},
            {"compound_id": "BENZ", "smiles": "c1ccccc1"},
        ],
    }
    resp = client.post("/api/predictions/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_submitted"] == 3
    assert body["summary"]["succeeded"] == 2
    assert body["summary"]["failed"] == 1
    assert body["summary"]["sort_direction"] == "descending"
    assert body["summary"]["model_artifact_sha256"] == APPROVED_MODEL_SHA256

    results = body["results"]
    assert [r["status"] for r in results] == ["SUCCESS", "SUCCESS", "FAILED"]
    assert [r["rank"] for r in results] == [1, 2, None]
    salt_row = next(r for r in results if r["compound_id"] == "GEF_SALT")
    assert salt_row["original_smiles"] == salty_gefitinib
    failed_row = results[2]
    assert failed_row["input_index"] == 0
    assert failed_row["predicted_pIC50"] is None
    assert failed_row["ad_distance"] is None


def test_strict_schema_rejects_client_input_index_and_extra_fields():
    for endpoint in ("/api/predictions/batch", "/api/predictions/export"):
        resp = client.post(
            endpoint,
            json={"candidates": [{"compound_id": "A", "smiles": "c1ccccc1", "input_index": 0}]},
        )
        assert resp.status_code == 422
        assert resp.headers["content-type"].startswith("application/problem+json")
        assert resp.json()["detail"]["code"] == "REQUEST_VALIDATION_ERROR"


def test_batch_csv_and_export_formats_headers_and_formula_safety():
    csv_bytes = (
        "compound_id,smiles\n"
        f"=SUM(A1:A2),{GEFITINIB_SMILES}\n"
        "BAD_ROW,-INVALID\n"
    ).encode("utf-8")

    # 1. batch-csv with response_format=json preserves original_smiles
    r_json = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("candidates.csv", csv_bytes, "text/csv")},
        data={"target_id": "egfr", "response_format": "json"},
    )
    assert r_json.status_code == 200
    j_body = r_json.json()
    assert j_body["summary"]["succeeded"] == 1
    assert j_body["summary"]["failed"] == 1
    assert j_body["results"][1]["original_smiles"] == "-INVALID"

    # 2. batch-csv with response_format=csv returns downloadable text/csv
    r_csv = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("candidates.csv", csv_bytes, "text/csv")},
        data={"target_id": "egfr", "response_format": "csv"},
    )
    assert r_csv.status_code == 200
    assert r_csv.headers["content-type"].startswith("text/csv")
    assert (
        r_csv.headers["content-disposition"]
        == 'attachment; filename="drugaffinity_predictions.csv"'
    )
    parsed_csv = list(csv.reader(io.StringIO(r_csv.text)))
    assert parsed_csv[0] == EXPORT_CSV_COLUMNS
    assert parsed_csv[1][2] == "'=SUM(A1:A2)"
    assert parsed_csv[2][4] == "'-INVALID"

    # 3. export endpoint returns downloadable text/csv
    r_export = client.post(
        "/api/predictions/export",
        json={
            "target_id": "egfr",
            "candidates": [
                {"compound_id": "=EVIL", "smiles": GEFITINIB_SMILES},
                {"compound_id": "BAD", "smiles": "bad_smiles"},
            ],
        },
    )
    assert r_export.status_code == 200
    assert r_export.headers["content-type"].startswith("text/csv")
    assert (
        r_export.headers["content-disposition"]
        == 'attachment; filename="drugaffinity_predictions.csv"'
    )
    parsed_export = list(csv.reader(io.StringIO(r_export.text)))
    assert parsed_export[0] == EXPORT_CSV_COLUMNS
    assert len(parsed_export) == 3

    # 4. Unsupported response_format -> 422 RFC-7807
    r_bad_fmt = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("candidates.csv", csv_bytes, "text/csv")},
        data={"target_id": "egfr", "response_format": "xml"},
    )
    assert r_bad_fmt.status_code == 422
    assert r_bad_fmt.headers["content-type"].startswith("application/problem+json")


def test_batch_limit_1000_accepted_and_1001_rejected_on_all_endpoints(
    monkeypatch: pytest.MonkeyPatch,
):
    # Track calls to predict_smiles to prove 1,001 never invokes inference
    inf = predictions_router.get_inference_service()
    orig_predict = inf.predict_smiles
    calls = 0

    def tracked_predict(smiles: str, target_id: str = "egfr"):
        nonlocal calls
        calls += 1
        return orig_predict(smiles, target_id=target_id)

    monkeypatch.setattr(inf, "predict_smiles", tracked_predict)

    candidates_1000 = [{"compound_id": f"C{i}", "smiles": "c1ccccc1"} for i in range(1000)]
    candidates_1001 = candidates_1000 + [{"compound_id": "C1000", "smiles": "c1ccccc1"}]
    csv_1000 = ("smiles\n" + ("c1ccccc1\n" * 1000)).encode("utf-8")
    csv_1001 = ("smiles\n" + ("c1ccccc1\n" * 1001)).encode("utf-8")

    # 1,001 rejected on all three endpoints with 0 inference calls
    r_b_1001 = client.post("/api/predictions/batch", json={"candidates": candidates_1001})
    assert r_b_1001.status_code == 422
    assert r_b_1001.headers["content-type"].startswith("application/problem+json")
    assert r_b_1001.json()["detail"]["code"] == "BATCH_SIZE_LIMIT_EXCEEDED"

    r_c_1001 = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("c.csv", csv_1001, "text/csv")},
    )
    assert r_c_1001.status_code == 422
    assert r_c_1001.headers["content-type"].startswith("application/problem+json")
    assert r_c_1001.json()["detail"]["code"] == "BATCH_SIZE_LIMIT_EXCEEDED"

    r_e_1001 = client.post("/api/predictions/export", json={"candidates": candidates_1001})
    assert r_e_1001.status_code == 422
    assert r_e_1001.headers["content-type"].startswith("application/problem+json")
    assert r_e_1001.json()["detail"]["code"] == "BATCH_SIZE_LIMIT_EXCEEDED"
    assert calls == 0

    # 1,000 accepted on all three endpoints
    r_b_1000 = client.post("/api/predictions/batch", json={"candidates": candidates_1000})
    assert r_b_1000.status_code == 200
    assert r_b_1000.json()["summary"]["total_submitted"] == 1000

    r_c_1000 = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("c.csv", csv_1000, "text/csv")},
    )
    assert r_c_1000.status_code == 200
    assert r_c_1000.json()["summary"]["total_submitted"] == 1000

    r_e_1000 = client.post("/api/predictions/export", json={"candidates": candidates_1000})
    assert r_e_1000.status_code == 200
    assert r_e_1000.headers["content-type"].startswith("text/csv")


def test_rfc7807_request_level_errors_and_integrity_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    # 400 Invalid reference SMILES
    r_ref = client.post(
        "/api/predictions/batch",
        json={"candidates": [{"smiles": "c1ccccc1"}], "reference_smiles": "BAD_REF"},
    )
    assert r_ref.status_code == 400
    assert r_ref.headers["content-type"].startswith("application/problem+json")
    assert r_ref.json()["detail"]["code"] == "INVALID_REFERENCE_SMILES"

    # 400 Missing reference for tanimoto_similarity sort
    r_sort_ref = client.post(
        "/api/predictions/batch",
        json={"candidates": [{"smiles": "c1ccccc1"}], "sort_by": "tanimoto_similarity"},
    )
    assert r_sort_ref.status_code == 400
    assert r_sort_ref.json()["detail"]["code"] == "MISSING_REFERENCE_FOR_SORT"

    # 400 Malformed / missing header / invalid UTF-8 CSV
    r_bad_csv = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("bad.csv", b"compound_id\n1\n", "text/csv")},
    )
    assert r_bad_csv.status_code == 400
    assert r_bad_csv.headers["content-type"].startswith("application/problem+json")
    assert r_bad_csv.json()["detail"]["code"] == "CSV_VALIDATION_ERROR"

    # 413 Oversized CSV upload (> 2 MiB)
    oversized = b"smiles\n" + (b"c1ccccc1\n" * ((DEFAULT_MAX_FILE_SIZE_BYTES // 9) + 100))
    assert len(oversized) > DEFAULT_MAX_FILE_SIZE_BYTES
    r_big = client.post(
        "/api/predictions/batch-csv",
        files={"file": ("big.csv", oversized, "text/csv")},
    )
    assert r_big.status_code == 413
    assert r_big.headers["content-type"].startswith("application/problem+json")
    assert r_big.json()["detail"]["code"] == "FILE_SIZE_LIMIT_EXCEEDED"

    # 404 Unsupported target
    r_target = client.post(
        "/api/predictions/batch",
        json={"target_id": "her2", "candidates": [{"smiles": "c1ccccc1"}]},
    )
    assert r_target.status_code == 404
    assert r_target.headers["content-type"].startswith("application/problem+json")
    assert r_target.json()["detail"]["code"] == "UNSUPPORTED_TARGET"

    # 503 Model integrity failure -> fail closed, no fallback predictions
    def _raise_integrity():
        raise ModelIntegrityError("tampered")

    monkeypatch.setattr(predictions_router, "get_inference_service", _raise_integrity)
    r_int = client.post(
        "/api/predictions/batch",
        json={"candidates": [{"smiles": "c1ccccc1"}]},
    )
    assert r_int.status_code == 503
    assert r_int.headers["content-type"].startswith("application/problem+json")
    assert r_int.json()["detail"]["code"] == "MODEL_INTEGRITY_FAILED"
    assert "results" not in r_int.json()


def test_concurrent_requests_reuse_singleton_safely():
    inf_before = predictions_router.get_inference_service()
    svc_before = predictions_router.get_candidate_prediction_service()

    def _call_batch(idx: int):
        r = client.post(
            "/api/predictions/batch",
            json={
                "target_id": "egfr",
                "candidates": [
                    {"compound_id": f"G_{idx}", "smiles": GEFITINIB_SMILES},
                    {"compound_id": f"B_{idx}", "smiles": "c1ccccc1"},
                ],
            },
        )
        assert r.status_code == 200
        return r.json()["results"][0]["predicted_pIC50"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        preds = list(pool.map(_call_batch, range(12)))

    assert all(p == pytest.approx(preds[0]) for p in preds)
    assert predictions_router.get_inference_service() is inf_before
    assert predictions_router.get_candidate_prediction_service() is svc_before
