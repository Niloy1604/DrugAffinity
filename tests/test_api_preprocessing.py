"""
Integration Tests for Dataset Preprocessing REST Endpoints.

Verifies:
1. Successful preprocessing status retrieval (GET /api/preprocessing/status and /api/preprocessing/{target_id}/status).
2. Successful preprocessing report retrieval (GET /api/preprocessing/report and /api/preprocessing/{target_id}/report).
3. Correct record counts (5,568 input, 5,568 processed, 5,531 unique parent structures, 37 duplicate groups).
4. Correct model-ready and warning counts (5,568 model-ready, 5,446 READY_FOR_MODELING, 122 READY_WITH_WARNINGS, 0 excluded).
5. Correct target identification (egfr, EGFR, EGFR_compounds.csv).
6. Missing report handling (HTTP 404).
7. Missing processed dataset handling (HTTP 404).
8. Malformed report handling (HTTP 500).
9. Response schema validation against Pydantic models.
10. Strict immutability: zero mutation of existing dataset files.
"""

import hashlib
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.api.routers.preprocessing import get_preprocessing_service
from backend.api.schemas.preprocessing import (
    PreprocessingReportResponse,
    PreprocessingStatusResponse,
    StereochemistryAuditSchema,
)
from backend.main import app
from backend.preprocessing.service import PreprocessingService


@pytest.fixture
def client() -> TestClient:
    """Test client fixture for making HTTP requests against the FastAPI app."""
    # Clear any leftover dependency overrides
    app.dependency_overrides.clear()
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


class TestPreprocessingAPIEndpoints:
    """Test suite covering preprocessing status and report API endpoints."""

    def test_get_status_default_target_success(self, client: TestClient):
        """GET /api/preprocessing/status defaults to human EGFR and returns 200."""
        response = client.get("/api/preprocessing/status")
        assert response.status_code == 200
        data = response.json()

        # Validate schema via Pydantic model
        status_model = PreprocessingStatusResponse.model_validate(data)
        assert status_model.target_id == "egfr"
        assert status_model.dataset_identifier == "EGFR_compounds"
        assert status_model.source_dataset == "EGFR_compounds.csv"
        assert status_model.processing_status == "PROCESSED"

    def test_get_status_path_parameter_success(self, client: TestClient):
        """GET /api/preprocessing/egfr/status returns 200 with identical metadata."""
        response = client.get("/api/preprocessing/egfr/status")
        assert response.status_code == 200
        data = response.json()
        assert data["target_id"] == "egfr"
        assert data["input_record_count"] == 5568

    def test_get_status_case_insensitivity(self, client: TestClient):
        """GET /api/preprocessing/EGFR/status resolves case-insensitively."""
        response = client.get("/api/preprocessing/EGFR/status")
        assert response.status_code == 200
        assert response.json()["target_id"] == "egfr"

        response_query = client.get("/api/preprocessing/status?target_id=EGFR")
        assert response_query.status_code == 200
        assert response_query.json()["target_id"] == "egfr"

    def test_status_correct_record_counts(self, client: TestClient):
        """Status endpoint returns exact reconciled counts from Plan 2.3."""
        response = client.get("/api/preprocessing/status")
        assert response.status_code == 200
        data = response.json()

        assert data["input_record_count"] == 5568
        assert data["processed_record_count"] == 5568
        assert data["unique_standardized_structures"] == 5531
        assert data["duplicate_structure_groups"] == 37

    def test_status_correct_model_ready_and_warning_counts(self, client: TestClient):
        """Status endpoint returns exact model-ready, warning, and exclusion counts."""
        response = client.get("/api/preprocessing/status")
        assert response.status_code == 200
        data = response.json()

        assert data["model_ready_record_count"] == 5568
        assert data["excluded_record_count"] == 0
        assert data["warning_record_count"] == 122

        # Check artifact availability
        artifacts = data["processed_artifact_availability"]
        assert artifacts.get("standardized_csv") is True
        assert artifacts.get("preprocessing_report_json") is True
        assert artifacts.get("dataset_profile_json") is True

    def test_get_report_default_target_success(self, client: TestClient):
        """GET /api/preprocessing/report returns full validated audit report."""
        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        data = response.json()

        # Validate schema via Pydantic model
        report_model = PreprocessingReportResponse.model_validate(data)
        assert report_model.provenance_and_metadata.target == "EGFR"
        assert report_model.dataset_reconciliation.total_input_records == 5568
        assert report_model.dataset_reconciliation.total_output_records == 5568
        assert report_model.dataset_reconciliation.records_reconciled is True

    def test_get_report_path_parameter_success(self, client: TestClient):
        """GET /api/preprocessing/egfr/report returns 200."""
        response = client.get("/api/preprocessing/egfr/report")
        assert response.status_code == 200
        assert response.json()["provenance_and_metadata"]["target"] == "EGFR"

    def test_report_provenance_and_integrity_hashes(self, client: TestClient):
        """Report contains pre/post execution SHA-256 hashes verifying immutability."""
        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        prov = response.json()["provenance_and_metadata"]

        expected_hash = "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016"
        assert prov["raw_file_sha256_pre_execution"] == expected_hash
        assert prov["raw_file_sha256_post_execution"] == expected_hash
        assert prov["raw_file_integrity_verified"] is True
        assert "assay_id not provided in source CSV" in prov["source_metadata_absent_limitations"]

    def test_report_stereochemistry_audit(self, client: TestClient):
        """Report exposes accurate stereochemical metrics with descriptive double-bond terminology."""
        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        stereo = response.json()["stereochemistry_audit"]

        assert stereo["records_with_potential_stereocenters"] == 1267
        assert stereo["records_with_defined_stereocenters"] == 759
        assert stereo["records_with_undefined_stereocenters_only"] == 508
        # Descriptive field name for record count with defined E/Z double bond stereochemistry
        assert stereo["records_with_defined_double_bond_stereochemistry"] == 896
        # Backward-compatible alias
        assert stereo["records_with_defined_geometric_stereocenters"] == 896

    def test_schema_description_for_double_bond_stereochemistry(self):
        """Verify schema description accurately uses 'double bond with defined E/Z stereochemistry'."""
        field = StereochemistryAuditSchema.model_fields["records_with_defined_double_bond_stereochemistry"]
        assert field.description is not None
        assert "double bond with defined E/Z stereochemistry" in field.description
        assert "double-bond stereocenter" not in field.description

    def test_report_duplicate_audit_and_substantial_discrepancies(self, client: TestClient):
        """Report accurately details duplicate variance screening tiers and substantial discrepancies."""
        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        dup = response.json()["duplicate_structure_audit"]

        assert dup["unique_standardized_parent_structures"] == 5531
        assert dup["unique_duplicate_parent_structures"] == 37
        assert dup["total_records_in_duplicate_groups"] == 74
        assert dup["substantial_discrepancy_count"] == 2

        # Verify the two substantial discrepancy pairs
        discrepancies = dup["substantial_discrepancy_details"]
        assert len(discrepancies) == 2

        chembl_pair_1 = set(discrepancies[0]["chembl_ids"])
        chembl_pair_2 = set(discrepancies[1]["chembl_ids"])
        assert chembl_pair_1 == {"CHEMBL35820", "CHEMBL1204199"}
        assert chembl_pair_2 == {"CHEMBL29197", "CHEMBL1204168"}

    def test_report_bioactivity_distribution_metrics(self, client: TestClient):
        """Report contains mathematically verified seven-point distributions."""
        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        dist = response.json()["bioactivity_distribution_metrics"]

        ic50_stats = dist["statistics_ic50_nM_model_ready"]
        pic50_stats = dist["statistics_calculated_pIC50_model_ready"]

        assert ic50_stats["count"] == 5568
        assert ic50_stats["min"] == 0.003
        assert ic50_stats["q1_25pct"] == 19.0
        assert ic50_stats["median"] == 200.0
        assert ic50_stats["q3_75pct"] == 2735.0
        assert ic50_stats["max"] == 25000000.0

        assert pic50_stats["count"] == 5568
        assert pic50_stats["min"] == 1.6021
        assert pic50_stats["q1_25pct"] == 5.563
        assert pic50_stats["median"] == 6.699
        assert pic50_stats["q3_75pct"] == 7.7212
        assert pic50_stats["max"] == 11.5229

    def test_unknown_target_returns_404(self, client: TestClient):
        """Requesting an unregistered target returns HTTP 404."""
        res_status = client.get("/api/preprocessing/unknown_target/status")
        assert res_status.status_code == 404
        assert "not found" in res_status.json()["detail"].lower()

        res_report = client.get("/api/preprocessing/report?target_id=non_existent")
        assert res_report.status_code == 404
        assert "not found" in res_report.json()["detail"].lower()

    def test_missing_report_handling(self, client: TestClient, tmp_path: Path):
        """If preprocessing report file is missing, returns HTTP 404 without crashing."""
        # Setup temporary isolated data dir with no report
        empty_service = PreprocessingService(data_dir=tmp_path)
        app.dependency_overrides[get_preprocessing_service] = lambda: empty_service

        res_status = client.get("/api/preprocessing/status")
        assert res_status.status_code == 404
        assert "not found" in res_status.json()["detail"].lower()

        res_report = client.get("/api/preprocessing/report")
        assert res_report.status_code == 404
        assert "not found" in res_report.json()["detail"].lower()

    def test_missing_processed_dataset_handling(self, client: TestClient, tmp_path: Path):
        """If report exists but standardized dataset CSV is missing, returns HTTP 404."""
        # Create report but no CSV
        target_dir = tmp_path / "processed" / "egfr"
        target_dir.mkdir(parents=True, exist_ok=True)
        report_file = target_dir / "EGFR_preprocessing_report.json"
        report_file.write_text('{"provenance_and_metadata": {"target": "EGFR"}}', encoding="utf-8")

        mock_service = PreprocessingService(data_dir=tmp_path)
        app.dependency_overrides[get_preprocessing_service] = lambda: mock_service

        res_status = client.get("/api/preprocessing/status")
        assert res_status.status_code == 404
        assert "standardized dataset csv not found" in res_status.json()["detail"].lower()

        res_report = client.get("/api/preprocessing/report")
        assert res_report.status_code == 404
        assert "standardized dataset csv not found" in res_report.json()["detail"].lower()

    def test_malformed_report_handling(self, client: TestClient, tmp_path: Path):
        """If report JSON is corrupted or unparseable, returns HTTP 500 with safe error detail."""
        target_dir = tmp_path / "processed" / "egfr"
        target_dir.mkdir(parents=True, exist_ok=True)
        # Create CSV so missing CSV doesn't trigger first
        csv_file = target_dir / "EGFR_compounds_standardized.csv"
        csv_file.write_text("header1,header2\n", encoding="utf-8")
        # Create malformed report JSON
        report_file = target_dir / "EGFR_preprocessing_report.json"
        report_file.write_text("{ this is completely invalid JSON :::", encoding="utf-8")

        mock_service = PreprocessingService(data_dir=tmp_path)
        app.dependency_overrides[get_preprocessing_service] = lambda: mock_service

        res_status = client.get("/api/preprocessing/status")
        assert res_status.status_code == 500
        assert res_status.json()["detail"] == "Preprocessing report for target 'egfr' is malformed or unreadable."

        res_report = client.get("/api/preprocessing/report")
        assert res_report.status_code == 500
        assert res_report.json()["detail"] == "Preprocessing report for target 'egfr' is malformed or unreadable."

    def test_complete_report_field_serialization_coverage(self, client: TestClient):
        """Verify that every scientific audit field in the stored report is exposed in the API response."""
        stored_report_path = Path("data/processed/egfr/EGFR_preprocessing_report.json")
        with open(stored_report_path, "r", encoding="utf-8") as f:
            stored_report = json.load(f)

        response = client.get("/api/preprocessing/report")
        assert response.status_code == 200
        api_data = response.json()

        def assert_keys_present_recursively(source: dict, target: dict, breadcrumb: str = ""):
            for key, val in source.items():
                path = f"{breadcrumb}.{key}" if breadcrumb else key
                assert key in target, f"Missing field in API serialization: '{path}'"
                if isinstance(val, dict):
                    assert isinstance(target[key], dict), f"Field '{path}' is not a dict"
                    assert_keys_present_recursively(val, target[key], path)
                elif isinstance(val, list) and val and isinstance(val[0], dict):
                    assert isinstance(target[key], list), f"Field '{path}' is not a list"
                    assert len(target[key]) == len(val), f"List length mismatch at '{path}'"
                    for idx, item in enumerate(val):
                        assert_keys_present_recursively(item, target[key][idx], f"{path}[{idx}]")
                else:
                    assert target[key] == val, f"Value mismatch at '{path}': expected {val}, got {target[key]}"

        assert_keys_present_recursively(stored_report, api_data)

    def test_error_responses_contain_no_internal_paths_or_stack_traces(
        self, client: TestClient, tmp_path: Path
    ):
        """Verify that HTTP 404 and 500 error responses never leak internal filesystem paths or tracebacks."""
        # 1. Unregistered target
        res1 = client.get("/api/preprocessing/unregistered_target/status")
        assert res1.status_code == 404
        detail1 = res1.json()["detail"]

        # 2. Missing report
        empty_service = PreprocessingService(data_dir=tmp_path)
        app.dependency_overrides[get_preprocessing_service] = lambda: empty_service
        res2 = client.get("/api/preprocessing/status")
        assert res2.status_code == 404
        detail2 = res2.json()["detail"]

        # 3. Missing CSV
        target_dir = tmp_path / "processed" / "egfr"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "EGFR_preprocessing_report.json").write_text("{}", encoding="utf-8")
        res3 = client.get("/api/preprocessing/report")
        assert res3.status_code == 404
        detail3 = res3.json()["detail"]

        # 4. Malformed report
        (target_dir / "EGFR_compounds_standardized.csv").write_text("a,b\n", encoding="utf-8")
        (target_dir / "EGFR_preprocessing_report.json").write_text("{ corrupt", encoding="utf-8")
        res4 = client.get("/api/preprocessing/report")
        assert res4.status_code == 500
        detail4 = res4.json()["detail"]

        # Common checks across all error details
        for d in [detail1, detail2, detail3, detail4]:
            assert "D:" not in d
            assert "C:" not in d
            assert "\\" not in d
            assert "data/" not in d
            assert "Traceback" not in d
            assert "File " not in d
            assert "Exception" not in d
            assert "JSONDecodeError" not in d
            assert "FileNotFoundError" not in d

    def test_openapi_schema_documents_preprocessing_endpoints(self, client: TestClient):
        """FastAPI OpenAPI schema documents /api/preprocessing endpoints and response models."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        paths = schema.get("paths", {})

        assert "/api/preprocessing/status" in paths
        assert "/api/preprocessing/{target_id}/status" in paths
        assert "/api/preprocessing/report" in paths
        assert "/api/preprocessing/{target_id}/report" in paths

        # Verify response schemas are registered
        components = schema.get("components", {}).get("schemas", {})
        assert "PreprocessingStatusResponse" in components
        assert "PreprocessingReportResponse" in components

    def test_dataset_immutability_preserved_during_api_calls(self, client: TestClient):
        """Verify that executing API endpoints does not mutate raw or processed dataset files."""
        raw_path = Path("data/raw/egfr/EGFR_compounds.csv")
        proc_csv_path = Path("data/processed/egfr/EGFR_compounds_standardized.csv")
        report_path = Path("data/processed/egfr/EGFR_preprocessing_report.json")

        # Capture pre-call checksums and sizes
        raw_sha_pre = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        raw_size_pre = raw_path.stat().st_size
        proc_sha_pre = hashlib.sha256(proc_csv_path.read_bytes()).hexdigest()
        proc_size_pre = proc_csv_path.stat().st_size
        rep_sha_pre = hashlib.sha256(report_path.read_bytes()).hexdigest()
        rep_size_pre = report_path.stat().st_size

        # Perform multiple API calls
        r1 = client.get("/api/preprocessing/status")
        assert r1.status_code == 200
        r2 = client.get("/api/preprocessing/report")
        assert r2.status_code == 200
        r3 = client.get("/api/preprocessing/egfr/status")
        assert r3.status_code == 200
        r4 = client.get("/api/preprocessing/egfr/report")
        assert r4.status_code == 200

        # Verify post-call checksums and sizes are strictly identical
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_sha_pre
        assert raw_path.stat().st_size == raw_size_pre
        assert hashlib.sha256(proc_csv_path.read_bytes()).hexdigest() == proc_sha_pre
        assert proc_csv_path.stat().st_size == proc_size_pre
        assert hashlib.sha256(report_path.read_bytes()).hexdigest() == rep_sha_pre
        assert report_path.stat().st_size == rep_size_pre

