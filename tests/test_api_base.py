"""
API Integration tests for DrugAffinity FastAPI backend.
Verifies:
- Root welcome endpoint (/)
- Health check endpoints (/health and /api/health)
- Target listing endpoint (/api/targets)
- Target details endpoint (/api/targets/egfr)
- Target not found 404 handling (/api/targets/unknown)
- Swagger OpenAPI documentation endpoint (/docs) and schema (/openapi.json)
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client() -> TestClient:
    """Test client fixture for making HTTP requests against the FastAPI app."""
    return TestClient(app)


class TestAPIEndpoints:
    def test_root_endpoint_returns_welcome_and_links(self, client: TestClient):
        """GET / should return 200 with service links."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "Welcome to DrugAffinity" in data["message"]
        assert data["docs_url"] == "/docs"
        assert data["health_check"] == "/health"

    def test_health_check_endpoint(self, client: TestClient):
        """GET /health should return 200 and 'healthy' status."""
        for path in ["/health", "/api/health"]:
            response = client.get(path)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert data["app"] == "DrugAffinity API"
            assert "version" in data
            assert "timestamp" in data

    def test_list_targets_returns_human_egfr(self, client: TestClient):
        """GET /api/targets should return a list containing human EGFR."""
        response = client.get("/api/targets")
        assert response.status_code == 200
        targets = response.json()
        assert isinstance(targets, list)
        assert len(targets) >= 1

        egfr_matches = [t for t in targets if t["target_id"] == "egfr"]
        assert len(egfr_matches) == 1
        egfr = egfr_matches[0]
        assert egfr["name"] == "Epidermal Growth Factor Receptor"
        assert egfr["organism"] == "Homo sapiens"
        assert egfr["uniprot_id"] == "P00533"
        assert egfr["chembl_id"] == "CHEMBL203"
        assert egfr["gene_symbol"] == "EGFR"
        assert egfr["is_active"] is True

    def test_get_egfr_target_by_id(self, client: TestClient):
        """GET /api/targets/egfr should return full EGFR metadata."""
        response = client.get("/api/targets/egfr")
        assert response.status_code == 200
        egfr = response.json()
        assert egfr["target_id"] == "egfr"
        assert egfr["uniprot_id"] == "P00533"
        assert egfr["chembl_id"] == "CHEMBL203"

    def test_get_egfr_case_insensitive_url(self, client: TestClient):
        """GET /api/targets/EGFR should resolve to 'egfr'."""
        response = client.get("/api/targets/EGFR")
        assert response.status_code == 200
        assert response.json()["target_id"] == "egfr"

    def test_get_unknown_target_returns_404(self, client: TestClient):
        """GET /api/targets/non_existent should return 404 with helpful error message."""
        response = client.get("/api/targets/non_existent_target")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_swagger_ui_endpoint(self, client: TestClient):
        """GET /docs should return 200 HTML for Swagger UI."""
        response = client.get("/docs")
        assert response.status_code == 200
        assert "swagger-ui" in response.text.lower() or "html" in response.headers.get("content-type", "")

    def test_openapi_json_schema_valid(self, client: TestClient):
        """GET /openapi.json should return 200 with OpenAPI schema definitions."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "DrugAffinity API"
        assert "/health" in schema["paths"]
        assert "/api/targets" in schema["paths"]
        assert "/api/targets/{target_id}" in schema["paths"]
        assert "/api/preprocessing/status" in schema["paths"]
        assert "/api/preprocessing/report" in schema["paths"]

