"""
API Integration tests for Cheminformatics & Similarity REST Endpoints.

Verifies:
1. Default screening (Gefitinib 200 OK, rank 1 score 1.0, is_exact_match=True).
2. Path parameter routing (POST /api/similarity/screen/egfr).
3. Case-insensitive target lookup (POST /api/similarity/screen/EGFR).
4. Target ID precedence & conflict rejection (400 Bad Request with CONFLICTING_TARGET_IDENTIFIER).
5. Unknown target rejection (404 Not Found with TARGET_NOT_FOUND).
6. Chemical validation rejections (empty, whitespace, syntax errors, valence errors).
7. RFC 7807 Problem Details schema compliance across all error responses.
8. Top-K parameter validation and truncation.
9. Minimum similarity threshold filtering.
10. Exact-match identification via structure hash.
11. Exclude exact matches behavior (filters self-match, preserves fingerprint-equivalent isomers).
12. Depiction resource decoupling (top_k vs max_depictions).
13. Depiction formats (svg, png, both).
14. Depiction suppression (include_depictions=False or max_depictions=0).
15. Standalone depiction endpoint (POST /api/similarity/depict).
16. Target library status endpoint (GET /api/similarity/status).
17. Empirical artifact integrity verification (actual disk hash vs expected manifest).
18. Default benchmark reference endpoint (GET /api/similarity/default-reference).
19. Un-averaged replicate assay record preservation.
20. Mandatory scientific disclaimer presence in all screening responses.
21. Zero artifact mutation during API calls.
22. Concurrent screening requests & shared service-cache safety.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app

GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
BENZENE_SMILES = "c1ccccc1"

CANONICAL_ARTIFACT_HASHES = {
    "data/raw/egfr/EGFR_compounds.csv": "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016",
    "data/processed/egfr/EGFR_compounds_standardized.csv": "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792",
    "data/processed/egfr/EGFR_preprocessing_report.json": "1bbf1fd31f521f85ab7516ef8af5d4cad18de67b0fad8291e2aa36cb01c5c364",
    "data/fingerprints/egfr/EGFR_compounds_fingerprints.csv": "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702",
    "data/fingerprints/egfr/EGFR_compounds_fingerprints.meta.json": "d5d80f511c2ce17eb619839b2764324eccff64f2b25984b2045956227f8e0a2c",
    "data/fingerprints/egfr/EGFR_compounds_record_map.csv": "3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402",
    "data/fingerprints/egfr/EGFR_compounds_record_map.meta.json": "1efaa6982a4c63be8790521edabb50832da9f4db62afcaf3e8928b60d32b17df",
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Test client fixture for making requests against the FastAPI app."""
    app = create_app()
    return TestClient(app)


# 1. Default screening
def test_default_screening_gefitinib(client: TestClient):
    """POST /api/similarity/screen with Gefitinib returns 200, score 1.0, is_exact_match=True."""
    payload = {
        "smiles": GEFITINIB_SMILES,
        "compound_name": "Gefitinib",
        "top_k": 10,
    }
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["target_id"] == "egfr"
    assert data["reference_compound"]["standardized_smiles"] == GEFITINIB_SMILES
    assert data["reference_depiction"] is not None
    assert "<svg" in data["reference_depiction"]["svg_content"]
    assert len(data["results"]) == 10

    # Rank 1 must be exact match
    top_cand = data["results"][0]
    assert top_cand["rank"] == 1
    assert abs(top_cand["similarity_score"] - 1.0) < 1e-9
    assert top_cand["is_exact_match"] is True
    assert top_cand["standardized_smiles"] == GEFITINIB_SMILES
    assert top_cand["depiction"] is not None
    assert "<svg" in top_cand["depiction"]["svg_content"]


# 2. Path parameter routing
def test_path_parameter_routing(client: TestClient):
    """POST /api/similarity/screen/egfr routes identically."""
    payload = {"smiles": GEFITINIB_SMILES, "top_k": 5}
    response = client.post("/api/similarity/screen/egfr", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["target_id"] == "egfr"
    assert len(data["results"]) == 5


# 3. Case-insensitive target lookup
def test_case_insensitive_target_lookup(client: TestClient):
    """POST /api/similarity/screen/EGFR resolves case-insensitively."""
    payload = {"smiles": BENZENE_SMILES, "top_k": 3}
    response = client.post("/api/similarity/screen/EGFR", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["target_id"] == "egfr"


# 4. Target ID precedence & conflict rejection
def test_target_id_conflict_rejected(client: TestClient):
    """Conflicting target IDs between path and body must return 400 Bad Request."""
    payload = {
        "target_id": "braf",
        "smiles": GEFITINIB_SMILES,
    }
    response = client.post("/api/similarity/screen/egfr", json=payload)
    assert response.status_code == 400
    data = response.json()
    problem = data.get("detail", data)
    assert problem["code"] == "CONFLICTING_TARGET_IDENTIFIER"
    assert "Conflicting target identifiers" in problem["detail"]


# 5. Unknown target rejection
def test_unknown_target_not_found(client: TestClient):
    """Screening against unknown target returns 404 Not Found."""
    payload = {"smiles": GEFITINIB_SMILES}
    response = client.post("/api/similarity/screen/unknown_protein_xyz", json=payload)
    assert response.status_code == 404
    data = response.json()
    problem = data.get("detail", data)
    assert problem["code"] == "TARGET_NOT_FOUND"


# 6. Chemical validation rejections
@pytest.mark.parametrize(
    "bad_smiles",
    ["", "   ", "nan", "null", "C1CC(INVALID", "C(=O)(=O)(=O)C"],
)
def test_chemical_validation_rejections(client: TestClient, bad_smiles: str):
    """Empty, whitespace, syntax error, or valence error SMILES return 400 Bad Request."""
    payload = {"smiles": bad_smiles}
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 400
    data = response.json()
    problem = data.get("detail", data)
    assert problem["code"] == "INVALID_REFERENCE_STRUCTURE"


# 7. RFC 7807 Problem Details schema compliance
def test_rfc7807_problem_details_conformance(client: TestClient):
    """Verify problem responses contain RFC 7807 fields."""
    response = client.post("/api/similarity/screen", json={"smiles": "INVALID"})
    assert response.status_code == 400
    assert response.headers.get("content-type") == "application/problem+json"
    problem = response.json()["detail"]
    assert "type" in problem
    assert "title" in problem
    assert "status" in problem
    assert "detail" in problem
    assert "instance" in problem
    assert "code" in problem


# 8. Top-K parameter validation and truncation
def test_top_k_parameter_and_validation(client: TestClient):
    """top_k=7 returns 7 results; top_k=0 or top_k=2000 returns 422."""
    res_valid = client.post("/api/similarity/screen", json={"smiles": GEFITINIB_SMILES, "top_k": 7})
    assert res_valid.status_code == 200
    assert len(res_valid.json()["results"]) == 7

    res_zero = client.post("/api/similarity/screen", json={"smiles": GEFITINIB_SMILES, "top_k": 0})
    assert res_zero.status_code == 422

    res_huge = client.post("/api/similarity/screen", json={"smiles": GEFITINIB_SMILES, "top_k": 2000})
    assert res_huge.status_code == 422


# 9. Minimum similarity threshold filtering
def test_min_similarity_threshold(client: TestClient):
    """min_similarity=0.75 returns only candidates with score >= 0.75."""
    payload = {"smiles": GEFITINIB_SMILES, "min_similarity": 0.75}
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()
    for cand in data["results"]:
        assert cand["similarity_score"] >= 0.75


# 10. Exact-match identification via structure hash
def test_exact_match_identification_via_structure_hash(client: TestClient):
    """is_exact_match is evaluated exclusively on standardized structure hash equality."""
    payload = {"smiles": GEFITINIB_SMILES, "top_k": 5}
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()
    ref_hash = data["reference_compound"]["structure_hash"]

    for cand in data["results"]:
        if cand["structure_hash"] == ref_hash:
            assert cand["is_exact_match"] is True
        else:
            assert cand["is_exact_match"] is False


# 11. Exclude exact matches behavior
def test_exclude_exact_matches_behavior(client: TestClient):
    """exclude_exact_matches=True filters out self-match while retaining other structures."""
    payload = {
        "smiles": GEFITINIB_SMILES,
        "exclude_exact_matches": True,
        "top_k": 5,
    }
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()
    ref_hash = data["reference_compound"]["structure_hash"]

    # Gefitinib self-match must NOT be present
    for cand in data["results"]:
        assert cand["structure_hash"] != ref_hash
        assert cand["is_exact_match"] is False


# 12. Depiction resource decoupling (top_k vs max_depictions)
def test_depiction_resource_decoupling(client: TestClient):
    """top_k=20 with max_depictions=3 returns 20 results, but only first 3 have depictions."""
    payload = {
        "smiles": GEFITINIB_SMILES,
        "top_k": 20,
        "max_depictions": 3,
        "include_depictions": True,
    }
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert len(data["results"]) == 20
    for i in range(3):
        assert data["results"][i]["depiction"] is not None
        assert "<svg" in data["results"][i]["depiction"]["svg_content"]

    for i in range(3, 20):
        assert data["results"][i]["depiction"] is None
        assert data["results"][i]["standardized_smiles"] is not None


# 13. Depiction formats (svg, png, both)
def test_depiction_formats(client: TestClient):
    """Verify svg, png, and both depiction formats."""
    # PNG format
    payload_png = {
        "smiles": BENZENE_SMILES,
        "top_k": 2,
        "depiction_format": "png",
    }
    res_png = client.post("/api/similarity/screen", json=payload_png)
    assert res_png.status_code == 200
    dep_png = res_png.json()["results"][0]["depiction"]
    assert dep_png["format"] == "png"
    assert dep_png["png_base64"] is not None
    assert dep_png["svg_content"] is None

    # BOTH format
    payload_both = {
        "smiles": BENZENE_SMILES,
        "top_k": 2,
        "depiction_format": "both",
    }
    res_both = client.post("/api/similarity/screen", json=payload_both)
    assert res_both.status_code == 200
    dep_both = res_both.json()["results"][0]["depiction"]
    assert dep_both["format"] == "both"
    assert dep_both["svg_content"] is not None
    assert dep_both["png_base64"] is not None


# 14. Depiction suppression
def test_depiction_suppression(client: TestClient):
    """include_depictions=False leaves depiction=None for all candidates."""
    payload = {
        "smiles": GEFITINIB_SMILES,
        "top_k": 10,
        "include_depictions": False,
    }
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["reference_depiction"] is None
    for cand in data["results"]:
        assert cand["depiction"] is None


# 15. Standalone depiction endpoint
def test_standalone_depiction_endpoint(client: TestClient):
    """POST /api/similarity/depict renders valid molecule and rejects invalid SMILES."""
    res_valid = client.post("/api/similarity/depict", json={"smiles": "c1ccccc1", "compound_name": "Benzene"})
    assert res_valid.status_code == 200
    dep = res_valid.json()
    assert dep["status"] == "SUCCESS"
    assert "<svg" in dep["svg_content"]

    res_bad = client.post("/api/similarity/depict", json={"smiles": "BAD_SMILES"})
    assert res_bad.status_code == 400


# 16. Target library status endpoint
def test_target_library_status_endpoint(client: TestClient):
    """GET /api/similarity/status returns ready status and counts."""
    response = client.get("/api/similarity/status")
    assert response.status_code == 200
    data = response.json()
    assert data["target_id"] == "egfr"
    assert data["is_ready"] is True
    assert data["total_unique_structures"] == 5531
    assert data["total_mapped_records"] == 5568


# 17. Empirical artifact integrity verification
def test_empirical_artifact_integrity_verification(client: TestClient):
    """Status endpoint reports expected vs actual SHA-256 computed from disk bytes."""
    response = client.get("/api/similarity/status")
    assert response.status_code == 200
    data = response.json()

    fp_art = data["fingerprints_artifact"]
    assert fp_art["verified"] is True
    assert fp_art["verification_status"] == "VERIFIED"
    assert fp_art["actual_sha256"] == CANONICAL_ARTIFACT_HASHES["data/fingerprints/egfr/EGFR_compounds_fingerprints.csv"]
    assert fp_art["expected_sha256"] == fp_art["actual_sha256"]

    map_art = data["record_map_artifact"]
    assert map_art["verified"] is True
    assert map_art["verification_status"] == "VERIFIED"
    assert map_art["actual_sha256"] == CANONICAL_ARTIFACT_HASHES["data/fingerprints/egfr/EGFR_compounds_record_map.csv"]
    assert map_art["expected_sha256"] == map_art["actual_sha256"]

    assert data["source_dataset_hash_matches_record_map"] is True


# 18. Default benchmark reference endpoint
def test_default_reference_endpoint(client: TestClient):
    """GET /api/similarity/default-reference returns Gefitinib structure and depiction."""
    response = client.get("/api/similarity/default-reference")
    assert response.status_code == 200
    data = response.json()
    assert data["compound_name"] == "Gefitinib"
    assert data["molecule_chembl_id"] == "CHEMBL939"
    assert data["reference_compound"]["standardized_smiles"] == GEFITINIB_SMILES
    assert data["depiction"] is not None


# 19. Un-averaged replicate assay record preservation
def test_un_averaged_replicate_assay_records(client: TestClient):
    """Structures with replicate records return separate, un-averaged records in the candidate detail."""
    # Screen structure known to have duplicate experimental records in EGFR dataset (replicate_count=2)
    duplicate_compound_smiles = "CCOc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC"
    payload = {"smiles": duplicate_compound_smiles, "top_k": 5}
    response = client.post("/api/similarity/screen", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Rank 1 is the exact match with replicate_count=2
    top_cand = data["results"][0]
    assert top_cand["replicate_count"] == 2
    assert len(top_cand["records"]) == 2

    # Check record fields and independence
    record_1 = top_cand["records"][0]
    record_2 = top_cand["records"][1]
    assert record_1["record_uid"] != record_2["record_uid"]
    assert "source_record_id" in record_1
    assert "molecule_chembl_id" in record_1
    assert "pipeline_status" in record_1
    assert "original_IC50" in record_1


# 20. Mandatory scientific disclaimer presence
def test_scientific_disclaimer_presence(client: TestClient):
    """Scientific disclaimer is present in every similarity screening response."""
    response = client.post("/api/similarity/screen", json={"smiles": GEFITINIB_SMILES, "top_k": 1})
    assert response.status_code == 200
    data = response.json()
    assert "disclaimer" in data
    assert "does not measure or predict biological activity" in data["disclaimer"]


# 21. Zero artifact mutation during API calls
def test_zero_artifact_mutation_during_api_calls(client: TestClient):
    """All 7 core dataset and fingerprint artifacts retain exact SHA-256 hashes."""
    for path, expected_hash in CANONICAL_ARTIFACT_HASHES.items():
        actual_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Artifact mutated: {path}"


# 22. Concurrent screening requests & shared service-cache safety
def test_concurrent_screening_requests_and_cache_safety(client: TestClient):
    """Multiple concurrent screening requests against shared service execute safely without race conditions."""
    queries = [
        {"smiles": GEFITINIB_SMILES, "top_k": 5},
        {"smiles": BENZENE_SMILES, "top_k": 5},
        {"smiles": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1", "top_k": 5},  # Erlotinib
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "top_k": 5},  # Aspirin
    ]

    def run_query(q):
        resp = client.post("/api/similarity/screen", json=q)
        return resp.status_code, resp.json()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_query, queries))

    for status_code, body in results:
        assert status_code == 200
        assert len(body["results"]) == 5
        assert body["target_id"] == "egfr"

    # Confirm artifacts remained unmutated post-concurrency
    for path, expected_hash in CANONICAL_ARTIFACT_HASHES.items():
        actual_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash
