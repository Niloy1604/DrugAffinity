# DrugAffinity — AI-Assisted Drug Discovery & Compound Matching Platform

DrugAffinity is an open-source, scientifically rigorous drug discovery platform for target-specific bioactivity prediction and compound matching, benchmarked on human Epidermal Growth Factor Receptor (EGFR; UniProt P00533, ChEMBL CHEMBL203).

---

## Architecture & Technology Stack

- **Backend Framework:** FastAPI (REST API with OpenAPI / Swagger UI at `/docs`)
- **Cheminformatics Engine:** RDKit (`rdMolStandardize`, Morgan Fingerprints / ECFP4)
- **Data Abstraction & Immutability:** Pluggable storage layer with atomic CSV/JSON persistence and strict raw data immutability enforcement
- **Machine Learning (Phase 4):** Scikit-Learn Random Forest Regressor with Bemis-Murcko scaffold splitting
- **Python Runtime:** Python 3.13 isolated virtual environment (`.venv`)

---

## Getting Started

### 1. Prerequisites & Virtual Environment

Activate the Python virtual environment:

```powershell
.\.venv\Scripts\activate
```

Install dependencies (if not already installed):

```powershell
pip install -r requirements.txt
```

### 2. Starting the FastAPI Server

Launch the development server via Uvicorn:

```powershell
.\.venv\Scripts\uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The API will be available at:
- **Base URL:** `http://127.0.0.1:8000`
- **Swagger UI Interactive Documentation:** `http://127.0.0.1:8000/docs`
- **ReDoc Alternative Documentation:** `http://127.0.0.1:8000/redoc`
- **OpenAPI Schema Specification:** `http://127.0.0.1:8000/openapi.json`

---

## REST API Reference

### 1. Root & Discovery
- **`GET /`**
  - **Description:** Platform introduction and key resource links.
  - **Response Example:**
    ```json
    {
      "message": "Welcome to DrugAffinity AI-Assisted Drug Discovery API",
      "version": "1.0.0",
      "docs_url": "/docs",
      "redoc_url": "/redoc",
      "health_check": "/health",
      "targets_url": "/api/targets",
      "preprocessing_status_url": "/api/preprocessing/status",
      "preprocessing_report_url": "/api/preprocessing/report"
    }
    ```

### 2. Health Monitoring
- **`GET /health`** & **`GET /api/health`**
  - **Description:** System health check and uptime timestamp.

### 3. Biological Targets
- **`GET /api/targets`**
  - **Description:** List registered biological protein targets (e.g. human EGFR).
- **`GET /api/targets/{target_id}`**
  - **Description:** Retrieve target configuration, UniProt ID, ChEMBL ID, and metadata.

### 4. Dataset Preprocessing & Audit Reports

#### `GET /api/preprocessing/status` (or `GET /api/preprocessing/{target_id}/status`)
- **Query Parameter:** `target_id: str` (optional, default: `"egfr"`)
- **Description:** Exposes dataset record reconciliation, model-ready counts, non-blocking scientific warnings, unique structures, duplicate groups, and artifact availability. Derived 100% dynamically from stored artifacts without hardcoded numbers.
- **Actual Response Example (`egfr`):**
  ```json
  {
    "target_id": "egfr",
    "dataset_identifier": "EGFR_compounds",
    "source_dataset": "EGFR_compounds.csv",
    "processing_status": "PROCESSED",
    "input_record_count": 5568,
    "processed_record_count": 5568,
    "model_ready_record_count": 5568,
    "excluded_record_count": 0,
    "warning_record_count": 122,
    "unique_standardized_structures": 5531,
    "duplicate_structure_groups": 37,
    "last_preprocessing_execution": "2026-11-11T19:37:40.054371+00:00",
    "processed_artifact_availability": {
      "standardized_csv": true,
      "preprocessing_report_json": true,
      "dataset_profile_json": true
    }
  }
  ```

#### `GET /api/preprocessing/report` (or `GET /api/preprocessing/{target_id}/report`)
- **Query Parameter:** `target_id: str` (optional, default: `"egfr"`)
- **Description:** Returns the full scientific audit report, including SHA-256 immutability verification, stereochemistry breakdown, duplicate structure variance tiers, and mathematically verified seven-point distributions for IC50 (nM) and calculated pIC50.
- **Actual Response Excerpt (`egfr`):**
  ```json
  {
    "provenance_and_metadata": {
      "target": "EGFR",
      "dataset_filename": "EGFR_compounds.csv",
      "raw_file_sha256_pre_execution": "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016",
      "raw_file_sha256_post_execution": "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016",
      "raw_file_integrity_verified": true,
      "processed_timestamp": "2026-11-11T19:37:40.054371+00:00"
    },
    "dataset_reconciliation": {
      "total_input_records": 5568,
      "total_output_records": 5568,
      "records_reconciled": true,
      "pipeline_status_distribution": {
        "READY_FOR_MODELING": 5446,
        "READY_WITH_WARNINGS": 122
      }
    },
    "stereochemistry_audit": {
      "records_with_potential_stereocenters": 1267,
      "records_with_defined_stereocenters": 759,
      "records_with_undefined_stereocenters_only": 508,
      "records_with_defined_double_bond_stereochemistry": 896,
      "records_with_defined_geometric_stereocenters": 896
    },
    "duplicate_structure_audit": {
      "unique_standardized_parent_structures": 5531,
      "unique_duplicate_parent_structures": 37,
      "total_records_in_duplicate_groups": 74,
      "substantial_discrepancy_count": 2
    },
    "bioactivity_distribution_metrics": {
      "statistics_ic50_nM_model_ready": {
        "count": 5568,
        "min": 0.003,
        "q1_25pct": 19.0,
        "median": 200.0,
        "mean": 24255.7889,
        "q3_75pct": 2735.0,
        "max": 25000000.0,
        "std": 447060.334
      },
      "statistics_calculated_pIC50_model_ready": {
        "count": 5568,
        "min": 1.6021,
        "q1_25pct": 5.563,
        "median": 6.699,
        "mean": 6.6568,
        "q3_75pct": 7.7212,
        "max": 11.5229,
        "std": 1.4036
      }
    }
  }
  ```

---

## Error Handling

All endpoints enforce structured HTTP error responses:

- **Target Not Found (HTTP 404):**
  ```json
  {
    "detail": "Target 'unknown_target' not found in registry."
  }
  ```
- **Preprocessing Artifacts Not Found (HTTP 404):**
  ```json
  {
    "detail": "Preprocessing report not found for target 'target_id'. Preprocessing pipeline has not been executed yet."
  }
  ```
- **Malformed / Corrupted Report (HTTP 500):**
  ```json
  {
    "detail": "Preprocessing report for target 'egfr' is malformed or unreadable."
  }
  ```

### 5. Molecular Fingerprinting & Structure Traceability (Plan 3.1)

- **Engine:** `backend/cheminformatics/fingerprints.py` (`MorganFingerprintGenerator`, `FingerprintService`)
- **Fingerprint Algorithm:** Circular Extended-Connectivity Fingerprints (Morgan / ECFP4), radius 2, 2048 bits, chirality preserved.
- **Deduplication:** Computed once per unique standardized parent structure (5,531 unique fingerprints for 5,568 EGFR records).
- **Vector Storage:** `data/fingerprints/{target_id}/{target_id}_compounds_fingerprints.csv` (Base64 lossless RDKit binary text, on-bits, popcount).
- **Deterministic Record Provenance:** `data/fingerprints/{target_id}/{target_id}_compounds_record_map.csv`
  - Maps every experimental measurement (5,568 rows) to its parent structure fingerprint.
  - Generates dataset-version-scoped deterministic `record_uid = sha256(source_dataset_sha256:source_row_index)`. Note: changing the source dataset bytes (including reordering or modifying records) alters `source_dataset_sha256` and therefore produces different record UIDs.
  - Preserves `source_record_id` and `source_row_index` for backward compatibility.
  - Direct access to original measurement fields (`original_IC50`, `original_units`, `measurement_relation`, `original_pIC50`, `IC50_nM`, `calculated_pIC50`).
  - Preserves individual `pipeline_status` and `is_model_ready` without averaging or vector duplication.
  - Supported resolution API: `FingerprintService.resolve_standardized_record(target_id, record_uid)` resolves any mapping record to its full 44-column standardized row.

### 6. Molecular Reference Similarity Screening Engine (Plan 3.2)

- **Engine:** `backend/cheminformatics/similarity.py` (`SimilarityScreeningService`)
- **Reference Molecule Validation:** Full chemical validation with `MolecularCleaner`, stereochemistry preservation (tetrahedral R/S and geometric E/Z), salt stripping, and deterministic structure hashing.
- **Algorithm:** Native RDKit C++ bulk bit-vector comparison (`DataStructs.BulkTanimotoSimilarity`) ensuring 100% mathematical adherence to the Tanimoto coefficient $\frac{|A \cap B|}{|A \cup B|}$.
- **Performance:** High-throughput in-memory caching achieving ~7.9 ms execution for Top-50 candidate retrieval across 5,531 structures.
- **Deterministic Ranking:** Monotonically sorted descending by similarity score, with lexicographical `structure_hash` tie-breaking.
- **Score Distribution:** Full population statistics calculated on every run (min, max, mean, median, 25th/75th percentiles, exact matches found).
- **Exact Match Handling:** Identifies exact structural matches (`is_exact_match: True`, score 1.0) with configurable exclusion (`exclude_exact_matches: True`).
- **Traceability:** Un-averaged experimental assay records linked directly from `EGFR_compounds_record_map.csv` for each ranked structure.
- **Scientific Disclaimers:** Explicitly enforces distinction between structural resemblance and biological potency/affinity.

### 7. 2D Molecular Structure Depiction Rendering Engine (Plan 3.3)

- **Engine:** `backend/cheminformatics/visualization.py` (`MolecularVisualizationService`)
- **Graphics Formats:** Scalable Vector Graphics (SVG) and PNG (Cairo / Base64-encoded data URIs).
- **Chemical Validation:** Integrated with `MolecularCleaner` to validate and standardize SMILES before depiction.
- **Stereochemical Fidelity:** High-resolution rendering of defined tetrahedral ($R/S$) and geometric ($E/Z$) stereocenters with wedge/dash directional bonds and chiral annotations; unspecified stereocenters remain strictly unannotated without synthetic wedge invention.
- **Defensive Immutability:** Deep-copies in-memory RDKit `Chem.Mol` inputs to prevent mutation of conformers, atom counts, or properties during 2D coordinate calculation.
- **Scientific Coverage:** Robust rendering of aromatic systems, formal charges (quaternary amines, carboxylates), isotopic labels ($^2\text{H}$, $^{13}\text{C}$), and disconnected co-crystal/salt fragments.
- **Similarity Integration:** Direct depiction of `RankedStructureResult` collections populating rank indices, Tanimoto similarity scores, and exact match flags.
- **Rendering Performance:** Sub-5 ms rendering per molecule (~4.89 ms for Gefitinib; ~3.23 ms/mol in batch rendering).

---

### 8. Cheminformatics & Similarity REST Endpoints (Plan 3.4)

- **Router:** `backend/api/routers/similarity.py` (`POST /api/similarity/screen`, `POST /api/similarity/depict`, `GET /api/similarity/status`, `GET /api/similarity/default-reference`)
- **Reference Screening:** High-throughput reference screening against 5,531 standardized target structures, with configurable `top_k`, `min_similarity`, and `exclude_exact_matches`.
- **Exact-Match Semantics:** Exact structural identity is determined strictly by standardized canonical structure hash equality, completely decoupled from Tanimoto similarity. `exclude_exact_matches=True` filters out true self-matches while preserving fingerprint-equivalent isomers.
- **Depiction Decoupling:** `max_depictions` (capped at 100, default 50) is decoupled from ranking volume `top_k`, preventing excessive payload sizes.
- **Empirical Artifact Integrity Verification:** The `/status` endpoint computes actual SHA-256 hashes directly from on-disk file bytes at runtime and validates them against registered target baselines (`TARGET_ARTIFACT_INTEGRITY_MANIFEST`), decoupling recorded metadata from true file integrity.
- **RFC 7807 Problem Details:** All 4xx/5xx responses adhere strictly to RFC 7807 (`application/problem+json`), stripping internal filesystem paths and tracebacks while sanitizing chemical logs.
- **Thread-Safe Architecture:** Application-scoped singleton providers (`threading.Lock()` double-checked locking) guarantee thread-safe exactly-once cold start initialization and concurrent read-only screening.

---

## Automated Test Suite

Run the full automated test suite (unit, integration, and API tests):

```powershell
.\.venv\Scripts\pytest tests/ -v
```

**Test Coverage Summary (223 Passing Tests):**
- `tests/test_api_similarity.py` (27 tests) — Reference screening endpoints, path/body target precedence, conflict rejection, exact-match hash verification, exclude exact matches, depiction resource limits, standalone depiction, target library status, empirical disk hash verification, Gefitinib default reference, un-averaged replicate records, scientific disclaimer presence, RFC 7807 problem details, zero artifact mutation, and concurrent screening cache safety.
- `tests/test_visualization.py` (26 tests) — Valid SVG rendering, invalid/empty SMILES handling, custom dimensions, aromatic rings, formal charges, R/S enantiomers, E/Z isomers, unspecified stereocenter preservation, isotopes, disconnected fragments, batch ordering/metrics, structure hash preservation, input molecule immutability, configuration validation, SVG XML completeness, `RankedStructureResult` integration, and PNG Cairo base64 encoding.
- `tests/test_similarity.py` (42 tests) — Reference validation, empty/syntax error rejection, stereochemistry, configuration compatibility checks, strict boolean validation, persisted metadata migration verification, Tanimoto math, deterministic tie-breaking, Gefitinib exact-match screening, top-k/threshold filtering, record-level resolution, and artifact immutability.
- `tests/test_fingerprints.py` (26 tests) — Morgan ECFP4 generation, 2048-bit vector length, R/S and E/Z stereochemical distinctions, Base64/NumPy roundtrip, deduplication, deterministic record UID provenance, and dataset reconciliation.
- `tests/test_activity.py` (22 tests) — Unit conversion, pIC50 consistency checking, potency boundaries.
- `tests/test_cleaner.py` (14 tests) — RDKit molecular standardization, fragment stripping, zwitterions, stereocenter auditing.
- `tests/test_datasets.py` (5 tests) — Dataset profiling, raw immutability SHA-256 verification.
- `tests/test_storage.py` (13 tests) — Atomic writes, path traversal prevention, metadata rollback.
- `tests/test_targets.py` (12 tests) — TargetRegistry discovery and model validation.
- `tests/test_preprocessing_pipeline.py` (8 tests) — End-to-end preprocessing pipeline, duplicate screening, monotonic distribution checks.
- `tests/test_api_base.py` (8 tests) — Root discovery, health checks, target endpoints, Swagger/OpenAPI spec.
- `tests/test_api_preprocessing.py` (20 tests) — Preprocessing status, report retrieval, missing/malformed artifact handling, schema validation, zero-mutation check.

