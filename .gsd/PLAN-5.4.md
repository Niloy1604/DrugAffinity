---
phase: 5
plan: 5.4
version: 1.1.0
updated: 2026-12-14T15:22:00+05:30
status: complete
title: Comprehensive End-to-End System Test Suite
prerequisites:
  - Plan 5.1, Plan 5.2, Plan 5.3
target_tests: tests/test_prediction.py, tests/test_api.py
---

# Plan 5.4 — Comprehensive End-to-End System Test Suite

## 1. Scope & Dependencies
Add comprehensive Phase 5 unit, integration, and end-to-end API tests (`tests/test_prediction.py`, `tests/test_api.py`) covering `REQ-13`, `REQ-14`, `REQ-15`, `NFR-02`, `NFR-04`, and `CON-05`, scoped strictly to human EGFR (`CHEMBL203`) and repeatable execution over eligible compound records from the existing TeachOpenCADD T001 EGFR dataset (multi-target and multi-dataset features remain deferred future expansion).

## 2. Implementation Tasks
1. **Reuse Existing Plan 5.1–5.3 Coverage (No Duplication):**
   - Retain [tests/test_prediction.py](file:///n:/DrugAffinity/tests/test_prediction.py) (`18` tests) for ranking modes, mixed-direction tie-breaking, internal `input_index`, empty/all-invalid/mixed batches, CSV parsing/ID precedence, formula-injection sanitization, and chunked parity.
   - Retain [tests/test_api_predictions.py](file:///n:/DrugAffinity/tests/test_api_predictions.py) (`10` tests) for Plan 4.5 backward compatibility, `extra="forbid"` `422` rejection of `input_index`, `1,000` accepted / `1,001` rejected across `/batch`, `/batch-csv`, and `/export`, `400`/`404`/`413`/`503`/`500` RFC-7807 errors, CSV headers, and concurrent singleton safety.
2. **Standard End-to-End System Tests (`tests/test_api.py`):**
   - End-to-end `TestClient(app)` cross-phase workflow across `/health` → `/api/targets` (`egfr` / `CHEMBL203` only) → `/api/preprocessing/status` → `/api/similarity/default-reference` & `/api/similarity/screen` → `/api/predictions/model-status` → `/api/predictions/predict` → `/api/predictions/batch` → `/api/predictions/batch-csv` (`json` & `csv`) → `/api/predictions/export` using representative compounds and mixed valid/invalid batches (avoiding full 5,568-row inference on normal regression runs).
   - Single-compound vs. batch parity check (`/predict` vs `/batch`), `is_experimental_measurement=False`, unchanged `original_smiles` in JSON, global `rank` (`1..N_success`) vs `FAILED` (`rank=None`, original `input_index` order), and repeatable API determinism.
   - OpenAPI `/openapi.json` schema verification (verifying Phase 1–5 routes, `CandidateInputSchema` `additionalProperties: false`, and zero exposed local filesystem paths).
   - Automated read-only artifact integrity check inside `tests/test_api.py` verifying all **15** frozen artifacts (10 pre-test freeze manifest artifacts including `data/raw/egfr/EGFR_compounds.csv` + 5 Phase 4.4 model/evaluation artifacts) match their approved SHA-256 values and that tests never write to frozen `data/` or `models/` directories.
3. **Extended Dataset Validation (Explicitly Runnable, Opt-In):**
   - Provide an explicitly runnable extended validation test/script (e.g., `@pytest.mark.extended` / `DRUGAFFINITY_RUN_EXTENDED=1` in `tests/test_api.py` or a standalone script `scripts/validate_t001_full.py`) that processes the **complete original T001 EGFR dataset (`5,568` records)** via `predict_csv_in_chunks`.
   - Verify every input row receives exactly one `SUCCESS` or `FAILED` result (`total_submitted == 5568`), contiguous global `input_index` (`0..5567`), contiguous global `rank` (`1..N_success`), failed-row ordering (`rank=None`, global `input_index` order), consolidated CSV output (`format_predictions_csv`), repeatability, and source immutability.
   - Document the exact command to execute extended validation separately from standard `pytest`.
4. **Scientific Evaluation Integrity & Independent Before/After Verification:**
   - **Prohibited actions:** No outer-test label access for model tuning, no Random Forest retraining or replacement, no hyperparameter tuning using outer-test results, no changes to frozen AD thresholds (`D90`/`D99`) or `4,423` reference structures, and no misrepresentation of model predictions as experimental measurements. Phase 4.4 (`outer_test_evaluation_report.json`) remains the authoritative scientific model-performance evaluation.
   - Run an independent before/after SHA-256 verification script/command across all 15 frozen artifacts (including `data/raw/egfr/EGFR_compounds.csv`) bracketing the complete `pytest` regression suite; any hash mismatch fails verification. Clearly distinguish automated pytest assertions from separate validation script checks in the final report.

## 3. Acceptance Criteria
- [x] Standard `tests/test_api.py` and the complete `pytest` regression suite pass 100% with 0 failures without running 5,568-row inference on normal runs.
- [x] Extended 5,568-row T001 validation is explicitly runnable, documented, and verified (`5,568` rows, contiguous `0..5567` `input_index`, contiguous global `1..N_success` `rank`, `FAILED` rows `rank=None`, repeatable CSV output, zero source mutation).
- [x] All 10 pre-test freeze manifest artifacts (including `EGFR_compounds.csv`) and all 5 Phase 4.4 model/evaluation artifacts match their approved SHA-256 hashes before and after verification, with automated pytest assertions clearly distinguished from separate script checks.
- [x] Scientific evaluation integrity is preserved (Phase 4.4 remains the sole scientific model-performance evaluation; Phase 5 validates software behavior only).
