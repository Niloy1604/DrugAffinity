---
phase: 5
plan: 5.3
version: 1.1.0
updated: 2026-12-14T15:22:00+05:30
status: complete
title: Complete Prediction REST Endpoints & API Integration
prerequisites:
  - Plan 5.1 (Candidate Compound Prediction Service & Ranker)
  - Plan 5.2 (Batch Prediction CSV Ingestion & Export Formatting)
  - Plan 4.5 (Initial Prediction Router)
target_tests: tests/test_api_predictions.py, tests/test_api.py
---

# Plan 5.3 — Complete Prediction REST Endpoints & API Integration

## 1. Scope & Dependencies
Extend `backend/api/routers/predictions.py`, `backend/api/schemas/predictions.py`, and `backend/main.py` cleanly on top of Plan 4.5, preserving full backward compatibility with:
- `POST /api/predictions/predict`
- `GET /api/predictions/model-status`

### Staged Scope & Future Expansion Boundary
- **Current scope:** Support only `target_id="egfr"` (human EGFR `CHEMBL203`, returning `404` for unsupported targets) and REST prediction/export over EGFR candidate batches.
- **API Limits vs. Internal Chunked Execution:** Plan 5.2's `predict_csv_in_chunks` supports local/internal processing of the complete 5,568-row T001 EGFR dataset; by contrast, Plan 5.3's public REST API endpoints remain strictly capped at `max_batch_size = 1,000` compounds (maximum accepted: `1,000`; rejected: `1,001` with `422`) and `max_file_size_bytes = 2 MiB` (`2,097,152` bytes, `413` when exceeded). **Do not** expose any request parameter or endpoint option to bypass these REST API limits.
- **Future expansion (NOT implemented now):** Multi-target models, multi-CSV dataset management, compound library expansion, and cross-target/cross-dataset matching. Keep `target_id` cleanly parameterized so future expansion is not blocked.

## 2. Implementation Tasks
1. **Schemas (`backend/api/schemas/predictions.py`):**
   - `CandidateInputSchema` (`compound_id: Optional[str] = None`, `smiles: str`) configured with `model_config = ConfigDict(extra="forbid")` so any unexpected field — including client-supplied `input_index` — is explicitly rejected with HTTP `422` (`application/problem+json`). `input_index` is generated exclusively from submission order inside `CandidatePredictionService`.
   - `BatchPredictionRequest` (`candidates: List[CandidateInputSchema]`, `target_id: str = "egfr"`, `reference_smiles: Optional[str] = None`, `sort_by: Literal["predicted_pIC50", "tanimoto_similarity", "ad_distance"] = "predicted_pIC50"`). *(Sort direction is automatic per `sort_by`.)*
   - `RankedCandidatePredictionSchema` & `BatchPredictionSummarySchema` & `BatchPredictionResponse` (`summary`, `results`).
2. **Endpoints, Service Reuse & Concurrency (`backend/api/routers/predictions.py`):**
   - Provide a thread-safe lazy singleton `get_candidate_prediction_service()` wrapping the existing verified `get_inference_service()` (`BioactivityInferenceService`) — avoiding duplicate model loading and holding zero mutable shared request state for concurrent-request safety.
   - `POST /api/predictions/batch` — **JSON input, JSON response (`BatchPredictionResponse`)**; enforces `max_batch_size = 1,000` (`1,000` accepted, `1,001` rejected before prediction execution) and preserves `original_smiles` unchanged in JSON.
   - `POST /api/predictions/batch-csv` — **multipart CSV file upload** (with form/query fields `target_id="egfr"`, optional `reference_smiles`, `sort_by="predicted_pIC50"`, `response_format: Literal["json", "csv"] = "json"`):
     - Enforces `max_file_size_bytes = 2 MiB` (`413`) and `max_batch_size = 1,000` (`1,000` accepted, `1,001` rejected with `422` before prediction execution).
     - Returns `BatchPredictionResponse` (`application/json`) with unchanged `original_smiles` when `response_format == "json"`.
     - Returns downloadable `text/csv; charset=utf-8` (`Content-Disposition: attachment; filename="drugaffinity_predictions.csv"`) when `response_format == "csv"`.
     - Any unsupported `response_format` value is rejected at request level (`422` / `400` RFC-7807).
   - `POST /api/predictions/export` — **JSON `BatchPredictionRequest` input, downloadable `text/csv; charset=utf-8` attachment** (`Content-Disposition: attachment; filename="drugaffinity_predictions.csv"`); enforces `max_batch_size = 1,000` (`1,000` accepted, `1,001` rejected with `422` before prediction execution).
3. **Consistent RFC-7807 Exception & Error Handling (`application/problem+json`):**
   - **Row-level candidate failures:** An invalid candidate SMILES inside a valid batch/CSV does **not** fail the request; it returns HTTP `200` with that row marked `status="FAILED"`, `rank=None`, `None` numeric fields, and explicit `error_message`.
   - **Request-level failures (`application/problem+json`, `ProblemDetail`, zero fallback predictions):** Explicitly register/handle FastAPI `RequestValidationError`, `HTTPException`, CSV validation/size errors, prediction-domain errors, and unexpected internal errors with standardized status codes:
     - **`400`:** Invalid `reference_smiles`, `sort_by="tanimoto_similarity"` without `reference_smiles`, empty/malformed CSV, missing `smiles` header, or invalid UTF-8 encoding.
     - **`413`:** Oversized upload file (`> max_file_size_bytes` / 2 MiB).
     - **`422`:** FastAPI `RequestValidationError` (including client-supplied `input_index` or extra fields via `extra="forbid"`, unsupported `response_format`, or invalid `sort_by`) and excessive candidate count (`> max_batch_size` / `1,001+` on `batch`, `batch-csv`, or `export`, rejected before any candidate predictions are executed).
     - **`404`:** Unsupported `target_id`.
     - **`503`:** Missing model artifact or checksum/manifest integrity failure.
     - **`500`:** Unexpected internal errors.
4. **App Registration (`backend/main.py`):**
   - Add `predictions_batch_url`, `predictions_batch_csv_url`, and `predictions_export_url` to root `/` discovery payload and verify OpenAPI `/docs`.

## 3. Acceptance Criteria
- [x] Plan 4.5 endpoints (`/api/predictions/predict`, `/api/predictions/model-status`) remain 100% backward-compatible.
- [x] All batch endpoints reuse the existing verified `BioactivityInferenceService` and frozen model without duplicate model loading or mutable shared request state (concurrent-request safe).
- [x] Shared `max_batch_size = 1,000` (`1,000` accepted, `1,001` rejected with `422` without calling the prediction service) is enforced on `batch`, `batch-csv`, and `export`, alongside `max_file_size_bytes = 2 MiB` (`413`) on `batch-csv`, with no endpoint bypass exposed.
- [x] Endpoint responsibilities (`batch`, `batch-csv`, `export`), `response_format` validation, CSV download headers (`Content-Type`, `Content-Disposition`), unchanged `original_smiles` in JSON responses, and request-level vs. row-level RFC-7807 error handling (including `503` on model-integrity failures) are enforced, tested, and documented in `/docs`.
- [x] `CandidateInputSchema` enforces `extra="forbid"`, rejecting client-supplied `input_index` or unexpected fields with HTTP `422` (`application/problem+json`), while `input_index` is generated exclusively inside `CandidatePredictionService`.
- [x] All request-level errors (`RequestValidationError`, `HTTPException`, CSV errors, prediction-domain errors, and `500` internal errors) consistently return `application/problem+json` with standardized status codes (`400`, `413`, `422`, `404`, `503`, `500`), while row-level invalid compounds return HTTP `200` with `FAILED` result records.
- [x] Current implementation enforces `target_id="egfr"` only (`404` for unsupported targets) without adding multi-dataset/multi-target features, while keeping `target_id` cleanly parameterized for future expansion.
- [x] Zero local filesystem paths exposed; zero frontend code or SQL/MongoDB adapters introduced (`CON-01`, `CON-02`, `CON-03`).
