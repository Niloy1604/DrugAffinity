---
phase: 5
plan: 5.2
version: 1.1.0
updated: 2026-12-14T15:22:00+05:30
status: complete
title: Batch Prediction CSV Ingestion & Export Formatting
prerequisites:
  - Plan 5.1 (Candidate Compound Prediction Service & Ranker)
  - Plan 1.2 (Storage Abstraction Layer - CSVStorageAdapter)
target_tests: tests/test_prediction.py
---

# Plan 5.2 — Batch Prediction CSV Ingestion & Export Formatting

## 1. Scope & Dependencies
Implement `backend/prediction/export.py` to parse candidate CSV inputs safely (supporting repeatable execution over the existing TeachOpenCADD T001 EGFR compound CSV records and single-CSV candidate submissions) and serialize ranked predictions (both `SUCCESS` and `FAILED` records) to deterministic CSV output without touching `data/raw/`, `data/processed/`, or `data/predictions/egfr/outer_test_*`.

### Staged Scope & Future Expansion Boundary
- **Current scope:** Single biological target (`egfr` / human EGFR `CHEMBL203`) and repeatable execution over the single existing TeachOpenCADD T001 EGFR CSV dataset. Preserve the distinction between the original T001 CSV (`5,568` records) and the Phase 4 primary modelling dataset (`5,563` records): during inference, do **not** silently exclude any original CSV row merely because it was excluded from model training—every input row must receive an explicit `SUCCESS` or `FAILED` outcome.
- **Future expansion (NOT implemented now):** Supporting multiple CSV datasets, multiple biological targets, expanding the compound library, or cross-target/cross-dataset prediction and matching. Keep parser/formatter interfaces clean and stateless so future expansion is not blocked, without building multi-dataset or multi-target features in Phase 5.

## 2. Implementation Tasks
1. **CSV Ingestion (`parse_candidate_csv`):**
   - Enforce configurable `max_file_size_bytes` (e.g., `2_097_152` bytes / 2 MiB) and the shared `max_batch_size` row limit (`1_000` candidate rows) before executing any predictions; reject oversized uploads or row counts with explicit domain errors (`CsvValidationError` / `CsvSizeLimitError`).
   - Validate encoding (strict UTF-8 / UTF-8-SIG decoding; reject invalid byte encodings cleanly), reject empty files, malformed CSV syntax, and missing required `smiles` header.
   - Identifier column precedence when both `compound_id` and `id` columns exist: use `compound_id` when non-empty, falling back to `id` only if `compound_id` is absent or blank (documenting this rule deterministically).
   - Preserve exact `original_smiles` strings and `input_index` order in memory (`CON-05`).
2. **CSV Export (`format_predictions_csv`):**
   - Preserve **both** successful (`rank=1..N_success`) and failed (`rank=""`/`None`, null/empty numeric fields, explicit `error_message`) records in deterministic output order without fabricating zeros or predictions.
   - Emit explicit headers: `input_index,rank,compound_id,status,original_smiles,canonical_smiles,standardized_smiles,predicted_pIC50,estimated_ic50_nM,is_experimental_measurement,tanimoto_similarity_to_reference,reference_smiles,ad_distance,ad_status,ensemble_disagreement,model_artifact_sha256,manifest_sha256,error_message`.
   - Enforce safe CSV quoting and **export-only spreadsheet formula-injection protection**: `original_smiles` in in-memory `RankedCandidatePrediction` and JSON API responses remains string-for-string unchanged; only during CSV serialization, sanitize untrusted text columns (`compound_id`, `original_smiles`, `reference_smiles`, `error_message`, etc.) by prefixing a leading single quote (`'`) whenever a cell begins with `=`, `+`, `-`, `@`, `\t`, or `\r`. Document this as an export-only safety transformation, never representing a sanitized CSV cell as the unchanged `original_smiles`.
3. **Chunked Dataset Execution (`predict_csv_in_chunks`):**
   - Provide an internal chunked CSV execution helper to process the full multi-thousand-row T001 EGFR CSV (`5,568` records) in chunks of `<= service.max_batch_size` (`1,000`), **without** changing Plan 5.1's `max_batch_size=1,000`, REST API upload limits (`max_file_size_bytes` / `max_batch_size`), or the frozen Random Forest model.
   - Do not silently filter or drop any original CSV rows; every submitted row receives an explicit `SUCCESS` or `FAILED` record with its original `compound_id`, exact `original_smiles`, and global `input_index` (`0..N-1`).
   - Perform **global consolidation and ranking** after all chunks are processed:
     - Re-sort all `SUCCESS` records globally using Plan 5.1's exact sorting and mixed-direction tie-breaking rules (`compound_id` ascending, then global `input_index` ascending) and assign global `rank = 1..N_success`.
     - Keep all `FAILED` records unranked (`rank=None`) in original global `input_index` ascending order.
     - Final output ordering: globally ranked `SUCCESS` compounds (`1..N_success`) first, followed by `FAILED` compounds in original global `input_index` order.
   - Calculate the consolidated `BatchPredictionSummary` globally from the full consolidated result set (never by naively adding incompatible chunk-level ranking summaries).

## 3. Acceptance Criteria & Scientific Safeguards
- [x] Configurable `max_file_size_bytes` and shared `max_batch_size` limits enforced before any candidate prediction runs.
- [x] Empty files, malformed CSVs, missing `smiles` headers, and invalid encodings raise explicit request-level validation errors.
- [x] Deterministic `compound_id` vs `id` precedence defined and tested.
- [x] Export preserves both `SUCCESS` and `FAILED` rows, uses empty/null values (never `0.0` or fabricated predictions) for failed numeric fields, and applies export-only formula-injection protection to untrusted text columns (`compound_id`, `original_smiles`, `reference_smiles`, `error_message`) without altering in-memory/JSON `original_smiles`.
- [x] Chunked dataset execution (`predict_csv_in_chunks`) processes all original CSV rows (no silent exclusions), preserves global `input_index` and original IDs/SMILES, performs global re-ranking (`SUCCESS` `1..N_success` first, then `FAILED` with `rank=None` in original `input_index` order), and computes a single global `BatchPredictionSummary` while keeping Plan 5.1 `max_batch_size=1,000`, REST API limits, and the frozen RF model unchanged.
- [x] Original, canonical, and standardized SMILES remain distinct columns; no frozen Phase 4.4 or raw/processed files are overwritten, and repeated execution over the same T001 EGFR dataset remains deterministic and non-destructive.
