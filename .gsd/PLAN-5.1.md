---
phase: 5
plan: 5.1
version: 1.1.0
updated: 2026-12-14T15:22:00+05:30
status: complete
title: Candidate Compound Prediction Service & Ranker
prerequisites:
  - Plan 4.5 (Inference Engine & Initial Prediction Router - COMPLETE, commit 5163d9d)
  - Plan 3.2 (Tanimoto Similarity Screening Engine - COMPLETE)
target_tests: tests/test_prediction.py
---

# Plan 5.1 — Candidate Compound Prediction Service & Ranker

## 1. Scope & Dependencies
Build `backend/prediction/` (`__init__.py`, `models.py`, `service.py`) on top of:
- `BioactivityInferenceService` (`backend/ml/inference.py`) for SHA-256-verified RF prediction (`predicted_pIC50`, `estimated_ic50_nM`), frozen AD (`ad_distance`, `ad_status`), and `ensemble_disagreement`.
- `MorganFingerprintGenerator` (`backend/cheminformatics/fingerprints.py`) + `DataStructs.TanimotoSimilarity` (`backend/cheminformatics/similarity.py`) for optional user-selected reference compound similarity.

## 2. Implementation Tasks
1. **Models (`backend/prediction/models.py`):**
   - `CandidateInput` (`compound_id: Optional[str]`, `smiles: str`, `input_index: int` — where `input_index` is generated internally by the service from the original candidate submission order for deterministic ordering and tie-breaking, and must not be accepted as a client-controlled field in the public API).
   - `RankedCandidatePrediction` with strictly separated fields:
     - Identity & ordering: `input_index`, `rank: Optional[int]` (`1..N_success` for `SUCCESS` candidates; `None` for `FAILED` candidates), `compound_id`, `original_smiles`, `canonical_smiles`, `standardized_smiles`, `standardization_status`
     - Computational prediction: `predicted_pIC50: Optional[float]`, `estimated_ic50_nM: Optional[float]`, `is_experimental_measurement=False` (all numeric prediction fields `None` when `status == "FAILED"`)
     - Structural similarity (separate, optional): `reference_smiles: Optional[str]`, `tanimoto_similarity_to_reference: Optional[float]` (`None` when no reference is supplied or when `status == "FAILED"`)
     - Applicability Domain & spread: `ad_distance: Optional[float]`, `ad_status: Optional[str]`, `ensemble_disagreement: Optional[float]`, `disagreement_interpretation_note: Optional[str]`
     - Provenance & row status: `target_id`, `model_artifact_sha256`, `manifest_sha256`, `status` (`SUCCESS` | `FAILED`), `error_message: Optional[str]`
   - `BatchPredictionSummary` (`total_submitted`, `succeeded`, `failed`, `in_domain`, `borderline`, `out_of_domain`, `sort_by`, `sort_direction`, `reference_supplied`, `model_artifact_sha256`, `manifest_sha256`).
2. **Service (`backend/prediction/service.py`):**
   - `CandidatePredictionService` wrapping `BioactivityInferenceService` (never calling `.fit()`), configured with a shared `max_batch_size` (e.g., `1_000`) enforced at request level before any candidate predictions are executed.
   - Reference handling: `reference_smiles` is optional; if `None`/omitted, `reference_smiles` and `tanimoto_similarity_to_reference` are returned as `None`. If supplied and invalid/unparseable, fail at request level before scoring candidates (`InvalidReferenceSmilesError`).
   - Batch evaluation: preserve per-record `input_index` and exact `original_smiles`; invalid candidate SMILES produce row-level `FAILED` records with `rank=None`, `None` numeric prediction/AD/similarity fields, and explicit `error_message` (never fabricated values).
   - Automatic ranking directions by `sort_by` (no single `ascending=False` override; no combined weighted ranking score) with explicit mixed-direction tie-breaking (direction applies **only** to the primary field; ties always sort by `compound_id` **ascending**, then `input_index` **ascending**):
     - `predicted_pIC50`: key `(-predicted_pIC50, compound_id or "", input_index)` (primary descending, ties ascending).
     - `tanimoto_similarity`: key `(-tanimoto_similarity_to_reference, compound_id or "", input_index)` (primary descending, ties ascending; requires `reference_smiles` or raises request-level validation error).
     - `ad_distance`: key `(ad_distance, compound_id or "", input_index)` (primary ascending, ties ascending).
   - Assign `rank = 1..N_success` to `SUCCESS` candidates; exclude `FAILED` candidates from numerical ranking and preserve them deterministically in original `input_index` order with `rank=None`.

## 3. Acceptance Criteria & Scientific Safeguards
- [x] Shared `max_batch_size` is enforced before any candidate prediction runs.
- [x] Ranking directions are automatic per `sort_by` (`predicted_pIC50` descending, `tanimoto_similarity` descending, `ad_distance` ascending), while ties always sort by `compound_id` ascending then `input_index` ascending across all three modes.
- [x] No combined weighted ranking score is introduced.
- [x] `input_index` is generated internally by the service from the original candidate submission order for deterministic ordering and tie-breaking, never accepted as a client-controlled field in the public API.
- [x] `FAILED` candidates receive `rank=None` and `None` for all numeric prediction/AD/similarity fields, preserving input position and failure reason.
- [x] Reference similarity is optional and returns `None` when omitted; invalid `reference_smiles` fails at request level.
- [x] Structural similarity, computational prediction, and Applicability Domain remain strictly distinct fields; `ensemble_disagreement` is never labeled as confidence or calibrated uncertainty.
- [x] Integrity failures in `BioactivityInferenceService` fail closed before any batch prediction.
- [x] Zero modifications to frozen Phase 4.4 artifacts (`models/`, `data/ml/egfr/`, `data/predictions/egfr/`).

## 4. Completion & Frozen Artifact Verification Record
- **10 Pre-Test Freeze Manifest Artifacts** (`data/ml/egfr/pre_test_freeze_manifest_py313_17.json` + its 9 `artifact_checksums` entries):
  - `data/ml/egfr/pre_test_freeze_manifest_py313_17.json`, `data/ml/egfr/dataset_metadata.json`, `data/ml/egfr/model_benchmarks_cv.json`, `data/ml/egfr/random_split_indices.json`, and `data/ml/egfr/scaffold_split_indices.json` have both before-implementation and post-implementation SHA-256 hashes matching their approved manifest values.
  - The remaining 5 manifest artifacts (`data/fingerprints/egfr/EGFR_compounds_fingerprints.csv`, `data/fingerprints/egfr/EGFR_compounds_record_map.csv`, `data/processed/egfr/EGFR_compounds_standardized.csv`, `data/processed/egfr/EGFR_preprocessing_report.json`, and `data/raw/egfr/EGFR_compounds.csv`) were omitted from the original before-implementation checksum snapshot due to a directory wildcard; their post-implementation SHA-256 hashes were independently verified and match their approved manifest hashes (no complete before-and-after comparison is claimed for those 5 files).
- **5 Additional Phase 4.4 Model & Evaluation Artifacts** (`models/final_rf_model.joblib`, `models/final_rf_model.meta.json`, `data/predictions/egfr/outer_test_predictions.csv`, `data/predictions/egfr/outer_test_evaluation_report.json`, and `data/predictions/egfr/outer_test_evaluation_provenance.json`):
  - All 5 have both before-implementation and post-implementation SHA-256 hashes matching their approved Phase 4.4 provenance hashes.
