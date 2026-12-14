---
phase: 4
plan: 4.5
version: 1.0.0
updated: 2026-12-14T14:44:00+05:30
status: planned_awaiting_user_approval
title: Model Serialization, Inference Service & FastAPI Prediction Endpoints
prerequisites:
  - Plan 4.1 (EDA & Activity Distributions - COMPLETE)
  - Plan 4.2 (ML Dataset, Sample Weighting & Bemis-Murcko Scaffold Splitting - COMPLETE)
  - Plan 4.3 (Model Progression & 5-Fold Inner Scaffold CV - COMPLETE, commit a56732e)
  - Plan 4.4 (Held-Out Scaffold Evaluation, Explainability & AD - COMPLETE & ARCHIVED, commit cedcf36)
target_tests: tests/test_ml_inference.py, tests/test_api_predictions.py
---

# Plan 4.5 — Model Serialization, Inference Service & FastAPI Prediction Endpoints

**Plan Title:** Model Serialization, Inference Service & FastAPI Prediction Endpoints  
**Target Focus:** Human Epidermal Growth Factor Receptor (EGFR, UniProt `P00533`, ChEMBL `CHEMBL203`)  
**Parent Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation  
**Status:** **PLANNED — AWAITING USER REVIEW & APPROVAL**

---

## 1. Scope & Architectural Boundary (Plan 4.5 vs. Phase 5)

Plan 4.5 closes Phase 4 by exposing the frozen, verified Sub-Plan 4.4.3 `RandomForestRegressor` artifact as a decoupled inference engine (`backend/ml/inference.py`) and initial FastAPI prediction router (`backend/api/routers/predictions.py`).

To avoid duplicating **Phase 5 (Plans 5.1–5.4)** without introducing unnecessary technologies:
- **In Scope for Plan 4.5:**
  1. SHA-256-verified loading of `models/final_rf_model.joblib` (`49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d`) and `models/final_rf_model.meta.json`.
  2. Input SMILES validation and standardization via existing Phase 2 `MolecularCleaner` (`backend/preprocessing/cleaner.py`), preserving `original_smiles` alongside `canonical_smiles` / `standardized_smiles` (`CON-05`).
  3. 2048-bit Morgan fingerprint generation (`radius=2`, `include_chirality=True`) via existing Phase 3 `MorganFingerprintGenerator` (`backend/cheminformatics/fingerprints.py`).
  4. $\text{pIC}_{50}$ prediction (`rf.predict`) and estimated $\text{IC}_{50}$ conversion: $\text{IC}_{50}\text{ (nM)} = 10^{9 - \text{pIC}_{50}}$.
  5. Frozen Applicability Domain (AD) classification via `ApplicabilityDomain` (`backend/ml/domain.py`) using the approved `pre_test_freeze_manifest_py313_17.json` thresholds ($D_{90} = 0.36170212765957444$, $D_{99} = 0.7097277676950989$) and the `4,423` unique outer-training reference fingerprints (strictly excluding outer-test structures).
  6. Ensemble disagreement calculation via `compute_ensemble_disagreement` (`backend/ml/domain.py`), labeled explicitly as an empirical tree-to-tree spread indicator (`NOT` calibrated predictive uncertainty or confidence).
  7. FastAPI router (`backend/api/routers/predictions.py`) + Pydantic schemas (`backend/api/schemas/predictions.py`) wired into `backend/main.py` for single-molecule prediction and model status/provenance inspection.
  8. Unit and API tests (`tests/test_ml_inference.py`, `tests/test_api_predictions.py`).
- **Deferred to Phase 5 (Not Implemented Here):**
  - Multi-compound candidate ranking with user-selected reference Tanimoto similarity (`backend/prediction/`, Plan 5.1).
  - Batch prediction CSV upload/export formatting (`backend/prediction/export.py`, Plan 5.2).
  - Complete Phase 5 prediction REST endpoints and end-to-end system test suite (Plans 5.3–5.4).

---

## 2. Dependencies & Frozen Baseline Assets

Plan 4.5 consumes the following immutable baseline artifacts (read-only):
- **Model Artifact:** `models/final_rf_model.joblib` (SHA-256 `49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d`, 100 trees, 2,048 features, 18 frozen RF parameters).
- **Model Metadata:** `models/final_rf_model.meta.json`.
- **Approved Manifest:** `data/ml/egfr/pre_test_freeze_manifest_py313_17.json` (SHA-256 `e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337`), supplying `d90_threshold` and `d99_threshold`.
- **Training Reference Fingerprints (AD only):** `data/fingerprints/egfr/EGFR_compounds_fingerprints.csv` + `data/ml/egfr/scaffold_split_indices.json` (`train_indices` only, `4,423` unique training structures — zero outer-test access).
- **Existing Domain & Cheminformatics Modules:**
  - `backend/preprocessing/cleaner.py` (`MolecularCleaner`)
  - `backend/cheminformatics/fingerprints.py` (`MorganFingerprintGenerator`)
  - `backend/ml/domain.py` (`ApplicabilityDomain`, `ApplicabilityDomainStatus`, `compute_ensemble_disagreement`)
  - `backend/ml/evaluation.py` (`assign_potency_tier` — optional informational tier label for predicted potency)
  - `backend/core/config.py` (`settings`)

---

## 3. Implementation Tasks

### Task 4.5.1 — Inference Engine (`backend/ml/inference.py`)
1. Define `PredictionResult` dataclass with strictly separated fields:
   - Input & identity: `original_smiles`, `canonical_smiles`, `standardized_smiles`, `standardization_status`, `transformations_applied`
   - Computational predictions: `predicted_pIC50`, `estimated_ic50_nM` ($10^{9 - \text{predicted\_pIC}_{50}}$)
   - Applicability Domain: `ad_distance`, `ad_status` (`IN_DOMAIN` | `BORDERLINE` | `OUT_OF_DOMAIN`), `ad_d90_threshold`, `ad_d99_threshold`
   - Ensemble indicator: `ensemble_disagreement` + `disagreement_interpretation_note`
   - Provenance: `target_id` (`egfr`), `model_artifact_sha256`, `manifest_sha256`, `is_experimental_measurement=False`
2. Implement `BioactivityInferenceService`:
   - Verify `pre_test_freeze_manifest_py313_17.json` SHA-256 against the approved hash `e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337`, verify `final_rf_model.meta.json["model_artifact_sha256"]` equals the expected model SHA-256 (`49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d`) and matches `meta["environment_reference"]["manifest_sha256"]`, and verify `final_rf_model.joblib` SHA-256 on disk before `joblib.load()`. Fail closed if metadata, model artifact, or manifest integrity checks fail.
   - Verify loaded model has `100` estimators, `n_features_in_ == 2048`, and `get_params(deep=False)` matching `meta["hyperparameters"]`.
   - Load frozen `d90_threshold` and `d99_threshold` from `pre_test_freeze_manifest_py313_17.json` and construct `ApplicabilityDomain` (`backend/ml/domain.py`) via `ApplicabilityDomain.from_dict(...)` using exclusively the `4,423` unique outer-training reference fingerprints (`train_indices` from `scaffold_split_indices.json`; never outer-test or validation structures, and never recalibrating thresholds via `ApplicabilityDomain.fit()`).
   - Implement `predict_smiles(smiles: str) -> PredictionResult`:
     - Validate non-empty SMILES, standardize via `MolecularCleaner`, reject invalid/unparseable structures with explicit domain error.
     - Generate `2048`-bit Morgan fingerprint (`radius=2`, `include_chirality=True`) via `MorganFingerprintGenerator`, convert to `(1, 2048)` C-contiguous `float32` for `rf.predict` and `(1, 2048)` `uint8` for `ad.classify`.
     - Compute `predicted_pIC50`, `estimated_ic50_nM`, `ad_distance`, `ad_status`, and `ensemble_disagreement`.
   - Implement `get_model_status() -> dict` exposing target, model identity/version, verified checksums, fingerprint configuration, and frozen AD thresholds (without exposing local filesystem paths or implying that model availability establishes scientific validity).

### Task 4.5.2 — FastAPI Schemas & Router (`backend/api/schemas/predictions.py`, `backend/api/routers/predictions.py`, `backend/main.py`)
1. Create Pydantic request/response schemas in `backend/api/schemas/predictions.py`:
   - `SinglePredictionRequest` (`smiles: str`, `target_id: str = "egfr"`).
   - `SinglePredictionResponse` with explicit field descriptions distinguishing `predicted_pIC50` / `estimated_ic50_nM` from experimental measurements and `ensemble_disagreement` from calibrated uncertainty.
   - `ModelStatusResponse` exposing target, model identity/version, verified checksums (`model_artifact_sha256`, `manifest_sha256`), fingerprint configuration, frozen AD thresholds (`d90_threshold`, `d99_threshold`), and an explicit non-validity-claim notice, while excluding local filesystem paths.
2. Create `backend/api/routers/predictions.py` (mirroring `backend/api/routers/similarity.py` conventions, lazy singleton `get_inference_service()`, RFC-7807 error responses):
   - `POST /api/predictions/predict` — single-SMILES bioactivity prediction.
   - `GET /api/predictions/model-status` — frozen model provenance & AD configuration (no local filesystem paths; availability does not imply scientific validity).
   - Explicit error handling (integrity failures must prevent prediction and never return fabricated or fallback prediction values):
     - Invalid/empty SMILES → `400` / `422` RFC-7807 problem JSON.
     - Unsupported `target_id` → `404` RFC-7807 problem JSON.
     - Missing model artifact, metadata, or manifest → `503` RFC-7807 problem JSON.
     - Checksum or manifest integrity mismatch → `503` RFC-7807 problem JSON (blocks prediction).
     - Unexpected internal inference failure → `500` RFC-7807 problem JSON.
3. Register `predictions.router` under `settings.api_prefix` in `backend/main.py` and add links to root `/` discovery payload.

### Task 4.5.3 — Automated Unit & API Tests (`tests/test_ml_inference.py`, `tests/test_api_predictions.py`)
1. `tests/test_ml_inference.py`:
   - Fail-closed integrity tests (using tampered/missing temporary copies in `tmp_path`, never touching `models/`): model SHA-256 mismatch, metadata `model_artifact_sha256` mismatch, and manifest SHA-256 mismatch all abort before prediction.
   - Valid SMILES standardization + 2048-bit Morgan FP + `predicted_pIC50` / `estimated_ic50_nM` mathematical consistency ($10^{9 - \text{pIC}_{50}}$).
   - Invalid SMILES rejection (`ValueError`) and salt-stripping preservation of `original_smiles`.
   - AD classification (`IN_DOMAIN` / `BORDERLINE` / `OUT_OF_DOMAIN`) using frozen $D_{90}/D_{99}$ and `4,423` unique training reference fingerprints (without recalibration), plus `ensemble_disagreement >= 0.0` with non-experimental provenance flags.
   - Deterministic repeatability across repeated calls on the same SMILES.
2. `tests/test_api_predictions.py`:
   - `GET /api/predictions/model-status` returns `200` with target, model identity/version, verified checksums, fingerprint configuration, and AD thresholds, and contains no local filesystem paths.
   - `POST /api/predictions/predict` with valid SMILES returns `200` and all separated fields; invalid SMILES returns `400`/`422` RFC-7807 problem JSON; unsupported `target_id` returns `404`; missing artifact, checksum/manifest mismatch (`503`), and internal inference failure (`500`) return RFC-7807 problem JSON with no fallback predictions.

---

## 4. Scientific & Integrity Safeguards
1. **Immutability:** Never modify `models/final_rf_model.joblib`, `models/final_rf_model.meta.json`, `data/raw/`, `data/processed/`, `data/fingerprints/`, `data/ml/egfr/`, or `data/predictions/egfr/`.
2. **No Refitting:** `.fit()` is never called in `inference.py` or API routers.
3. **Terminology Integrity (`NFR-02`):** Responses and schemas must explicitly label outputs as computational predictions (`predicted_pIC50`, `estimated_ic50_nM`), never as experimentally measured potency or clinical efficacy, and label `ensemble_disagreement` as tree-to-tree spread rather than calibrated confidence.
4. **No SMILES Reconstruction (`CON-05`):** Always retain `original_smiles`, `canonical_smiles`, and `standardized_smiles` from input/standardization.

---

## 5. Acceptance Criteria
- [ ] `backend/ml/inference.py` verifies `pre_test_freeze_manifest_py313_17.json` (`e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337`), `final_rf_model.meta.json`, and `models/final_rf_model.joblib` (`49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d`) before `joblib.load()`, failing closed on any mismatch.
- [ ] `BioactivityInferenceService` standardizes input SMILES via `MolecularCleaner`, generates 2048-bit Morgan fingerprints via `MorganFingerprintGenerator`, reuses `ApplicabilityDomain` with frozen $D_{90}/D_{99}$ thresholds and exclusively the `4,423` unique outer-training reference fingerprints (no recalibration, no outer-test/validation structures), and computes `predicted_pIC50`, `estimated_ic50_nM`, and `ensemble_disagreement`.
- [ ] `POST /api/predictions/predict` and `GET /api/predictions/model-status` are documented in `/docs`, enforce explicit RFC-7807 error handling (no fallback predictions on integrity failures), and `model-status` omits local filesystem paths and scientific-validity claims.
- [ ] All unit and API tests in `tests/test_ml_inference.py` and `tests/test_api_predictions.py` pass without modifying any frozen Phase 4.4 artifacts.
- [ ] Phase 5 (Plans 5.1–5.4) remains cleanly scoped for candidate ranking, batch CSV upload/export, and end-to-end system tests.
