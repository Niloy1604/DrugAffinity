---
updated: 2026-12-14T15:22:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 5 — Compound Prediction Engine, CSV Export & Complete REST API Suite
**Status:** ✅ Phase 4 Complete (`5163d9d`) | ✅ Phase 5 Complete (Plans 5.1–5.4 Complete)
**Plan:** Phase 5 Complete (Awaiting Final User Review)
**Frozen Pre-Test Code Commit ($H_{\text{code}}$):** `cbe0a4e93c308bcc02e03d9132d8ab4458ee5823`
**Pre-Test Approval Commit ($H_{\text{approval}}$):** `951fa255929bed4b7571c519c582076a55fbf725`
**Python 3.13.17 Migration Commit:** `d0546f332a6da7cdfcc60bb9edcd016005c93104`
**Post-Evaluation Archival & Recovery Commits:** `3902848ec596fd3cf908ef9e660405e68451b72e` → `cedcf3628926f5ce9f1ba1c249fb28bee47760b6`

## Last Action: Plan 4.4 Complete (Sub-Plans 4.4.1–4.4.4, Recovery & Archival)

Plan 4.4 has completed all four sub-plans, deterministic recovery, and post-evaluation archival:
- **Sub-Plan 4.4.1 ($H_{\text{code}}$ = `cbe0a4e93c308bcc02e03d9132d8ab4458ee5823`):** Implemented `backend/ml/{artifacts,domain,evaluation,explainability,freeze}.py` and unit tests.
- **Sub-Plan 4.4.2 ($H_{\text{approval}}$ = `951fa255929bed4b7571c519c582076a55fbf725`):** Generated `data/ml/egfr/pre_test_freeze_manifest.json` (later extended to Python 3.13.17 via `data/ml/egfr/pre_test_freeze_manifest_py313_17.json`, SHA-256 `e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337`, commit `d0546f332a6da7cdfcc60bb9edcd016005c93104`).
- **Sub-Plan 4.4.3 (Final RF Training & Deterministic Recovery):** Trained and verified `models/final_rf_model.joblib` (`9,178,894` bytes, SHA-256 `49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d`, 100 trees, 2,048 bits, dual-fit & reload parity). Deterministically reproduced bit-for-bit after an IDE UTF-8 re-save corrupted the first file (`95cfb1da...`, quarantined outside `models/`).
- **Sub-Plan 4.4.4 (Held-Out Outer-Test Evaluation, $N=1{,}131$ records, $1{,}105$ unique structures, $238$ scaffolds):**
  - $\text{MAE}_w = 0.6793$ (95% CI `[0.5525, 0.7399]`), $\text{RMSE}_w = 0.8996$ (`[0.7295, 0.9676]`), $R^2_w = 0.5384$ (`[0.3954, 0.7199]`), $\text{MedAE}_s = 0.5305$, $r_w = 0.7347$, $\rho_s = 0.6972$ (`[0.6173, 0.8330]`).
  - Outputs preserved in `data/predictions/egfr/outer_test_predictions.csv` (`093aadfa...`), `outer_test_evaluation_report.json` (`0119dcae...`), and `outer_test_evaluation_provenance.json` (`6e43dca7...`).
  - Post-evaluation archival commits: `3902848ec596fd3cf908ef9e660405e68451b72e` (`runners/evaluate_outer_test.py`) and `cedcf3628926f5ce9f1ba1c249fb28bee47760b6` (`outer_test_evaluation_provenance.json`), explicitly documenting that `evaluate_outer_test.py` was untracked at execution time.

## Last Action: Phase 5 Complete (Plans 5.1–5.4)

- **Plan 4.5 (`5163d9d378850febe9d8829a5fd3577c0eaa9ca9`):** Implemented `backend/ml/inference.py`, `backend/api/schemas/predictions.py`, `backend/api/routers/predictions.py`, registered in `backend/main.py`, and passed `275/275` tests (`tests/test_ml_inference.py`, `tests/test_api_predictions.py`, and full regression suite) with all 10 pre-test freeze manifest artifacts verified unchanged.
- **Plan 5.1 (`a23ccda80f0c0ba4de52f05168e62501ad944efc` / follow-up `65570008882c86f7cdb50985e03833e3c176c034`):** Implemented `backend/prediction/{__init__,models,service}.py` (`CandidatePredictionService`, `max_batch_size=1,000`, internal `input_index`, optional reference similarity, mixed-direction tie-breaking) and 12 unit/service tests (`287/287` full suite passing).
- **Plan 5.2 (`57978c973917c2d5a435c9f982c9f9c93140ffc5`):** Implemented `backend/prediction/export.py` (`parse_candidate_csv`, `format_predictions_csv`, `predict_csv_in_chunks` with global consolidation and export-only formula-injection sanitization) and 6 Plan 5.2 tests (`18/18` in `tests/test_prediction.py`, `293/293` full suite passing, all 15 frozen Phase 4.4 / T001 artifacts verified unchanged).
- **Plan 5.3 (`cff4d5d74be5f9e88bacfc03dc183f94ae0b46bd`):** Added `POST /api/predictions/batch`, `POST /api/predictions/batch-csv`, and `POST /api/predictions/export` with strict `extra="forbid"` schemas, consistent RFC-7807 `application/problem+json` handlers, `python-multipart==0.0.34`, and 7 new API tests (`10/10` in `tests/test_api_predictions.py`, `300/300` full suite passing, all 15 frozen artifacts verified unchanged).
- **Plan 5.4 (Complete):** Added `tests/test_api.py` (4 cross-phase E2E, repeatability, OpenAPI, and 15-artifact integrity tests; `304/304` full pytest suite passing) and `scripts/validate_t001_full.py` (extended 5,568-row T001 validation: `total=5568`, `succeeded=5568`, `failed=0`, `in_domain=5241`, `borderline=319`, `out_of_domain=8`, repeatable CSV output, and all 15 frozen artifacts verified unchanged).

## Next Steps

1. Final user review and acceptance of Plan 5.4 / Phase 5 completion.

## Active Decisions

| Decision | Choice | Made | Affects |
|----------|--------|------|---------|
| Primary Language & Runtime | Python on Windows (verified compatibility in `.venv`) | 2026-11-11 | All phases |
| API Layer Setup | FastAPI initialized in Phase 1 (`/health`, `/api/targets`, `/api/preprocessing`, `/api/similarity`) | 2026-11-11 | Phase 1 & all phases |
| Storage Technology | `CSVStorageAdapter` via Pandas (MongoDB planned future) | 2026-11-11 | Storage layer, Phase 1-5 |
| SQL Exclusion | No SQLite / PostgreSQL | 2026-11-11 | Storage architecture |
| Cheminformatics Engine | RDKit for chemical graphs, SMILES, fingerprints | 2026-11-11 | Phase 2, 3, 4, 5 |
| Fingerprint Algorithm | Morgan (ECFP4), radius 2, 2048 bits, chirality preserved via rdFingerprintGenerator | 2026-11-12 | Phase 3, 4, 5 |
| Fingerprint Storage Format | Base64-encoded binary text (344 ASCII chars) + on-bits list | 2026-11-12 | Phase 3, 4, 5 |
| Jupyter Kernel Parity | Named kernel `drugaffinity-venv` mapped directly to `.venv` | 2026-11-13 | Phase 4 |
| Duplicate Policy | Record-level labels with structure-aware sample weighting ($w_s = 1.0$) | 2026-11-13 | Phase 4 |
| Inorganic Singleton Policy | Monatomic `[Zn+2]` excluded from primary ML; evaluated in sensitivity analysis | 2026-11-13 | Phase 4 |
| Scaffold Splitting Strategy | Bemis–Murcko scaffold-grouped cross-validation (`ScaffoldGroupKFold`) | 2026-11-13 | Phase 4 |
| Ridge Hyperparameter Tuning | 3-Fold inner `ScaffoldGroupKFold` over inner train partition (`ScaffoldRidgeCV`) | 2026-11-13 | Phase 4 |
| Evaluation Protocol | Structure-weighted primary metrics ($\text{MAE}_w, \text{RMSE}_w, R^2_w, \text{MedAE}_s, r_w, \rho_s$) | 2026-11-13 | Phase 4 |
| Baseline ML Model & Split | Random Forest Regressor with Bemis-Murcko scaffold train/val/test split | 2026-11-11 | Phase 4 |
| Target & Dataset Scope | Human EGFR + TeachOpenCADD T001 dataset | 2026-11-11 | Phase 1-5 |

## Blockers

None.

## Concerns

None. Plan 4.3 is fully verified and self-contained.
