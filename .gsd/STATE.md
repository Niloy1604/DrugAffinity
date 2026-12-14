---
updated: 2026-12-14T14:44:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** ✅ Plan 4.4 Complete & Archived | 📋 Plan 4.5 Planned (Awaiting User Review & Approval)
**Plan:** Plan 4.5 (Model Serialization, Inference Service & FastAPI Prediction Endpoints)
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

## Next Steps

1. Review and approve `.gsd/PLAN-4.5.md` (Model Serialization, Inference Service & FastAPI Prediction Endpoints).
2. Upon approval, implement Plan 4.5 (`backend/ml/inference.py`, `backend/api/routers/predictions.py`, `backend/api/schemas/predictions.py`, and unit/API tests).
3. Proceed to Phase 5 (Plans 5.1–5.4: candidate ranking, batch CSV export, and end-to-end tests).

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
