---
updated: 2026-11-13T23:30:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.3 Closed & Approved | Plan 4.4 Proposal Revision v1.3.4 (Awaiting User Review & Approval)
**Plan:** Plan 4.4 Proposal Revision v1.3.4 (Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain)
**Outer Test Isolation:** 🔒 Outer test set (N=1,131 records, 1,105 structures, 238 scaffolds) is **STRICTLY LOCKED AND UNTOUCHED**.

## Last Action: Plan 4.3 Formal Closure & Approval

Plan 4.3 received explicit user approval and is formally closed.
- **Reference Implementation Commit:** `a56732ec2ad3ac3ba7d52a946d1369c265fe2fca` (`a56732e`)
- **Final Benchmark Progression Results (5-Fold Inner Scaffold CV on Outer Train Partition, $N=4,432$ records, aggregate weight $= 4,423.0$):**
  - **Dummy (Mean):** $\text{Val MAE}_w = 1.1802 \pm 0.0481, \text{Val RMSE}_w = 1.4127 \pm 0.0749, \text{Val } R^2_w = -0.0214 \pm 0.0112, \text{Val } \rho_s = 0.0000 \pm 0.0000$
  - **Dummy (Median):** $\text{Val MAE}_w = 1.1833 \pm 0.0466, \text{Val RMSE}_w = 1.4156 \pm 0.0719, \text{Val } R^2_w = -0.0257 \pm 0.0159, \text{Val } \rho_s = 0.0000 \pm 0.0000$
  - **Ridge (L2, Option B ScaffoldRidgeCV):** $\text{Val MAE}_w = 0.7371 \pm 0.0462, \text{Val RMSE}_w = 0.9548 \pm 0.0485, \text{Val } R^2_w = 0.5330 \pm 0.0188, \text{Val } \rho_s = 0.7443 \pm 0.0176$ ($\alpha^* = 10.0$ across all 5 folds via 3-fold inner `ScaffoldGroupKFold` over inner train partition)
  - **Random Forest (Lead Architecture):** $\text{Val MAE}_w = \mathbf{0.6904 \pm 0.0381}, \text{Val RMSE}_w = \mathbf{0.8973 \pm 0.0459}, \text{Val } R^2_w = \mathbf{0.5860 \pm 0.0452}, \text{Val } \rho_s = \mathbf{0.7712 \pm 0.0285}, \text{Val MedAE}_s = \mathbf{0.5528 \pm 0.0531}$
  - **Extra Trees:** $\text{Val MAE}_w = 0.8671 \pm 0.0636, \text{Val RMSE}_w = 1.1635 \pm 0.0948, \text{Val } R^2_w = 0.3050 \pm 0.0860, \text{Val } \rho_s = 0.6447 \pm 0.0466$
  - **HistGradientBoosting:** $\text{Val MAE}_w = 0.7046 \pm 0.0329, \text{Val RMSE}_w = 0.9065 \pm 0.0414, \text{Val } R^2_w = 0.5781 \pm 0.0342, \text{Val } \rho_s = 0.7618 \pm 0.0196$
- **Consensus Sensitivity Reconciliation:**
  - $\text{Val MAE}_w = 0.6874 \pm 0.0358, \text{Val RMSE}_w = 0.8968 \pm 0.0441, \text{Val } R^2_w = 0.5866 \pm 0.0416, \text{Val } \rho_s = 0.7703 \pm 0.0265$
  - Concordance with primary RF baseline ($0.6904$): $|\Delta \text{MAE}_w| = 0.0030$ $\text{pIC}_{50}$ units.
- **Scaffold-Aware Ridge Hyperparameter Tuning:**
  - Replaced GCV with 3-fold inner `ScaffoldGroupKFold` (`ScaffoldRidgeCV` in `backend/ml/models.py`) strictly on each fold's inner training partition.
  - Selected alpha is $\alpha^* = 10.0$ across all 5 folds.
- **Corrected Zinc Sensitivity Analysis:**
  - Canonical `CHEMBL1200679` (Zinc chloride, standardized SMILES `[Zn+2]`, structure hash `3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b`, index 4063 in `ds_zinc`) included strictly in training folds; rejected incorrect index 5563 (Phloretin); $\text{Val MAE}_w = 0.6917 \pm 0.0368$ ($\Delta \text{MAE}_w = +0.0013$ $\text{pIC}_{50}$ units).
- **Deterministic Consensus Index Ordering:**
  - Enforced `sorted(...)` index ordering, eliminating `PYTHONHASHSEED` randomization artifact during Random Forest bootstrap sampling. Verified via `test_consensus_benchmark_reproducibility_across_pythonhashseed`.
- **Final Test Suite Status:**
  - Full regression across all 14 test modules: **246 passed, 0 failed, 1 warning** (96.50s).
  - Immutability confirmed: 12 Phase 3 legacy test files and Plan 4.2 test file are 100% byte-for-byte identical to commits `41510b1` and `e996208`.
- **Jupyter Notebook Execution Status:**
  - `notebooks/phase4/03_baseline_model_comparisons.ipynb`: 9/9 code cells executed successfully via `jupyter nbconvert` with 0 errors.
- **Phase 2/3 Canonical Artifact Integrity:**
  - All 7 canonical artifacts verified bitwise immutable via cryptographic SHA-256 checks.
- **Outer Test Set Isolation:**
  - Outer test set ($N=1,131$ records, 1,105 structures, 238 scaffolds, weight $= 1,105.0$) remains **strictly locked, unseen, and unaccessed**.

## Next Steps

1. Review and approve the Plan 4.4 Proposal (Version 1.3.4): *Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain* (`.gsd/PLAN-4.4.md`).
2. Await explicit user authorization before initiating implementation of Sub-Plan 4.4.1.
3. The outer test set remains strictly locked and untouched until the Sub-Plan 4.4.3 unlock gate.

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
