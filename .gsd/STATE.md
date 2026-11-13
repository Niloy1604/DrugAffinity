---
updated: 2026-11-13T22:15:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.3 Complete & Verified (Targeted Corrections Approved & Applied; Awaiting Plan 4.4 Authorization)
**Plan:** Plan 4.3 Closed (Model Training Framework, Baseline Progression & Scaffold-Aware Cross-Validation)

## Last Action

Applied all approved targeted corrections and conducted final reproducibility verification for Plan 4.3:
1. **Ridge — Implemented Option B (`ScaffoldRidgeCV` in `backend/ml/models.py`):**
   - Replaced GCV with 3-fold inner `ScaffoldGroupKFold` hyperparameter selection strictly on each fold's inner-training partition.
   - Evaluated candidate alphas: `[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]`.
   - Alpha selection metric: negative structure-weighted MAE (`neg_mean_absolute_error`) with deterministic tie-breaking to smaller alpha.
   - Zero scaffold and structure leakage confirmed; outer validation and outer test sets strictly unseen.
   - Selected alpha across all 5 folds: $\alpha^* = 10.0$ for Folds 1, 2, 3, 4, and 5.
   - Performance: $\text{Val MAE}_w = 0.7371 \pm 0.0462, \text{Val RMSE}_w = 0.9548 \pm 0.0485, \text{Val } R^2_w = 0.5330 \pm 0.0188, \text{Val } \rho_s = 0.7443 \pm 0.0176$.
2. **Corrected Zinc Sensitivity Benchmark (`backend/ml/training.py`):**
   - Verified ground truth source record: `CHEMBL1200679` (Zinc chloride, standardized SMILES `[Zn+2]`, structure hash `3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b`, index 4063 in `ds_zinc`).
   - Fixed index misalignment: mapped primary indices dynamically ($i \to i \text{ if } i < 4063 \text{ else } i + 1$).
   - Replaced clerical typo `CHEMBL1201219` with canonical `CHEMBL1200679`.
   - Confirmed Phloretin (`CHEMBL45068`, index 5563) is rejected.
   - Recomputed benchmark from scratch: $\text{Val MAE}_w = 0.6917 \pm 0.0368, \text{Val RMSE}_w = 0.9007 \pm 0.0464, \text{Val } R^2_w = 0.5832 \pm 0.0401, \text{Val } \rho_s = 0.7683 \pm 0.0243$.
   - Delta vs primary RF: $\Delta \text{MAE}_w = +0.0013$ $\text{pIC}_{50}$ units.
3. **Reconciled Consensus Sensitivity Benchmark (`backend/ml/training.py`):**
   - Enforced deterministic canonical sorting for consensus dataset structure indices (`sorted(...)`), eliminating Python process-level `PYTHONHASHSEED` randomization artifact during Random Forest bootstrap index sampling.
   - Recomputed consensus benchmark from scratch: $\text{Val MAE}_w = 0.6874 \pm 0.0358, \text{Val RMSE}_w = 0.8968 \pm 0.0441, \text{Val } R^2_w = 0.5866 \pm 0.0416, \text{Val } \rho_s = 0.7703 \pm 0.0265$.
   - Verified structure counts: 3,538-3,539 unique structures per training fold, 884-885 unique structures per validation fold.
   - Concordance with primary RF baseline ($0.6904$): $|\Delta \text{MAE}_w| = 0.0030$ $\text{pIC}_{50}$ units.
4. **Primary Benchmark Metrics Reconciled:**
   - Primary Random Forest ($N=5,563$, 100 trees, random_state=42):
     - $\text{Val MAE}_w = 0.6904 \pm 0.0381$
     - $\text{Val RMSE}_w = 0.8973 \pm 0.0459$
     - $\text{Val } R^2_w = 0.5860 \pm 0.0452$
     - $\text{Val } \rho_s = 0.7712 \pm 0.0285$
     - $\text{Val MedAE}_s = 0.5528 \pm 0.0531$
   - Harmonized benchmark JSON (`model_benchmarks_cv.json`), notebook (`03_baseline_model_comparisons.ipynb`), and reports to exact machine-verified values.
5. **Sensitivity-Analysis & Model Interpretation Wording Corrected:**
   - Replaced mathematical equivalence claims with: *"Empirically concordant within 0.0030 pIC50 units in this dataset (|0.6874 - 0.6904| = 0.0030). This is an observed result and does not establish general mathematical equivalence between individual-record weighted MAE and MAE calculated from averaged replicate labels."*
   - Corrected unsupported biological interpretations to standard empirical descriptors: *"improved predictive performance on the current ECFP4 representation"*, *"observed model overfitting"*, and *"predicted biochemical potency"*.
6. **Jupyter Notebook Execution (`notebooks/phase4/03_baseline_model_comparisons.ipynb`):**
   - Executed top-to-bottom via `jupyter nbconvert --inplace`: 9 code cells executed, 0 errors.
7. **Automated Testing & Full Regression:**
   - Dedicated ML training tests (`tests/test_ml_training.py`): 9 passed out of 9 (added tests for `ScaffoldRidgeCV` tuning isolation and zinc index mapping).
   - Full regression suite across all 14 test modules: **244 passed, 0 failed, 1 warning** (41.70s).
   - Outer test set ($N=1,131$ records, 1,105 structures, 238 scaffolds) strictly locked and unseen.

## Next Steps

1. Present Plan 4.3 reconciliation and completion report to user.
2. Await user review and explicit authorization before proceeding to Plan 4.4 (Hyperparameter Tuning, Model Selection & Outer Test Set Generalization Evaluation).
3. Outer test set ($N=1,131$ records, 1,105 structures, 238 scaffolds) remains strictly locked and unseen until Plan 4.4.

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
