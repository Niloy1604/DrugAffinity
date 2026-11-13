---
updated: 2026-11-13T21:25:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.3 Complete & Verified (Awaiting User Review/Authorization Before Plan 4.4)
**Plan:** Plan 4.3 Closed (Model Training Framework, Baseline Progression & Scaffold-Aware Cross-Validation)

## Last Action

Completed, tested, and fully verified Plan 4.3:
1. **Structure-Weighted Evaluation Protocol (`backend/ml/evaluation.py`):**
   - Implemented `EvaluationMetrics` container and `compute_weighted_metrics`.
   - Primary structure-weighted metrics: $\text{MAE}_w, \text{RMSE}_w, R^2_w, \text{MedAE}_s, r_w, \rho_s$.
   - Supplementary unweighted metrics: $\text{MAE}_{unw}, \text{RMSE}_{unw}, R^2_{unw}, r_{unw}$.
   - Structure-level Spearman rank correlation ($\rho_s$) computed across per-structure mean experimental $\text{pIC}_{50}$ and predicted $\hat{y}_s$.
2. **Model Progression Hierarchy (`backend/ml/models.py`):**
   - Level 0: Dummy Baselines (`dummy_mean`, `dummy_median`) establishing naive performance floor.
   - Level 1: Regularized Linear Baseline (`ridge` / `RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])`).
   - Level 2: Non-Linear Ensemble Baseline (`random_forest` / `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)`).
   - Level 3: Extremely Randomized Trees Baseline (`extra_trees` / `ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)`).
   - Level 4: Gradient Boosted Trees Baseline (`hist_gradient_boosting` / `HistGradientBoostingRegressor(random_state=42, max_iter=100)`).
   - Factory function `create_model` and `get_baseline_model_hierarchy` with uniform sample weight support.
3. **Cross-Validation Training & Benchmarking Engine (`backend/ml/training.py`):**
   - Strict nested inner 5-fold cross-validation operating exclusively on the outer training set ($N=4,432$ records, aggregate weight $= 4,423.0$).
   - Outer test set ($N=1,131$ records, 1,105 unique structures, 238 scaffolds) strictly locked and isolated (zero leakage).
   - Empirical results across the 5 inner folds:
     - `dummy_mean`: $\text{Val MAE}_w = 1.1802 \pm 0.0481, \text{Val } R^2_w = -0.0214 \pm 0.0112, \text{Val } \rho_s = 0.0000$
     - `dummy_median`: $\text{Val MAE}_w = 1.1833 \pm 0.0466, \text{Val } R^2_w = -0.0257 \pm 0.0159, \text{Val } \rho_s = 0.0000$
     - `ridge`: $\text{Val MAE}_w = 0.7371 \pm 0.0462, \text{Val } R^2_w = 0.5330 \pm 0.0188, \text{Val } \rho_s = 0.7443 \pm 0.0176$
     - `random_forest`: $\text{Val MAE}_w = 0.6904 \pm 0.0381, \text{Val } R^2_w = 0.5860 \pm 0.0452, \text{Val } \rho_s = 0.7712 \pm 0.0285$
     - `extra_trees`: $\text{Val MAE}_w = 0.8671 \pm 0.0636, \text{Val } R^2_w = 0.3050 \pm 0.0860, \text{Val } \rho_s = 0.6447 \pm 0.0466$
     - `hist_gradient_boosting`: $\text{Val MAE}_w = 0.7046 \pm 0.0329, \text{Val } R^2_w = 0.5781 \pm 0.0342, \text{Val } \rho_s = 0.7618 \pm 0.0196$
4. **Sensitivity Analyses Evaluated:**
   - Zinc Dication Sensitivity (`CHEMBL1201219` added to training set, $N=5,564$): $\text{Val MAE}_w = 0.6562 \pm 0.0256, \text{Val } R^2_w = 0.6086, \text{Val } \rho_s = 0.7823$. Confirms pipeline stability.
   - Consensus Averaged Sensitivity ($N=5,528$ unique structures): $\text{Val MAE}_w = 0.6896 \pm 0.0338, \text{Val } R^2_w = 0.5844, \text{Val } \rho_s = 0.7699$. Difference against primary structure-weighted protocol is $\le 0.0008$ $\text{pIC}_{50}$ units.
5. **Persisted Benchmark Manifests & Diagnostic Visualizations:**
   - `data/ml/egfr/model_benchmarks_cv.json` (complete per-fold metrics, statistics, and metadata).
   - `data/ml/egfr/baseline_progression_cv_comparison.png` (4-panel diagnostic figure).
6. **Jupyter Notebook Execution (`notebooks/phase4/03_baseline_model_comparisons.ipynb`):**
   - Generated via reproducible script `scripts/generate_model_comparisons_notebook.py`.
   - Executed top-to-bottom via `jupyter nbconvert` using named kernel `drugaffinity-venv`: 9 code cells executed, 0 errors, all tables and plots rendered.
7. **Automated Testing & Full Regression:**
   - Plan 4.3 dedicated test suite `tests/test_ml_training.py`: 7 passed out of 7.
   - Full regression suite across all 14 test files: 242 passed, 0 failed, 1 warning (1m02s).
8. **Scientific Artifact Baselines:**
   - All 7 core Phase 2/3 dataset and fingerprint artifacts verified 100% bitwise identical against canonical SHA-256 hashes.

## Next Steps

1. Present Plan 4.3 completion report to user.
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
| Evaluation Protocol | Structure-weighted primary metrics ($\text{MAE}_w, \text{RMSE}_w, R^2_w, \text{MedAE}_s, r_w, \rho_s$) | 2026-11-13 | Phase 4 |
| Baseline ML Model & Split | Random Forest Regressor with Bemis-Murcko scaffold train/val/test split | 2026-11-11 | Phase 4 |
| Target & Dataset Scope | Human EGFR + TeachOpenCADD T001 dataset | 2026-11-11 | Phase 1-5 |

## Blockers

None.

## Concerns

None. Plan 4.1 is fully validated and self-contained.
