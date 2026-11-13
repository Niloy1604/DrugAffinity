---
updated: 2026-11-13T19:40:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.2 Complete & Verified (Awaiting User Review/Authorization Before Plan 4.3)
**Plan:** Plan 4.2 Closed (ML Dataset Construction, Sample Weighting & Bemis–Murcko Scaffold Splitting)

## Last Action

Completed, tested, and fully verified Plan 4.2:
1. **ML Dataset Construction & Feature Matrix Assembly (`backend/ml/dataset.py`):**
   - Ingested standardized compound dataset and decoded base64 Morgan fingerprints via binary text stream.
   - Primary feature matrix $X \in \mathbb{R}^{5563 \times 2048}$ (uint8 binary features).
   - Target vector $y \in \mathbb{R}^{5563}$ ($\text{pIC}_{50}$ continuous values ranging from $1.6021$ to $11.5229$).
   - Total sample weight sum $= 5,528.0$ across 5,528 unique standardized chemical structures.
   - Replicate weighting: 5,493 single-record compounds assigned $w_i = 1.0$; 35 duplicate groups (70 records) assigned $w_i = 1/m_s$ ($0.5$ per replicate).
   - Strict exclusions enforced: 2 discordant duplicate structures (4 records total, $\Delta\text{pIC}_{50} = 1.835$ and $1.422$) and monatomic zinc dication $[Zn+2]$ (1 record, CHEMBL1200679).
   - Retained edge case: Sulforaphane (`CHEMBL48802`, acyclic isothiocyanate with 23 Morgan bits) retained with explicit acyclic assignment handling.
2. **Sensitivity Dataset Loaders & Semantics:**
   - `load_sensitivity_dataset_with_zinc`: $N = 5,564$ records, 5,529 unique structures, total weight sum $= 5,529.0$.
   - `load_consensus_averaged_dataset`: $N = 5,528$ records, 5,528 unique structures, unweighted ($w = \mathbf{1}$). Strictly designated for secondary sensitivity analysis; arithmetic averaging is documented as an empirical heuristic, not a biologically verified consensus measurement.
3. **Bemis–Murcko Scaffold Splitting (`backend/ml/scaffold.py`):**
   - 80/20 outer train/test partition:
     - Train: 4,432 records, 4,423 unique structures, sample weight sum $= 4,423.0$ ($80.01\%$), 1,676 unique cyclic scaffolds.
     - Test: 1,131 records, 1,105 unique structures, sample weight sum $= 1,105.0$ ($19.99\%$), 238 unique cyclic scaffolds.
     - Total cyclic scaffolds: $1,676 + 238 = 1,914$ unique scaffolds (100% accounted for, exactly matching the 1,914 cyclic scaffolds across 5,527 cyclic structures).
     - Zero non-empty scaffold leakage ($\mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \emptyset$).
     - Zero structure leakage ($\mathcal{G}_{\text{train}} \cap \mathcal{G}_{\text{test}} = \emptyset$).
     - Sulforaphane allocated deterministically to outer training partition.
   - Descriptive potency distributions & exploratory empirical CDF divergence:
     - Train: Mean $= 6.575$, Std $= 1.409$, Median $= 6.565$, IQR $= 1.959$
     - Test: Mean $= 6.967$, Std $= 1.323$, Median $= 7.092$, IQR $= 1.838$
     - Maximum empirical CDF distance $D = 0.1420$ ($p < 10^{-18}$) reflecting inherent chemotype potency shifts under out-of-scaffold partitioning. Evaluated strictly as an exploratory diagnostic given violation of i.i.d. independence assumptions.
4. **Nested Inner `ScaffoldGroupKFold` 5-Fold Cross-Validation (`backend/ml/scaffold.py`):**
   - Strictly partitioned within the outer training set (nested inner CV) using `inner_scaffold_cv_split`.
   - 100% outer test isolation: zero outer-test structures, scaffolds, or indices appear in any inner training or validation fold.
   - Bin-packed the 1,676 outer training cyclic scaffolds across $K=5$ inner folds:
     - Fold 1: 3,546 train, 886 val (weight 885.0), 335 val scaffolds.
     - Fold 2: 3,546 train, 886 val (weight 885.0), 336 val scaffolds.
     - Fold 3: 3,545 train, 887 val (weight 884.0), 335 val scaffolds.
     - Fold 4: 3,547 train, 885 val (weight 884.0), 335 val scaffolds.
     - Fold 5: 3,545 train, 887 val (weight 884.0), 335 val scaffolds.
   - Total validated sample weight $= 885.0 + 885.0 + 884.0 + 884.0 + 884.0 = 4,422.0$ (matching cyclic outer training weight $4,423.0 - 1.0$).
   - Total validated scaffolds $= 335 + 336 + 335 + 335 + 335 = 1,676$ (100% of outer training scaffolds, 0 missing, 0 duplicated).
   - Zero scaffold overlap and zero structure leakage across all pairs of inner validation folds.
   - Sulforaphane included in training fit subsets and filtered out of validation scoring sets.
5. **Grouped Random Split Comparison:**
   - 80/20 grouped random split demonstrates 69.8% test scaffold overlap with training set, establishing the empirical necessity of scaffold splitting to avoid analog memorization.
6. **Persisted Manifests (`data/ml/egfr/`):**
   - `scaffold_split_indices.json` (60,542 bytes)
   - `random_split_indices.json` (60,485 bytes)
   - `dataset_metadata.json` (2,939 bytes)
7. **Jupyter Notebook Execution (`notebooks/phase4/02_scaffold_analysis_and_splits.ipynb`):**
   - Generated via reproducible script `scripts/generate_scaffold_splits_notebook.py`.
   - Executed top-to-bottom via `jupyter nbconvert` using named kernel `drugaffinity-venv`: 11 code cells executed, 0 errors, all plots and summary tables rendered.
8. **Automated Testing & Full Regression:**
   - Plan 4.2 dedicated test suite `tests/test_ml_dataset_and_splits.py`: 12 passed out of 12.
   - Full regression suite across all 13 test files: 235 passed, 0 failed, 1 warning (2m19s).
9. **Scientific Artifact Baselines:**
   - All 7 core Phase 2/3 dataset and fingerprint artifacts verified 100% bitwise identical against canonical SHA-256 hashes.

## Next Steps

1. Await user review and explicit authorization to begin Plan 4.3 (Model Training Framework, Baseline Progression & Scaffold-Aware Cross-Validation).
2. Do not begin model training or hyperparameter tuning until Plan 4.2 is accepted.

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
