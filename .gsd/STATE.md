---
updated: 2026-11-13T19:12:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.1 Complete & Verified (Awaiting User Review/Authorization Before Plan 4.2)
**Plan:** Plan 4.1 Closed (Anaconda & Jupyter Integration, Environment Setup & EDA)

## Last Action

Completed, reconciled, and verified Plan 4.1:
1. Environment Setup: Registered named Jupyter kernel `drugaffinity-venv` (`Python 3.13 (DrugAffinity .venv)`), verified discovery via Anaconda Jupyter (`jupyter.exe`).
2. Reproducible EDA Notebook: Generated and executed `notebooks/phase4/01_eda_and_activity_distributions.ipynb` via `jupyter nbconvert` (12 code cells, 0 errors, 0 warnings).
3. Statistical & Chemical Audits Reconciled:
   - Primary modeling dataset: 5,528 unique structures across 5,563 experimental records with total sample weight sum = 5,528.0 ($w_i = 1.0$ for singletons, $w_i = 0.5$ for duplicate pairs).
   - Target vector distribution ($\text{pIC}_{50}$): Mean $\mu = 6.6545$, median $6.6990$, std $\sigma = 1.4010$, spanning from $1.6021$ ($\text{IC}_{50} = 25{,}000{,}000\,\text{nM}$) to $11.5229$ ($\text{IC}_{50} = 0.003\,\text{nM}$). Skewness: $-0.0848$, excess kurtosis: $-0.5168$.
   - Potency tier boundaries:
     - Weak Measured Activity: $\text{pIC}_{50} < 6.0 \iff \text{IC}_{50} > 1{,}000\,\text{nM}$ (1,842 records, $33.11\%$).
     - Intermediate Potency: $6.0 \le \text{pIC}_{50} < 8.0 \iff 10\,\text{nM} < \text{IC}_{50} \le 1{,}000\,\text{nM}$ (2,632 records, $47.31\%$).
     - Highly Potent: $\text{pIC}_{50} \ge 8.0 \iff \text{IC}_{50} \le 10\,\text{nM}$ (1,089 records, $19.58\%$).
     - Total records: $1{,}842 + 2{,}632 + 1{,}089 = 5{,}563$ ($100.0\%$).
   - Duplicate variance: 35 duplicate groups ($\Delta\text{pIC}_{50} \le 1.0$) preserved with structure weights; 2 substantial discrepancies ($\Delta\text{pIC}_{50} > 1.0$) isolated. Structure-level aggregation for Spearman correlation documented as metric-level only.
   - Bemis–Murcko scaffold diversity: 1,914 unique cyclic scaffolds across 5,529 cyclic unique structures (1,300 singletons). Top 10 scaffolds hold exactly 997 unique compounds ($18.03\%$ of cyclic structures, $18.02\%$ of all 5,531 standardized structures).
   - Edge-case chemical classification: Monatomic `[Zn+2]` (0 carbons, 0 bonds, 1 active bit) excluded from primary training and reserved for sensitivity analysis; Sulforaphane (6 carbons, 8 bonds, 23 active bits) retained.
4. Scientific Artifact Integrity: All 7 core Phase 2/3 artifacts verified 100% bitwise identical against canonical SHA-256 baselines.
5. Regression Suite: Full 223 automated tests passed with 0 failures (`pytest tests/ -q`). Test directory tree byte-for-byte identical to Phase 3 commit `41510b1`.
6. Reproducibility & Tracking: Raw dataset reproducibility documented; local raw data file status and untracked framework scaffolding explained. Latest commit: `c53ce36`.

## Next Steps

1. Await user review and explicit authorization to begin Plan 4.2 (ML Dataset Construction, Sample Weighting & Bemis–Murcko Scaffold Splitting).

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
