---
updated: 2026-11-13T17:15:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🔄 In Progress (Plan 4.1 Completed; Awaiting User Review before Plan 4.2)
**Plan:** Plan 4.1 Completed (Anaconda & Jupyter Integration, Environment Setup & EDA)

## Last Action

Completed and verified Plan 4.1:
1. Environment Setup: Installed `ipykernel` in project virtual environment (`.venv`). Registered named Jupyter kernel `drugaffinity-venv` (`Python 3.13 (DrugAffinity .venv)`) in user configuration. Verified discovery via Anaconda Jupyter.
2. Created and executed reproducible EDA notebook: `notebooks/phase4/01_eda_and_activity_distributions.ipynb`. Executed head-to-tail via `jupyter nbconvert` with 12 code cells, 0 errors, and zero deprecation warnings.
3. Conducted comprehensive chemical and statistical audits:
   - Verified dataset accounting: 5,568 raw/standardized records, 5,531 unique structures. Primary modeling dataset: 5,528 unique structures across 5,563 experimental records with sample weight sum = 5,528.0.
   - Evaluated $\text{pIC}_{50}$ distribution: mean $\mu = 6.6545$, median $6.6990$, std $\sigma = 1.4010$, spanning $1.6021$ to $11.5229$.
   - Audited 37 duplicate groups (74 records): verified 35 duplicate groups ($\Delta \text{pIC}_{50} \le 1.0$) and isolated 2 substantial discrepancies ($\Delta \text{pIC}_{50} > 1.0$) as qualitative case studies.
   - Demonstrated structure-weighted sample weighting ($w_i = 0.5$ for duplicate pairs, $w_i = 1.0$ for singletons) aligns with the empirical CDF with $< 0.3\%$ divergence.
   - Audited vector sparsity: 2048-bit Morgan ECFP4 fingerprints exhibit mean active bit count of 56.9 bits ($97.2\%$ sparsity).
   - Characterized scaffold diversity: 1,914 unique Murcko scaffolds, 1,300 singletons ($67.9\%$), top 10 scaffolds hold $18.0\%$ of compounds.
   - Audited acyclic structures: exactly 2 compounds have empty scaffolds (`""`). Monatomic inorganic zinc dication `[Zn+2]` (1 bit) is excluded from primary ML and designated for sensitivity analysis; Sulforaphane (23 bits) is retained.
4. Scientific Artifact Integrity: All 7 Phase 2 and Phase 3 core dataset and fingerprint artifacts verified 100% bitwise intact.
5. Regression Suite: Full 223 automated tests passed with 0 failures and 0 regressions.

## Next Steps

1. Present Plan 4.1 completion report to user.
2. Await user review and authorization before beginning Plan 4.2 (ML Dataset Construction, Sample Weighting & Bemis–Murcko Scaffold Splitting).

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
