---
updated: 2026-11-14T00:30:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** 🎯 Plan 4.4 Approved (v1.3.4) | Sub-Plan 4.4.1 Complete & Verified (Awaiting User Review & Approval for Sub-Plan 4.4.2)
**Plan:** Plan 4.4 (Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain)
**Frozen Pre-Test Code Commit ($H_{\text{code}}$):** `cbe0a4e93c308bcc02e03d9132d8ab4458ee5823`
**Outer Test Isolation:** 🔒 Outer test set (N=1,131 records, 1,105 structures, 238 scaffolds) is **STRICTLY LOCKED AND UNTOUCHED**.

## Last Action: Sub-Plan 4.4.1 Pre-Test Core Modules Implementation & Verification

Sub-Plan 4.4.1 has completed full implementation, unit verification, and follow-up corrections:
- **Original Implementation Commit:** `76db0059837a93783d96f4cd9cd919662004f5e4`
- **Follow-Up Refinement Commit:** `d16f90935ae564a514e02e8dd0b94666c2d97827`
- **Final Protocol Protection Commit ($H_{\text{code}}$):** `cbe0a4e93c308bcc02e03d9132d8ab4458ee5823`
- **Applicability Domain Terminology:**
  - Standardized strictly to `IN_DOMAIN` ($D(q) \le D_{90}$), `BORDERLINE` ($D_{90} < D(q) \le D_{99}$), and `OUT_OF_DOMAIN` ($D(q) > D_{99}$).
  - Random Forest tree-to-tree standard deviation designated formally as **ensemble disagreement**, not calibrated predictive uncertainty or confidence.
- **Centralized Evaluation-Critical Inventory (`EVALUATION_CRITICAL_PATHS`):**
  - Expanded to cover all existing modules and configurations including the evaluation protocol itself: `[".gsd/PLAN-4.4.md", "backend/ml/", "backend/cheminformatics/", "backend/preprocessing/", "backend/datasets/", "backend/core/", "tests/", "scripts/", "requirements.txt", "pytest.ini", "VERSION"]`.
  - All scripts in `scripts/` and platform version `VERSION` are tracked in Git.
- **Six-Point Provenance Verification Gate:**
  - All 6 checks passing cleanly with zero uncommitted critical files and zero artifact mismatches.
- **Artifact Integrity:**
  - All canonical Phase 2/3 and Plan 4.2/4.3 data artifacts remain 100% bitwise immutable.
- **Outer Test Isolation:**
  - Outer test set ($N=1,131$) has NOT been accessed, predicted upon, or evaluated. No model has been trained on the outer training set.

## Next Steps

1. Await explicit user review and approval of the Sub-Plan 4.4.1 verification report.
2. Upon approval, proceed to **Sub-Plan 4.4.2**: Generate pre-test freeze manifest on outer training set ($N=4,432$), calculate $H_{\text{manifest}}$, present for approval commit ($H_{\text{approval}}$), and fit final Random Forest model.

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
