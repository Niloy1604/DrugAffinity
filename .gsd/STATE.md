---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 1 - Foundation, Target Registry, CSV Storage & Initial FastAPI App
**Status:** planning
**Plan:** None (Phase 1 plans revised and awaiting user confirmation)

## Last Action

Updated project specification, requirements, and roadmap reflecting user refinements:
1. Moved initial FastAPI setup into Phase 1 (`backend/main.py`, `/health`, `/api/targets`).
2. Added Python environment compatibility check on Windows with dedicated `.venv`.
3. Added explicit requirement to distinguish experimental assay records from unique compounds and log all structural standardizations.
4. Specified reference compound selection is flexible (chosen from dataset or custom SMILES; Gefitinib as default example).
5. Enforced strict train/validation/test separation via Bemis-Murcko scaffold splitting with comprehensive metrics (MAE, RMSE, $R^2$, Pearson $r$).
6. Ensured predicted pIC50, estimated IC50, and Tanimoto similarity are separate output fields, retaining original SMILES.
7. Mandated beginner-friendly structure for each plan with execution and verification instructions.

## Next Steps

1. User reviews the revised Phase 1 plan breakdown.
2. Upon user approval, begin Plan 1.1 execution.

## Active Decisions

| Decision | Choice | Made | Affects |
|----------|--------|------|---------|
| Primary Language & Runtime | Python on Windows (verified compatibility in `.venv`) | 2026-11-11 | All phases |
| API Layer Setup | FastAPI initialized in Phase 1 (`/health`, `/api/targets`) | 2026-11-11 | Phase 1 & all phases |
| Storage Technology | `CSVStorageAdapter` via Pandas (MongoDB planned future) | 2026-11-11 | Storage layer, Phase 1 |
| SQL Exclusion | No SQLite / PostgreSQL | 2026-11-11 | Storage architecture |
| Cheminformatics Engine | RDKit for chemical graphs, SMILES, fingerprints | 2026-11-11 | Phase 2, 3, 4, 5 |
| Computer Vision Engine | OpenCV installed in environment for future vision needs | 2026-11-11 | Phase 1 environment |
| Reference Compound Selection | User-chosen from dataset or custom SMILES (Gefitinib default example) | 2026-11-11 | Phase 3 |
| Baseline ML Model & Split | Random Forest Regressor with Bemis-Murcko scaffold train/val/test split | 2026-11-11 | Phase 4 |
| Target & Dataset Scope | Human EGFR + TeachOpenCADD T001 dataset | 2026-11-11 | Phase 1-5 |

## Blockers

None.

## Concerns

- Virtual environment package installation requires running pip commands.
- On Windows, paths with spaces or special characters need careful quotation in PowerShell scripts.

## Session Context

Phase 1 plans structured and presented to user. No code execution will begin until user provides explicit approval.
