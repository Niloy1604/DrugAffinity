---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 1 - Foundation, Target Registry, CSV Storage & Initial FastAPI App
**Status:** executing
**Plan:** Plan 1.1 Complete; Plan 1.2 Ready

## Last Action

Completed Plan 1.1:
1. Created isolated `.venv` at project root using Python 3.13.7.
2. Installed and verified all dependencies in 4 logical groups (Foundation, Cheminformatics & Vision, ML & Visualization, API & Testing).
3. Verified RDKit structure parsing on benzene (`c1ccccc1`) returning 6 atoms, molecular weight 78.11 g/mol, and canonical SMILES `c1ccccc1`.
4. Verified OpenCV version `5.0.0.93`.
5. Pinned exact versions in `requirements.txt` and verified via `scripts/verify_env.py`.

## Next Steps

1. User reviews Plan 1.1 verification results.
2. Execute Plan 1.2: Storage Abstraction Layer (`BaseStorageAdapter` & `CSVStorageAdapter`).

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
