---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 2 - Scientific Preprocessing, Structure Standardization & Activity Validation
**Status:** executing
**Plan:** Plan 2.3 Complete; Plan 2.4 Ready

## Last Action

Completed Plan 2.3 (EGFR Full Dataset Preprocessing & Duplicate Structure Audit):
1. Implemented `backend/preprocessing/pipeline.py` (`PreprocessingPipeline`) connecting `MolecularCleaner`, `ActivityHarmonizer`, and atomic persistence.
2. Implemented `BaseActivityHandler`, `IC50Handler`, and `ActivityHandlerRegistry` in `backend/preprocessing/activity.py` establishing extensible architecture for future endpoints ($K_i, K_d, \text{EC}_{50}$) while restricting current execution strictly to $\text{IC}_{50}$.
3. Executed preprocessing on all 5,568 raw EGFR records (`data/raw/egfr/EGFR_compounds.csv`):
   - Input records: 5,568 | Output records: 5,568 (100% row preservation).
   - Structure valid: 5,568 (0 failed).
   - Model-ready: 5,568 (5,446 `READY_FOR_MODELING`, 122 `READY_WITH_WARNINGS`).
   - Unique standardized parent structures: 5,531.
   - Duplicate parent structure groups: 37 (accounting for 74 records, 2 replicates each).
   - Duplicate variance screening: 29 pairs Low Variation ($\le 3\times$), 6 pairs Moderate Variation ($3\times-10\times$), 2 pairs Substantial Discrepancy ($> 10\times$).
   - Replicate measurements preserved without averaging.
   - Stereochemistry audited: 1,267 potential, 759 defined, 508 undefined, 896 geometric $E/Z$.
4. Generated output artifacts:
   - `data/processed/egfr/EGFR_compounds_standardized.csv` (2,848.38 KB).
   - `data/processed/egfr/EGFR_preprocessing_report.json` (4.27 KB).
5. Verified 100% raw file immutability post-execution (`SHA-256: 58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016`).
6. Full test suite: 80/80 tests passing (0 failures).

## Next Steps

1. User reviews Plan 2.3 execution results and reconciliation statistics.
2. Implement Plan 2.4: Dataset Preprocessing API Endpoints & Preprocessing Report (`/api/preprocessing/status`, `/api/preprocessing/report`).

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
