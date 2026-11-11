---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 2 - Scientific Preprocessing, Structure Standardization & Activity Validation
**Status:** executing
**Plan:** Plan 2.1 Complete; Plan 2.2 Ready

## Last Action

Completed Plan 2.1:
1. Implemented `backend/preprocessing/models.py` (`CleanedMoleculeResult`, `StandardizationStatus`, `TransformationRecord`).
2. Implemented `backend/preprocessing/cleaner.py` (`MolecularCleaner`) using RDKit's `rdMolStandardize` (`LargestFragmentChooser` and `Uncharger`).
3. Preserved `original_smiles`, `canonical_smiles`, `standardized_smiles`, and computed SHA-256 `structure_hash`.
4. Logged exact removed fragments (e.g. `[Cl-]`) and charge neutralization deltas.
5. Preserved stereochemistry (`@`/`@@` chiral markers and `E`/`Z` geometric isomers), verified that enantiomers produce distinct structure hashes.
6. Handled DataFrame batch processing with duplicate structure detection while preserving all original rows and experimental activity measurements (`IC50`, `units`, `pIC50`).
7. Authored comprehensive test suite in `tests/test_cleaner.py` (10 tests) — all 48 tests across the project passing.

## Next Steps

1. User reviews Plan 2.1 results and scientific explanations.
2. Execute Plan 2.2: Bioactivity Unit Harmonization & pIC50 Recalculation (`backend/preprocessing/activity.py`).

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
