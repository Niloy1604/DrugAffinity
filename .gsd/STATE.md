---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 1 - Foundation, Target Registry, CSV Storage & Initial FastAPI App
**Status:** executing
**Plan:** Plan 1.3 Complete; Plan 1.4 Ready

## Last Action

Completed Plan 1.3:
1. Implemented storage safeguards: added path traversal prevention and transactional metadata rollback in `backend/storage/csv_adapter.py`.
2. Created `backend/targets/models.py` defining `Target` Pydantic model with strict validation for UniProt accessions, ChEMBL identifiers, and URL-safe target IDs.
3. Implemented `backend/targets/registry.py` (`TargetRegistry`) with pre-registered benchmark human EGFR (`P00533`, `CHEMBL203`).
4. Designed registry for target-agnostic extensibility (`register_target`, `get_target`, `list_targets`, `target_exists`).
5. Authored comprehensive test suite in `tests/test_targets.py` (12 tests covering valid instantiation, normalization, rejection of malformed IDs, lookup, duplicate prevention, and listing) — all 25 project tests passed.

## Next Steps

1. User reviews Plan 1.3 implementation and test output.
2. Execute Plan 1.4: Dataset Ingestion & Validation for TeachOpenCADD T001 EGFR Dataset (`backend/datasets/`).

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
