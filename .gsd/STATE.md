---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 1 - Foundation, Target Registry, CSV Storage & Initial FastAPI App
**Status:** executing
**Plan:** Plan 1.2 Complete; Plan 1.3 Ready

## Last Action

Completed Plan 1.2:
1. Created `backend/storage/base.py` defining `BaseStorageAdapter` abstract interface.
2. Implemented `backend/storage/csv_adapter.py` (`CSVStorageAdapter`) using Pandas with atomic writes via temporary files.
3. Enforced raw experimental dataset immutability (`FileExistsError` on any attempt to overwrite existing raw data).
4. Added `pytest.ini` for automatic `PYTHONPATH` resolution.
5. Created comprehensive test suite in `tests/test_storage.py` (11 tests covering saving, loading, immutability, missing files, atomic writes, and metadata persistence) — all 11 passed.

## Next Steps

1. User reviews Plan 1.2 implementation and test output.
2. Execute Plan 1.3: Target Registry Module (`backend/targets/`) & Target Schemas.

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
