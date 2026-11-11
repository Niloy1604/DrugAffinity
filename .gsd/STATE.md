---
updated: 2026-11-12T01:30:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 2 - Scientific Preprocessing, Structure Standardization & Activity Validation (Complete)
**Status:** awaiting_review
**Plan:** Plan 2.4 Complete; Phase 2 Fully Finished; Ready for Phase 3 Authorization

## Last Action

Completed Plan 2.4 (Dataset Preprocessing API Endpoints & Preprocessing Report):
1. Created Pydantic response models in `backend/api/schemas/preprocessing.py`:
   - `PreprocessingStatusResponse`: target_id, dataset_identifier, source_dataset, processing_status, record counts (input, processed, model-ready, excluded, warning), unique standardized structures, duplicate groups, last execution timestamp, and artifact availability.
   - `PreprocessingReportResponse`: Provenance, mathematical dataset reconciliation, stereochemistry audit, duplicate structure audit with variance screening tiers, and 7-point bioactivity distributions.
2. Created `backend/preprocessing/service.py` (`PreprocessingService`):
   - Target-independent artifact resolution decoupled from hardcoded paths.
   - Dynamic extraction of actual verified statistics from stored JSON report and CSV dataset.
3. Created `backend/api/routers/preprocessing.py`:
   - `GET /api/preprocessing/status` (and `GET /api/preprocessing/{target_id}/status`, default `egfr`).
   - `GET /api/preprocessing/report` (and `GET /api/preprocessing/{target_id}/report`, default `egfr`).
   - Registered under `/api` prefix in `backend/main.py`.
4. Authored comprehensive integration test suite `tests/test_api_preprocessing.py`:
   - 19/19 tests passing covering success, query and path routing, record counts, stereochemistry, duplicate variance, missing reports (404), missing datasets (404), malformed reports (500), complete report field serialization coverage, path-leak prevention, and zero dataset mutation.
5. Full project regression test suite: 101/101 tests passing with 0 failures (74 passed sandboxed, 101 passed with TestClient).
6. Hardened error responses: HTTP 404/500 responses sanitized to eliminate all internal paths, stack traces, and raw parser exceptions; server-side diagnostics preserved in logs.
7. Corrected stereochemistry terminology: `records_with_defined_double_bond_stereochemistry: 896` (compound records with defined $E/Z$ double bonds, distinct from 1,014 total individual stereogenic double bonds); legacy alias `records_with_defined_geometric_stereocenters: 896` preserved.
8. Verified complete raw and processed file immutability:
   - Raw CSV SHA-256: `58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016` (strictly unchanged).
9. Updated platform documentation in `README.md`.

## Next Steps

1. User reviews Plan 2.4 implementation report and Swagger UI verification.
2. Await user authorization before beginning Phase 3 (Molecular Fingerprinting & User-Selected Reference Similarity Screening).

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
