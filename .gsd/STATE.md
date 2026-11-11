---
updated: 2026-11-12T04:25:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** Phase 3 — Molecular Fingerprinting & User-Selected Reference Similarity Screening
**Status:** ✅ Phase 3 Complete (Awaiting User Review to proceed to Phase 4)
**Plan:** Plan 3.4 Completed (Cheminformatics & Similarity REST Endpoints)

## Last Action

Completed and verified Plan 3.4 implementation:
1. Created `backend/cheminformatics/constants.py` defining `TARGET_ARTIFACT_INTEGRITY_MANIFEST` and `get_target_expected_hashes()` for empirical runtime hash verification.
2. Updated `backend/cheminformatics/similarity.py`: exact-match semantics evaluated exclusively by canonical standardized structure hash equality; decoupled from Tanimoto similarity; `exclude_exact_matches` filters exact structural matches while retaining fingerprint-equivalent isomers.
3. Created `backend/api/schemas/similarity.py`: defined Pydantic schemas for screening requests/responses, depictions, problem details (RFC 7807), and library status.
4. Created `backend/api/routers/similarity.py`: implemented endpoints `/screen`, `/screen/{target_id}`, `/depict`, `/status`, `/{target_id}/status`, and `/default-reference`. Path parameter is authoritative with conflict detection; depiction resource limits decoupled from ranking; thread-safe singleton initialization with `threading.Lock()`.
5. Created `tests/test_api_similarity.py`: implemented 22 test functions (27 collected test items) verifying full endpoint functionality, RFC 7807 problem details, concurrent thread safety, un-averaged replicate records, and disk artifact immutability.
6. Full regression test suite passed: 223/223 passed with 0 failures across all 12 test modules.
7. Verified all 7 core dataset and fingerprint artifacts retain 100% bitwise SHA-256 integrity.

## Next Steps

1. Present Plan 3.4 completion report to user.
2. Await user review and approval before proceeding to Phase 4 (Machine Learning Bioactivity Pipeline & Generalization Evaluation).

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
| Reference Compound Selection | User-chosen from dataset or custom SMILES (Gefitinib default example) | 2026-11-11 | Phase 3 |
| Exact-Match Semantics | Strictly structure hash equality; independent of Tanimoto score | 2026-11-12 | Phase 3, 4, 5 |
| Depiction Decoupling | `max_depictions` (capped at 100) decoupled from `top_k` (up to 1000) | 2026-11-12 | Phase 3, 5 |
| Baseline ML Model & Split | Random Forest Regressor with Bemis-Murcko scaffold train/val/test split | 2026-11-11 | Phase 4 |
| Target & Dataset Scope | Human EGFR + TeachOpenCADD T001 dataset | 2026-11-11 | Phase 1-5 |

## Blockers

None.

## Concerns

None. Phase 3 is fully validated and self-contained.
