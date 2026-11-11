---
updated: 2026-11-12T02:35:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 3 - Molecular Fingerprinting & User-Selected Reference Similarity Screening
**Status:** awaiting_review
**Plan:** Plan 3.2 Complete (Reference Compound Selection & Tanimoto Similarity Screening Engine); Awaiting approval before Plan 3.3

## Last Action

Completed Plan 3.2 (Reference Compound Selection & Tanimoto Similarity Screening Engine):
1. Created `backend/cheminformatics/similarity.py` (`SimilarityScreeningService`):
   - Chemical validation and standardized representation of user-provided reference molecules via `MolecularCleaner`.
   - Fingerprint configuration compatibility validation against stored metadata before screening.
   - High-throughput bulk Tanimoto similarity computation using RDKit's C++ `DataStructs.BulkTanimotoSimilarity`.
   - In-memory caching delivering ~7.9 ms execution for Top-50 candidate retrieval across 5,531 structures.
   - Deterministic ranking order sorted descending by similarity score, with lexicographical `structure_hash` tie-breaking.
   - Population score distribution calculations (min, max, mean, median, 25th, 75th percentiles, exact matches found).
   - Exact match detection (score 1.0, `is_exact_match: True`), with optional exclusion (`exclude_exact_matches: True`).
   - Integration with `record_map`: each ranked structure provides associated un-averaged experimental assay records.
   - Enforced scientific disclaimers separating structural resemblance from biological binding affinity/potency.
2. Added Pydantic domain models in `backend/cheminformatics/models.py`:
   - `ReferenceCompoundInput`, `StandardizedReferenceCompound`, `SimilaritySearchConfig`, `SimilarityRecordDetail`, `RankedStructureResult`, `SimilarityDistributionSummary`, `SimilarityScreeningResponse`.
   - Error models: `ReferenceMoleculeValidationError`, `IncompatibleFingerprintConfigError`.
3. Created comprehensive test suite `tests/test_similarity.py` (22/22 tests passing):
   - Reference validation (valid SMILES, salts stripped, empty rejection, syntax errors, valences, stereochemistry).
   - Fingerprint configuration compatibility checks.
   - Tanimoto math and deterministic tie-breaking.
   - Real EGFR dataset screening with Gefitinib (exact match detection, monotonic scores, top-k, min_similarity, exclude exact, record-level resolution, caching).
   - Dataset artifact immutability.
4. Full project test suite: 150/150 passing (0 failures).
5. Verified complete raw, standardized, and fingerprint artifact immutability.

## Next Steps

1. User reviews Plan 3.2 implementation report.
2. Await user authorization before beginning Plan 3.3 (2D Molecular Structure Depiction Rendering via RDKit in `backend/cheminformatics/visualization.py`).

## Next Steps

1. User reviews Plan 3.1 implementation report.
2. Await user authorization before beginning Plan 3.2 (Reference Compound Selection & Tanimoto Similarity Screening Engine).

## Active Decisions

| Decision | Choice | Made | Affects |
|----------|--------|------|---------|
| Primary Language & Runtime | Python on Windows (verified compatibility in `.venv`) | 2026-11-11 | All phases |
| API Layer Setup | FastAPI initialized in Phase 1 (`/health`, `/api/targets`) | 2026-11-11 | Phase 1 & all phases |
| Storage Technology | `CSVStorageAdapter` via Pandas (MongoDB planned future) | 2026-11-11 | Storage layer, Phase 1-5 |
| SQL Exclusion | No SQLite / PostgreSQL | 2026-11-11 | Storage architecture |
| Cheminformatics Engine | RDKit for chemical graphs, SMILES, fingerprints | 2026-11-11 | Phase 2, 3, 4, 5 |
| Fingerprint Algorithm | Morgan (ECFP4), radius 2, 2048 bits, chirality preserved via rdFingerprintGenerator | 2026-11-12 | Phase 3, 4, 5 |
| Fingerprint Storage Format | Base64-encoded binary text (344 ASCII chars) + on-bits list | 2026-11-12 | Phase 3, 4, 5 |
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
