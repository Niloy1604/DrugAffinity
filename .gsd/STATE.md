---
updated: 2026-11-12T02:00:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 3 - Molecular Fingerprinting & User-Selected Reference Similarity Screening
**Status:** awaiting_review
**Plan:** Plan 3.1 Complete (Morgan Fingerprint Generator & Vector Storage); Awaiting approval before Plan 3.2

## Last Action

Completed Plan 3.1 (Molecular Fingerprint Generation Engine & Vector Storage):
1. Created `backend/cheminformatics/__init__.py`.
2. Created Pydantic models in `backend/cheminformatics/models.py`:
   - `FingerprintConfig`: algorithm="Morgan", sub_type="ECFP4", radius=2, n_bits=2048, include_chirality=True, toolkit="RDKit".
   - `FingerprintResult`: structure_hash, standardized_smiles, bit_count_on, on_bits, fp_bytes_b64, associated_chembl_ids, replicate_count, status, error_message.
   - `RecordStructureMapping`: record_uid, source_record_id, source_row_index, molecule_chembl_id, standardized_structure_hash, original_IC50, original_units, measurement_relation, original_pIC50, IC50_nM, calculated_pIC50, pipeline_status, is_model_ready, duplicate_group_id.
   - `FingerprintDatasetSummary`: dataset_identifier, algorithm, sub_type, radius, n_bits, include_chirality, total_input_records, unique_structures_fingerprinted, failed_structures, storage_format, storage_path, generation_timestamp.
3. Created `backend/cheminformatics/fingerprints.py`:
   - `BaseFingerprintGenerator`: Abstract base class with `generate_bitvect`, `to_on_bits`, `to_base64`, `from_base64`, `to_numpy`, `from_numpy`.
   - `MorganFingerprintGenerator`: Implemented using modern `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True, useBondTypes=True, includeRingMembership=True)`, producing chirality-sensitive ECFP4 fingerprints with zero deprecation warnings.
   - `FingerprintService`: Deduplicates 5,568 processed EGFR records down to 5,531 unique parent structures, maps duplicate records to compound IDs, generates fingerprints, and saves artifacts via `CSVStorageAdapter` atomically.
   - Vector reconstruction APIs: `get_bitvect_by_hash`, `get_bitvect_map`, and `get_numpy_matrix`.
   - Deterministic record provenance: `build_record_structure_mapping`, `save_record_structure_mapping`, `load_record_structure_mapping`, and `resolve_standardized_record`.
4. Generated full EGFR fingerprint dataset and companion mapping artifact:
   - Input records processed: 5,568.
   - Unique parent structures fingerprinted: 5,531 (0 failures).
   - Artifacts generated:
     - `data/fingerprints/egfr/EGFR_compounds_fingerprints.csv` (SHA-256: `7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702`)
     - `data/fingerprints/egfr/EGFR_compounds_fingerprints.meta.json` (SHA-256: `aecceb576efa15611e205bac95ea06cc1266b8a0fbc231fd4f0367ac7eddcfcf`)
     - `data/fingerprints/egfr/EGFR_compounds_record_map.csv` (SHA-256: `3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402`)
     - `data/fingerprints/egfr/EGFR_compounds_record_map.meta.json` (SHA-256: `1efaa6982a4c63be8790521edabb50832da9f4db62afcaf3e8928b60d32b17df`)
5. Comprehensive unit and integration test suite:
   - Added `tests/test_fingerprints.py` (26/26 tests passing).
   - Total project test suite: 128 passed (0 failed).
6. Strict dataset immutability verified:
   - Raw EGFR CSV SHA-256: `58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016` (strictly unchanged).
   - Processed EGFR CSV SHA-256: `e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792` (strictly unchanged).
   - Processed EGFR Report JSON SHA-256: `1bbf1fd31f521f85ab7516ef8af5d4cad18de67b0fad8291e2aa36cb01c5c364` (strictly unchanged).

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
