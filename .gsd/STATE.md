---
updated: 2026-11-11T22:55:00+05:30
---

# Project State

## Current Position

**Milestone:** v1.0 — Python Backend & ML Pipeline
**Phase:** 2 - Scientific Preprocessing, Structure Standardization & Activity Validation
**Status:** executing
**Plan:** Plan 2.2 Complete; Plan 2.3 Ready

## Last Action

Completed Plan 2.2:
1. Implemented Plan 2.1 carried-forward test suite improvements (zwitterions, stereochemistry with salt/charge transformations, and full DataFrame failure retention with descriptive error logging).
2. Extended `backend/preprocessing/models.py` with `ActivityValidationStatus`, `ActivityWarningType`, and `ActivityRecordResult`.
3. Implemented `backend/preprocessing/activity.py` (`ActivityHarmonizer`):
   - Molar unit conversions to standard nM (M: $10^9$, mM: $10^6$, uM/µM: $10^3$, nM: $1$, pM: $10^{-3}$, fM: $10^{-6}$).
   - Case/whitespace normalization and strict rejection of unsupported / mass-based units (e.g. mg/ml, %).
   - Censored measurement parsing (`>`, `<`, `>=`, `<=`, `~`) flagged with `INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING` without point pIC50 derivation.
   - Non-positive concentration rejection (`INVALID_NON_POSITIVE_VALUE`).
   - Consistency check comparing reported pIC50 against calculated $\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$ with configurable 0.01 tolerance (~2.3% concentration ratio).
   - Extreme potency boundary warnings ($< 0.01\text{ nM}$ and $> 100,000\text{ nM}$).
   - DataFrame batch harmonization preserving all input rows, original measurements, and duplicate entries without averaging.
   - Comprehensive summary reporting (`get_summary_report`).
4. Authored `tests/test_activity.py` (22 unit tests) testing unit conversions, edge cases, qualifiers, tolerance, extreme potencies, DataFrame batch processing, and empirical verification on the real 5,568-compound EGFR dataset (`data/raw/egfr/EGFR_compounds.csv`).
5. Verified 100% test pass rate (73/73 tests passing across entire project) and raw EGFR CSV immutability via SHA-256 (`58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016`).

## Next Steps

1. User reviews Plan 2.2 results and scientific explanations.
2. Execute Plan 2.3: EGFR Full Dataset Preprocessing & Duplicate Structure Audit.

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
