---
milestone: v1.0
updated: 2026-11-11T22:50:00+05:30
---

# Requirements — Milestone v1.0

## Overview

Traceable requirements derived from `SPEC.md` and `DRUGAFFINITY_PRD.md` for Milestone v1.0 (Python Backend, Cheminformatics, and ML Pipeline).

---

## Functional Requirements

| ID | Requirement | Source | Phase | Status |
|----|-------------|--------|-------|--------|
| **REQ-01** | **Target Registry**: Provide target configuration and management with human EGFR (UniProt `P00533`, ChEMBL `CHEMBL203`) as initial target, extensible to other targets. | SPEC Goal 1 | 1 | Pending |
| **REQ-02** | **Storage Abstraction**: Implement `BaseStorageAdapter` interface and `CSVStorageAdapter` for dataset, fingerprint, and prediction persistence; architected for future MongoDB plug-in. | SPEC Goal 6 | 1 | Pending |
| **REQ-03** | **Dataset Ingestion & Exploration**: Seed/upload TeachOpenCADD T001 EGFR dataset (`EGFR_compounds_ea055ef.csv`), validate columns, compute summary statistics, and detect missing values/duplicates. | SPEC Goal 1 | 1 | Pending |
| **REQ-04** | **Structure Validation & Canonicalization**: Parse SMILES via RDKit, validate chemical valences, generate canonical SMILES, and reject invalid chemical structures with descriptive error logs. | SPEC Goal 2 | 2 | Pending |
| **REQ-05** | **Salt & Fragment Stripping**: Remove salts and disconnected solvent fragments where appropriate using RDKit; log structural changes while preserving original SMILES alongside standardized structures. | SPEC Goal 2 | 2 | Pending |
| **REQ-06** | **Activity Validation**: Validate IC50 values and units; verify and recompute pIC50 via $\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$ without silently averaging incompatible assay values. | SPEC Goal 2 | 2 | Pending |
| **REQ-07** | **Morgan Fingerprint Generation**: Generate 2048-bit Morgan fingerprints (radius 2 / ECFP4) via RDKit, maintaining strict link to compound ID, original SMILES, canonical SMILES, and target ID. | SPEC Goal 2 | 3 | Pending |
| **REQ-08** | **Tanimoto Similarity Screening**: Compute Tanimoto structural similarity against a chosen reference compound (e.g., Gefitinib), rank candidates, filter by similarity threshold, and render 2D molecular SVGs. | SPEC Goal 3 | 3 | Pending |
| **REQ-09** | **Scaffold-Aware Data Splitting**: Implement Bemis-Murcko scaffold splitting to partition train, validation, and test sets, preventing structural analogue leakage. | SPEC Goal 4 | 4 | Pending |
| **REQ-10** | **Random Forest Regression Training**: Train Random Forest baseline on Morgan fingerprint vectors ($X$) against experimental pIC50 ($y$) with cross-validation and hyperparameter logging. | SPEC Goal 4 | 4 | Pending |
| **REQ-11** | **Model Evaluation & Visualization**: Evaluate models using MAE, RMSE, $R^2$, and Pearson $r$; generate actual vs. predicted and residual distribution plots via Plotly and Matplotlib. | SPEC Goal 4 | 4 | Pending |
| **REQ-12** | **Compound Prediction Service**: Accept single SMILES or batch CSV; output predicted pIC50, estimated IC50 ($\text{nM} = 10^{9 - \text{pIC50}}$), reference Tanimoto score, and ranked order. | SPEC Goal 5 | 5 | Pending |
| **REQ-13** | **Prediction CSV Export**: Export prediction results with compound identifiers, SMILES, predicted affinity, estimated IC50, and similarity scores to structured CSV. | SPEC Goal 5 | 5 | Pending |
| **REQ-14** | **FastAPI REST API**: Expose modular endpoints for targets, datasets, cleaning, fingerprints, similarity, ML training, evaluation, and predictions with OpenAPI docs (`/docs`). | SPEC Goal 6 | 5 | Pending |

---

## Non-Functional Requirements

| ID | Requirement | Category | Phase | Status |
|----|-------------|----------|-------|--------|
| **NFR-01** | **Python 3.13 Environment**: Full compatibility with Python 3.13 on 64-bit Windows, running in a clean virtual environment (`.venv`). | Runtime | 1 | Pending |
| **NFR-02** | **Scientific Integrity**: Strict separation between structural similarity (Tanimoto), experimental measurement (IC50/pIC50), and computational prediction (predicted pIC50 / estimated IC50). No clinical efficacy claims. | Integrity | All | Pending |
| **NFR-03** | **No Synthetic Data**: Pipeline must operate exclusively on genuine chemical datasets and real experimental measurements; no mock random values. | Integrity | All | Pending |
| **NFR-04** | **Decoupled Architecture**: Cheminformatics and ML pipeline logic must have zero direct dependency on storage mechanism or API presentation layers. | Architecture | All | Pending |
| **NFR-05** | **Computer Vision Readiness**: OpenCV (`cv2`) package installed and verified in Python environment for future visual assays, without substituting RDKit for chemical operations. | Extensibility | 1 | Pending |

---

## Constraints

| ID | Constraint | Source | Impact |
|----|------------|--------|--------|
| **CON-01** | No frontend in v1.0 (React/TypeScript deferred) | User Decision | UI interactions restricted to FastAPI `/docs` and API tests. |
| **CON-02** | No SQLite / PostgreSQL (CSV now, MongoDB future) | User Decision | Database dependencies excluded; storage handled via CSV adapter. |
| **CON-03** | No fake or incomplete MongoDB adapter in v1.0 | User Decision | Only abstract interface defined; concrete MongoDB implementation deferred. |
| **CON-04** | Preserve raw data immutability | Scientific Standard | Raw files in `data/raw/` are read-only; processed data written to `data/processed/`. |

---

## Traceability Matrix

| Requirement | Milestone Phase | Target Test Suite | Status |
|-------------|-----------------|-------------------|--------|
| REQ-01 | Phase 1 | `tests/test_targets.py` | Pending |
| REQ-02 | Phase 1 | `tests/test_storage.py` | Pending |
| REQ-03 | Phase 1 | `tests/test_datasets.py` | Pending |
| REQ-04 | Phase 2 | `tests/test_cheminformatics.py` | Pending |
| REQ-05 | Phase 2 | `tests/test_preprocessing.py` | Pending |
| REQ-06 | Phase 2 | `tests/test_activity.py` | Pending |
| REQ-07 | Phase 3 | `tests/test_fingerprints.py` | Pending |
| REQ-08 | Phase 3 | `tests/test_similarity.py` | Pending |
| REQ-09 | Phase 4 | `tests/test_scaffold.py` | Pending |
| REQ-10 | Phase 4 | `tests/test_ml_pipeline.py` | Pending |
| REQ-11 | Phase 4 | `tests/test_evaluation.py` | Pending |
| REQ-12 | Phase 5 | `tests/test_prediction.py` | Pending |
| REQ-13 | Phase 5 | `tests/test_prediction.py` | Pending |
| REQ-14 | Phase 5 | `tests/test_api.py` | Pending |
