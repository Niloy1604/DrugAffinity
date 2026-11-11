---
milestone: v1.0
updated: 2026-11-11T22:55:00+05:30
---

# Requirements — Milestone v1.0

## Overview

Traceable requirements derived from `SPEC.md` and `DRUGAFFINITY_PRD.md` for Milestone v1.0 (Python Backend, Cheminformatics, and ML Pipeline).

---

## Functional Requirements

| ID | Requirement | Source | Phase | Status |
|----|-------------|--------|-------|--------|
| **REQ-01** | **Target Registry & Configuration**: Provide target registry initialized with human EGFR (UniProt `P00533`, ChEMBL `CHEMBL203`), designed to be target-agnostic and extensible. | SPEC Goal 1 | 1 | Pending |
| **REQ-02** | **Storage Abstraction**: Implement `BaseStorageAdapter` interface and concrete `CSVStorageAdapter` for dataset, fingerprint, and prediction persistence; architected for future MongoDB plug-in without SQLite/PostgreSQL. | SPEC Goal 6 | 1 | Pending |
| **REQ-03** | **Dataset Ingestion**: Seed/upload TeachOpenCADD T001 EGFR dataset (`EGFR_compounds_ea055ef.csv`), validate columns, compute summary statistics, and store raw files immutably. | SPEC Goal 1 | 1 | Pending |
| **REQ-04** | **Initial FastAPI Application**: Setup FastAPI application entrypoint with health-check endpoint (`/health`), basic API configuration, and initial EGFR target endpoint (`/api/targets`), testable via Swagger UI (`/docs`). | SPEC Goal 1, 6 | 1 | Pending |
| **REQ-05** | **Structure Validation & Canonicalization**: Parse SMILES via RDKit, validate chemical valences, generate canonical SMILES, and reject invalid chemical structures with descriptive error logs. | SPEC Goal 2 | 2 | Pending |
| **REQ-06** | **Salt & Fragment Stripping with Change Logging**: Remove salts and disconnected solvent fragments where appropriate using RDKit; log every structural change while preserving original SMILES alongside standardized structures. | SPEC Goal 2 | 2 | Pending |
| **REQ-07** | **Activity Validation & Record Distinction**: Distinguish raw experimental assay records from unique chemical compounds; validate IC50 units; verify/recalculate pIC50 via $\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$ without silently averaging incompatible measurements. | SPEC Goal 2 | 2 | Pending |
| **REQ-08** | **Morgan Fingerprint Generation**: Generate 2048-bit Morgan fingerprints (radius 2 / ECFP4) via RDKit, maintaining strict link to compound ID, original SMILES, canonical SMILES, and target ID. | SPEC Goal 2 | 3 | Pending |
| **REQ-09** | **User-Selected Reference Similarity Screening**: Compute Tanimoto similarity against a user-chosen reference compound (selected from dataset or custom SMILES; Gefitinib as default example), filter by threshold, and render 2D molecular SVGs. | SPEC Goal 3 | 3 | Pending |
| **REQ-10** | **Scaffold-Aware Data Splitting**: Implement Bemis-Murcko scaffold splitting to partition data strictly into training, validation, and independent test sets, preventing structural analogue leakage. | SPEC Goal 4 | 4 | Pending |
| **REQ-11** | **Random Forest Regression Training**: Train Random Forest baseline on Morgan fingerprint vectors ($X$) against experimental pIC50 ($y$) with cross-validation and hyperparameter logging; avoid evaluation on training data alone. | SPEC Goal 4 | 4 | Pending |
| **REQ-12** | **Model Evaluation & Visualization**: Evaluate models using MAE, RMSE, $R^2$, and Pearson $r$; generate actual vs. predicted and residual distribution plots via Plotly and Matplotlib. | SPEC Goal 4 | 4 | Pending |
| **REQ-13** | **Compound Prediction Service**: Accept single SMILES or batch CSV; output predicted pIC50, estimated IC50 ($\text{nM} = 10^{9 - \text{pIC50}}$), and reference Tanimoto similarity as separate output fields while retaining original SMILES. | SPEC Goal 5 | 5 | Pending |
| **REQ-14** | **Prediction CSV Export**: Export prediction results with compound identifiers, original SMILES, canonical SMILES, predicted affinity, estimated IC50, and similarity scores to structured CSV. | SPEC Goal 5 | 5 | Pending |
| **REQ-15** | **Incremental FastAPI REST APIs**: Incrementally expose and document REST endpoints across datasets, preprocessing, fingerprints, similarity, ML training, evaluation, and predictions with automatic OpenAPI docs (`/docs`). | SPEC Goal 6 | 1-5 | Pending |

---

## Non-Functional Requirements

| ID | Requirement | Category | Phase | Status |
|----|-------------|----------|-------|--------|
| **NFR-01** | **Python Environment Compatibility**: Check Windows environment and install compatible dependencies (RDKit, scikit-learn, pandas, opencv-python, fastapi) inside a dedicated `.venv`. | Runtime | 1 | Pending |
| **NFR-02** | **Scientific Integrity**: Strict separation between structural similarity (Tanimoto), experimental measurement (IC50/pIC50), and computational prediction (predicted pIC50 / estimated IC50). No clinical efficacy claims. | Integrity | All | Pending |
| **NFR-03** | **No Synthetic Data**: Pipeline operates exclusively on genuine chemical datasets and real experimental measurements; no mock random values. | Integrity | All | Pending |
| **NFR-04** | **Decoupled Architecture**: Cheminformatics and ML pipeline logic must have zero direct dependency on storage mechanism or API presentation layers. | Architecture | All | Pending |
| **NFR-05** | **Computer Vision Readiness**: OpenCV (`cv2`) package installed and verified in Python environment for future visual assays, without substituting RDKit for chemical operations. | Extensibility | 1 | Pending |
| **NFR-06** | **Beginner-Friendly Verification**: Every plan provides explicit files, dependencies, steps, test scripts, expected outputs, and execution instructions. | Usability | All | Pending |

---

## Constraints

| ID | Constraint | Source | Impact |
|----|------------|--------|--------|
| **CON-01** | No frontend in v1.0 (React/TypeScript deferred) | User Decision | UI interactions restricted to FastAPI `/docs` and API tests. |
| **CON-02** | No SQLite / PostgreSQL (CSV now, MongoDB future) | User Decision | Database dependencies excluded; storage handled via CSV adapter. |
| **CON-03** | No fake or incomplete MongoDB adapter in v1.0 | User Decision | Only abstract interface defined; concrete MongoDB implementation deferred. |
| **CON-04** | Preserve raw data immutability | Scientific Standard | Raw files in `data/raw/` are read-only; processed data written to `data/processed/`. |
| **CON-05** | No SMILES reconstruction from fingerprints | Scientific Standard | Original and canonical SMILES must be retained alongside fingerprint vectors. |

---

## Traceability Matrix

| Requirement | Milestone Phase | Target Test Suite | Status |
|-------------|-----------------|-------------------|--------|
| REQ-01 | Phase 1 | `tests/test_targets.py` | Pending |
| REQ-02 | Phase 1 | `tests/test_storage.py` | Pending |
| REQ-03 | Phase 1 | `tests/test_datasets.py` | Pending |
| REQ-04 | Phase 1 | `tests/test_api_base.py` | Pending |
| REQ-05 | Phase 2 | `tests/test_cheminformatics.py` | Pending |
| REQ-06 | Phase 2 | `tests/test_preprocessing.py` | Pending |
| REQ-07 | Phase 2 | `tests/test_activity.py` | Pending |
| REQ-08 | Phase 3 | `tests/test_fingerprints.py` | Pending |
| REQ-09 | Phase 3 | `tests/test_similarity.py` | Pending |
| REQ-10 | Phase 4 | `tests/test_scaffold.py` | Pending |
| REQ-11 | Phase 4 | `tests/test_ml_pipeline.py` | Pending |
| REQ-12 | Phase 4 | `tests/test_evaluation.py` | Pending |
| REQ-13 | Phase 5 | `tests/test_prediction.py` | Pending |
| REQ-14 | Phase 5 | `tests/test_prediction.py` | Pending |
| REQ-15 | Phase 1-5 | `tests/test_api.py` | Pending |
