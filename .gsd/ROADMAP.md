---
milestone: v1.0
version: 1.0.0
updated: 2026-11-11T22:50:00+05:30
---

# Roadmap — Milestone v1.0: Python Backend & ML Pipeline

> **Current Phase:** Phase 1 - Foundation, Target Registry & CSV Storage
> **Status:** ⬜ Not Started

---

## Must-Haves (from SPEC)

- [ ] Target-agnostic registry with human EGFR as initial target.
- [ ] Ingestion and storage of TeachOpenCADD T001 EGFR dataset using `CSVStorageAdapter`.
- [ ] RDKit chemical validation, salt stripping with change logging, and canonical SMILES generation.
- [ ] Activity validation and pIC50 consistency check ($\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$).
- [ ] 2048-bit Morgan fingerprint generation linked to compound IDs and canonical SMILES.
- [ ] Tanimoto structural similarity screening against a reference compound.
- [ ] Random Forest baseline regression with scaffold-aware splitting.
- [ ] Evaluation suite (MAE, RMSE, $R^2$, Pearson $r$, Plotly/Matplotlib plots).
- [ ] Compound prediction engine (single SMILES or batch CSV) with estimated IC50 (nM), reference similarity, and CSV export.
- [ ] FastAPI REST endpoints with interactive Swagger UI (`/docs`).

---

## Phases

### Phase 1: Foundation, Target Registry & CSV Storage
**Status:** ⬜ Not Started
**Objective:** Set up Python virtual environment (`.venv`) with verified dependencies (RDKit, scikit-learn, Pandas, OpenCV, FastAPI, etc.), establish target configuration registry with EGFR default, define `BaseStorageAdapter` interface, implement `CSVStorageAdapter`, and ingest the TeachOpenCADD T001 EGFR dataset.
**Requirements:** REQ-01, REQ-02, REQ-03, NFR-01, NFR-05, CON-02, CON-03, CON-04

**Plans:**
- [ ] Plan 1.1: Python Environment Setup & Dependency Verification (Python 3.13, RDKit, OpenCV, FastAPI, Scikit-learn)
- [ ] Plan 1.2: Target Registry Module (`backend/targets/`) & Target Schemas
- [ ] Plan 1.3: Storage Abstraction Layer (`BaseStorageAdapter`) & `CSVStorageAdapter` (`backend/storage/`)
- [ ] Plan 1.4: Dataset Ingestion & Validation for TeachOpenCADD T001 EGFR dataset (`backend/datasets/`)

---

### Phase 2: Data Cleaning, Structure Standardization & Activity Validation
**Status:** ⬜ Not Started
**Objective:** Build scientific preprocessing pipeline using RDKit to parse SMILES, strip salts/fragments while preserving original SMILES and logging changes, generate canonical SMILES, validate experimental IC50 values and units, and recompute/verify pIC50 without silent data corruption.
**Depends on:** Phase 1
**Requirements:** REQ-04, REQ-05, REQ-06, NFR-02, NFR-03

**Plans:**
- [ ] Plan 2.1: Dataset Exploration & Missing/Duplicate Value Profiling
- [ ] Plan 2.2: RDKit Structure Validation, Salt Stripping & Canonical SMILES Generation (`backend/preprocessing/cleaner.py`)
- [ ] Plan 2.3: Bioactivity Unit Harmonization & pIC50 Validation (`backend/preprocessing/activity.py`)

---

### Phase 3: Molecular Fingerprinting & Tanimoto Similarity Screening
**Status:** ⬜ Not Started
**Objective:** Generate 2048-bit Morgan fingerprints (radius 2 / ECFP4) via RDKit linked to compound IDs and canonical SMILES, implement Tanimoto similarity screening against reference compounds (e.g. Gefitinib), provide threshold filtering, and render 2D molecular structure depictions.
**Depends on:** Phase 2
**Requirements:** REQ-07, REQ-08, NFR-02

**Plans:**
- [ ] Plan 3.1: Morgan Fingerprint Generator (2048-bit ECFP4) & Vector Storage (`backend/cheminformatics/fingerprints.py`)
- [ ] Plan 3.2: Tanimoto Similarity Screening & Ranking Engine (`backend/cheminformatics/similarity.py`)
- [ ] Plan 3.3: 2D Molecular Structure Depiction Rendering via RDKit (`backend/cheminformatics/visualization.py`)

---

### Phase 4: Machine Learning Bioactivity Pipeline & Evaluation
**Status:** ⬜ Not Started
**Objective:** Prepare numerical feature matrix ($X$) from Morgan fingerprints and target vector ($y$) from experimental pIC50, implement Bemis-Murcko scaffold splitting to prevent analog leakage, train Random Forest Regressor baseline, calculate regression metrics (MAE, RMSE, $R^2$), and generate visualization figures using Plotly and Matplotlib.
**Depends on:** Phase 3
**Requirements:** REQ-09, REQ-10, REQ-11, NFR-02, NFR-04

**Plans:**
- [ ] Plan 4.1: Feature Matrix Preparation & Bemis-Murcko Scaffold Splitting (`backend/ml/dataset_prep.py`)
- [ ] Plan 4.2: Random Forest Model Training, Cross-Validation & Artifact Serialization (`backend/ml/training.py`)
- [ ] Plan 4.3: Model Evaluation Suite & Diagnostic Plots (Plotly/Matplotlib) (`backend/ml/evaluation.py`, `backend/ml/plots.py`)

---

### Phase 5: Prediction Service, CSV Export & FastAPI Application
**Status:** ⬜ Not Started
**Objective:** Construct compound prediction engine for single SMILES and candidate CSV libraries (outputting predicted pIC50, estimated IC50 in nM, and reference similarity), implement CSV export, expose modular REST APIs across all pipeline stages with automatic OpenAPI docs (`/docs`), and verify the complete workflow with automated tests.
**Depends on:** Phase 4
**Requirements:** REQ-12, REQ-13, REQ-14, NFR-02, NFR-04, CON-01

**Plans:**
- [ ] Plan 5.1: Compound Prediction Service & Candidate Ranker (`backend/prediction/`)
- [ ] Plan 5.2: Prediction CSV Export & Formatting (`backend/prediction/export.py`)
- [ ] Plan 5.3: FastAPI REST API Application & Endpoints (`backend/api/`)
- [ ] Plan 5.4: End-to-End Integration Verification & Test Suite (`tests/`)

---

## Progress Summary

| Phase | Status | Plans | Complete |
|-------|--------|-------|----------|
| 1: Foundation, Target Registry & CSV Storage | ⬜ | 0/4 | — |
| 2: Data Cleaning, Standardization & Activity | ⬜ | 0/3 | — |
| 3: Fingerprinting & Tanimoto Similarity | ⬜ | 0/3 | — |
| 4: Machine Learning Pipeline & Evaluation | ⬜ | 0/3 | — |
| 5: Prediction Service, CSV Export & REST API | ⬜ | 0/4 | — |

---

## Timeline

| Phase | Started | Completed | Duration |
|-------|---------|-----------|----------|
| 1 | — | — | — |
| 2 | — | — | — |
| 3 | — | — | — |
| 4 | — | — | — |
| 5 | — | — | — |
