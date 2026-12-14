---
milestone: v1.0
version: 1.0.0
updated: 2026-12-14T15:22:00+05:30
---

# Roadmap — Milestone v1.0: Python Backend & ML Pipeline

> **Current Phase:** Phase 5 - Compound Prediction Engine, CSV Export & Complete REST API Suite
> **Status:** 📋 Planned (Plans 5.1–5.4 Awaiting User Approval)

---

## Must-Haves (from SPEC)

- [x] Python virtual environment (`.venv`) on Windows with verified RDKit, scikit-learn, OpenCV, and FastAPI compatibility.
- [x] Initial FastAPI application entrypoint with `/health` and `/api/targets` endpoints testable via Swagger UI (`/docs`).
- [x] Target-agnostic registry initialized with human EGFR (`P00533`, `CHEMBL203`).
- [x] Abstract `BaseStorageAdapter` interface with concrete `CSVStorageAdapter` for dataset and artifact persistence (MongoDB-ready design).
- [x] Ingestion and validation of TeachOpenCADD T001 EGFR dataset into `data/raw/egfr/`.
- [x] Data cleaning pipeline distinguishing assay records from unique compounds, stripping salts with change logging, and generating canonical SMILES while preserving original SMILES.
- [x] Bioactivity validation checking $\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$ without silent averaging of incompatible measurements.
- [x] 2048-bit Morgan fingerprint generation (ECFP4) linked to compound identifiers and canonical SMILES.
- [x] Tanimoto structural similarity screening against a user-selected reference compound (from dataset or custom SMILES; Gefitinib as default example).
- [x] Scaffold-aware train/validation/test splitting (Bemis-Murcko) preventing analog leakage.
- [x] Baseline Random Forest regression with cross-validation and evaluation on independent test set (MAE, RMSE, $R^2$, Pearson $r$, Plotly/Matplotlib plots).
- [ ] Compound prediction engine outputting distinct fields for predicted pIC50, estimated IC50 (nM), and reference similarity while retaining original SMILES.
- [ ] Prediction CSV export.

---

## Phases

### Phase 1: Foundation, Target Registry, CSV Storage & Initial FastAPI App
**Status:** ✅ Complete
**Objective:** Verify Windows Python environment, establish virtual environment (`.venv`) with verified RDKit/OpenCV/FastAPI compatibility, implement target registry (EGFR), define storage abstraction with `CSVStorageAdapter`, ingest the TeachOpenCADD T001 EGFR dataset, and initialize the FastAPI application with `/health` and `/api/targets` endpoints.
**Requirements:** REQ-01, REQ-02, REQ-03, REQ-04, NFR-01, NFR-05, NFR-06, CON-02, CON-03, CON-04

**Plans:**
- [x] Plan 1.1: Python Environment Verification & Dependency Setup (`.venv`, RDKit, OpenCV, Scikit-learn, FastAPI)
- [x] Plan 1.2: Storage Abstraction Layer (`BaseStorageAdapter` & `CSVStorageAdapter`)
- [x] Plan 1.3: Target Registry Module (`backend/targets/`) & Initial Target Schemas
- [x] Plan 1.4: Dataset Ingestion & Validation for TeachOpenCADD T001 EGFR Dataset (`backend/datasets/`)
- [x] Plan 1.5: Initial FastAPI Application Setup (`backend/main.py`), Health-Check & Target Endpoints

---

### Phase 2: Scientific Preprocessing, Structure Standardization & Activity Validation
**Status:** ✅ Complete
**Objective:** Construct cheminformatics preprocessing pipeline with RDKit: distinguish experimental assay records from unique compounds, validate chemical structures, strip salts/solvents with detailed transformation logging, generate canonical SMILES while retaining original SMILES, and validate/recalculate pIC50 without silent averaging.
**Depends on:** Phase 1
**Requirements:** REQ-05, REQ-06, REQ-07, NFR-02, NFR-03, NFR-06

**Plans:**
- [x] Plan 2.1: RDKit Molecular Cleaner & Standardization Engine (`backend/preprocessing/cleaner.py`)
- [x] Plan 2.2: Bioactivity Unit Harmonization & pIC50 Recalculation (`backend/preprocessing/activity.py`)
- [x] Plan 2.3: EGFR Full Dataset Preprocessing & Duplicate Structure Audit
- [x] Plan 2.4: Dataset Preprocessing API Endpoints & Preprocessing Report

---

### Phase 3: Molecular Fingerprinting & User-Selected Reference Similarity Screening
**Status:** ✅ Complete
**Objective:** Compute 2048-bit Morgan fingerprints (radius 2 / ECFP4) via RDKit linked to compound IDs and canonical SMILES, implement Tanimoto similarity screening against a user-selected reference compound (chosen from the dataset or supplied via custom SMILES; Gefitinib as default example), and render 2D molecular structure depictions.
**Depends on:** Phase 2
**Requirements:** REQ-08, REQ-09, NFR-02, NFR-06, CON-05

**Plans:**
- [x] Plan 3.1: Morgan Fingerprint Generator (2048-bit ECFP4) & Vector Storage (`backend/cheminformatics/fingerprints.py`)
- [x] Plan 3.2: Reference Compound Selection & Tanimoto Similarity Screening Engine (`backend/cheminformatics/similarity.py`)
- [x] Plan 3.3: 2D Molecular Structure Depiction Rendering via RDKit (`backend/cheminformatics/visualization.py`)
- [x] Plan 3.4: Cheminformatics & Similarity REST Endpoints

---

### Phase 4: Machine Learning Bioactivity Pipeline & Generalization Evaluation
**Status:** ✅ Complete
**Objective:** Prepare feature matrix ($X$) from Morgan fingerprints and target vector ($y$) from experimental pIC50, enforce strict train/validation/test separation via Bemis-Murcko scaffold splitting to prevent analog leakage, train regression model hierarchy (Dummy, Ridge, Random Forest, Extra Trees, HistGradientBoosting) with scaffold-grouped cross-validation, evaluate generalization gap on independent scaffold test set (weighted MAE, RMSE, $R^2$, MedAE, Pearson, Spearman), analyze explainability and applicability domain, serialize the lead model artifact, and expose prediction endpoints.
**Depends on:** Phase 3
**Requirements:** REQ-10, REQ-11, REQ-12, NFR-02, NFR-04, NFR-06

**Plans:**
- [x] Plan 4.1: Anaconda & Jupyter Integration, Environment Setup & EDA (`notebooks/phase4/01_eda_and_activity_distributions.ipynb`) — ✅ Complete
- [x] Plan 4.2: ML Dataset Construction, Sample Weighting & Bemis–Murcko Scaffold Splitting (`backend/ml/dataset.py`, `backend/ml/scaffold.py`) — ✅ Complete
- [x] Plan 4.3: Model Training Framework, Baseline Progression & Scaffold-Aware Cross-Validation (`backend/ml/models.py`, `backend/ml/training.py`) — 🎯 **CLOSED & APPROVED** (Commit `a56732e`)
- [x] Plan 4.4: Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain (`.gsd/PLAN-4.4.md`) — ✅ **COMPLETE & ARCHIVED** (Training `49b057fe...`, Eval `MAE_w=0.6793`, Archival `cedcf36`)
- [x] Plan 4.5: Model Serialization, Inference Service & FastAPI Prediction Endpoints (`.gsd/PLAN-4.5.md`, `backend/ml/inference.py`, `backend/api/routers/predictions.py`) — ✅ **COMPLETE** (Commit `5163d9d`, 275/275 tests passing)

---

### Phase 5: Compound Prediction Engine, CSV Export & Complete REST API Suite
**Status:** ✅ Complete (Plans 5.1–5.4 Complete)
**Objective:** Build compound prediction service for single SMILES and candidate CSV libraries, outputting distinct fields for predicted pIC50, estimated IC50 ($\text{nM} = 10^{9 - \text{pIC50}}$), and reference Tanimoto similarity while retaining original SMILES; provide CSV export; complete FastAPI REST API suite with Swagger UI (`/docs`); and conduct end-to-end test verification.
**Depends on:** Phase 4
**Requirements:** REQ-13, REQ-14, REQ-15, NFR-02, NFR-04, NFR-06, CON-01, CON-05

**Plans:**
- [x] Plan 5.1: Compound Prediction Service & Candidate Ranker with Distinct Fields (`.gsd/PLAN-5.1.md`, `backend/prediction/`) — ✅ **COMPLETE** (Commits `a23ccda`, `6557000`)
- [x] Plan 5.2: Prediction CSV Export & Formatting (`.gsd/PLAN-5.2.md`, `backend/prediction/export.py`) — ✅ **COMPLETE** (Commit `57978c9`, 293/293 tests passing)
- [x] Plan 5.3: Complete Prediction REST Endpoints & API Integration (`.gsd/PLAN-5.3.md`, `backend/api/`) — ✅ **COMPLETE** (Commit `cff4d5d`, 300/300 tests passing)
- [x] Plan 5.4: Comprehensive End-to-End System Test Suite (`.gsd/PLAN-5.4.md`, `tests/test_api.py`, `scripts/validate_t001_full.py`) — ✅ **COMPLETE** (`304/304` pytest + 5,568-row T001 validation)

---

## Progress Summary

| Phase | Status | Plans | Complete |
|-------|--------|-------|----------|
| 1: Foundation, Target Registry, CSV Storage & Initial FastAPI | ✅ | 5/5 | 100% |
| 2: Data Cleaning, Standardization & Activity | ✅ | 4/4 | 100% |
| 3: Fingerprinting & Tanimoto Similarity | ✅ | 4/4 | 100% |
| 4: Machine Learning Pipeline & Evaluation | ✅ | 5/5 | 100% |
| 5: Prediction Service, CSV Export & Complete API | ✅ | 4/4 | 100% |

---

## Timeline

| Phase | Started | Completed | Duration |
|-------|---------|-----------|----------|
| 1 | — | — | — |
| 2 | — | — | — |
| 3 | — | — | — |
| 4 | — | — | — |
| 5 | — | — | — |
