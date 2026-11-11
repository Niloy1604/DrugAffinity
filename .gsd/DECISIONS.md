# Architectural Decision Records (ADR)

## ADR-001: Python-First Backend without Initial Frontend

- **Date:** 2026-11-11
- **Status:** Accepted
- **Context:** The project requires a rigorous scientific pipeline for drug affinity prediction. The user wishes to focus on mastering and verifying the cheminformatics, data preprocessing, machine learning, and API architecture before dealing with frontend complexities.
- **Decision:** Milestone v1.0 is strictly Python-based using FastAPI. React, TypeScript, and Tailwind CSS are deferred to a subsequent milestone. Interactive API testing is facilitated via FastAPI's Swagger UI (`/docs`).
- **Consequences:** Eliminates frontend maintenance overhead during initial development; enforces clean, well-documented REST API contract design.

---

## ADR-002: Storage Abstraction Layer (CSV for Phase 1; MongoDB Planned)

- **Date:** 2026-11-11
- **Status:** Accepted
- **Context:** The platform requires persistent storage for datasets, fingerprints, model artifacts, and predictions. The user chose MongoDB as the planned future NoSQL database, but desires a simpler CSV/Pandas file-based approach for Phase 1. SQLite and PostgreSQL were explicitly excluded.
- **Decision:** Implement a clean `BaseStorageAdapter` interface in `backend/storage/base.py`. Provide a fully functional `CSVStorageAdapter` in Phase 1 that manages files using Pandas and disk paths. Do not implement a fake or incomplete MongoDB adapter in v1.0, but structure the interface so that `MongoStorageAdapter` can be plugged in seamlessly later.
- **Consequences:** The ML and cheminformatics services interact strictly with the abstract storage interface, remaining 100% agnostic of whether data resides in CSVs or MongoDB.

---

## ADR-003: Cheminformatics Engine (RDKit) vs. Computer Vision (OpenCV)

- **Date:** 2026-11-11
- **Status:** Accepted
- **Context:** Both RDKit and OpenCV are required in the environment, but their scientific responsibilities must remain strictly delineated.
- **Decision:** RDKit is exclusively used for molecular structure parsing, valence verification, canonical SMILES standardization, salt/fragment stripping, Morgan fingerprinting (ECFP4), 2D structure SVG depiction, and Tanimoto similarity. OpenCV is installed in the Python environment for future image-processing needs (e.g., assay plates, blot images) and must never substitute for chemical operations.
- **Consequences:** Preserves chemical correctness and prevents improper representation of molecular graphs.

---

## ADR-004: Scaffold-Aware Machine Learning Baseline

- **Date:** 2026-11-11
- **Status:** Accepted
- **Context:** Standard random train/test splits cause severe data leakage in cheminformatics because structurally similar analogues appear in both train and test sets, artificially inflating validation performance.
- **Decision:** Implement Bemis-Murcko scaffold splitting in `backend/ml/dataset_prep.py`. Train a Random Forest Regressor as the baseline model predicting continuous pIC50 from 2048-bit Morgan fingerprints.
- **Consequences:** Yields realistic, scientifically meaningful out-of-scaffold generalization estimates.

---

## ADR-005: Scientific Data Integrity and Unit Preservation

- **Date:** 2026-11-11
- **Status:** Accepted
- **Context:** Bioactivity data from public sources (ChEMBL / TeachOpenCADD) can contain conflicting units or inconsistent pIC50 entries.
- **Decision:** Original SMILES, original IC50, and original assay units are permanently preserved in processed records. Structural standardizations are stored in separate `canonical_smiles` fields with change logs. The formula $\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$ is verified against existing values. Incompatible measurements are never silently averaged.
- **Consequences:** Guarantees reproducibility and full auditability of scientific data.

