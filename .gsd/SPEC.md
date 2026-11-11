# SPEC.md — Project Specification

> **Status**: `FINALIZED`
>
> ⚠️ **Planning Lock**: Milestone v1.0 specifications are finalized. Code implementation follows the roadmap phases.

---

## Vision

DrugAffinity is a modular, research-oriented AI-assisted drug discovery and compound matching platform. Starting with Epidermal Growth Factor Receptor (EGFR, Homo sapiens), the platform processes experimental bioactivity datasets, standardizes chemical structures, computes 2048-bit Morgan molecular fingerprints, calculates Tanimoto structural similarity, trains rigorous machine-learning regression models (Random Forest) using scaffold-aware evaluation, and predicts compound binding affinity (pIC50 / estimated IC50 in nM) for unknown molecules and compound libraries.

The platform is engineered as a clean, decoupled scientific application: a Python backend with FastAPI (initialized from Phase 1 with health-check and target endpoints), RDKit, scikit-learn, and Pandas, employing an extensible storage abstraction (CSVStorageAdapter for Phase 1, architected for future MongoDB integration), with strict separation between computational structural similarity, measured experimental bioactivity, and model-derived affinity predictions.

---

## Goals

1. **Target-Agnostic Foundation with EGFR Baseline & FastAPI App**: Establish an extensible target registry initialized with human EGFR (UniProt: `P00533`, ChEMBL: `CHEMBL203`), seeded with the benchmark TeachOpenCADD T001 EGFR dataset, accompanied by an initial FastAPI backend exposing health-check and target endpoints.
2. **Cheminformatics & Standardization Pipeline**: Validate molecular structures using RDKit, distinguish raw experimental assay records from unique chemical compounds, strip salts/fragments while preserving original SMILES alongside canonical SMILES, log every structural change, verify pIC50 consistency ($\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$) without silent averaging, and generate 2048-bit Morgan fingerprints (radius 2 / ECFP4) linked to compound identifiers.
3. **Flexible Structural Similarity Screening**: Calculate Tanimoto similarity against a user-selected reference compound (either selected from the dataset or supplied as a custom valid SMILES, with Gefitinib provided as an example reference) without conflating similarity with binding affinity.
4. **Machine Learning Bioactivity Prediction & Generalization**: Train a baseline Random Forest regressor on Morgan fingerprints with strict separation between training, validation, and independent test data using Bemis-Murcko scaffold splitting to prevent analog leakage, evaluating via MAE, RMSE, $R^2$, and Pearson correlation without claiming reliability from training performance alone.
5. **Prediction & Ranking Service**: Accept single SMILES strings or candidate library CSVs, predict pIC50, compute estimated IC50 (nM), score similarity against reference compounds as distinct output fields while permanently preserving the original SMILES (never reconstructing SMILES from fingerprints), rank candidates, and export results to CSV.
6. **Decoupled Architecture & Incremental REST APIs**: Initialize FastAPI in Phase 1 and incrementally add endpoints across datasets, preprocessing, fingerprints, ML, and predictions with automatic OpenAPI docs (`/docs`), employing a `StorageAdapter` abstraction (CSV in Phase 1; MongoDB planned) that keeps scientific logic completely independent of storage technology and future frontend frameworks (React/TypeScript).
7. **Computer Vision Integration Readiness**: Include OpenCV (`cv2`) in the Python environment for future image-processing needs (e.g., assay plates, blot images), strictly keeping molecular graph operations within RDKit.

---

## Non-Goals (Out of Scope for Milestone v1.0)

- **No Frontend Implementation in v1.0**: React, TypeScript, and Tailwind CSS are deliberately deferred to a subsequent milestone. All interaction in v1.0 is via FastAPI REST endpoints and Swagger UI (`/docs`).
- **No SQLite or PostgreSQL**: Relational SQL databases are excluded. Initial storage uses CSV files via Pandas through an abstract interface; the future target database is MongoDB.
- **No Direct MongoDB Code in v1.0**: Only the abstract `StorageAdapter` interface is implemented for CSV in v1.0. An incomplete or fake MongoDB adapter will not be built.
- **No Deep Learning / GNNs / Docking in v1.0**: Graph Neural Networks, protein language models (ProtBERT/ESM), and 3D molecular docking are designated for future research phases.
- **No Generative AI / De Novo Molecular Generation in v1.0**: Generative models (VAEs, diffusion) and automated de novo design are deferred to Phase 4 of the long-term roadmap.
- **No Clinical Efficacy Claims**: The system performs computational prioritization only; it never claims that computational predictions confirm clinical drug efficacy or safety.
- **No Synthetic / Dummy Data**: Real chemical structures and validated experimental measurements from TeachOpenCADD are used exclusively.
- **No Reconstructing SMILES from Fingerprints**: Molecular fingerprints are one-way hashing representations; compound identity is preserved via original and canonical SMILES.

---

## Constraints

- **Language & Runtime**: Python on Windows (64-bit), verified for compatibility with RDKit and scientific dependencies, running within a dedicated virtual environment (`.venv`).
- **Cheminformatics Engine**: RDKit is strictly required for SMILES parsing, valence verification, canonicalization, fingerprint calculation, and 2D depiction rendering. OpenCV must never be substituted for RDKit chemical operations.
- **Data Integrity**: Original SMILES, experimental IC50 values, and measurement units must never be overwritten or averaged across incompatible assay types. Standardized structures and computed pIC50 values are stored alongside original data with complete transformation logs.
- **Reproducibility**: Model training random seeds, scaffold split indices, fingerprint parameters (radius 2, 2048 bits), and feature column mappings must be persisted in model metadata.

---

## Success Criteria

- [ ] Target registry successfully stores and retrieves EGFR metadata (UniProt `P00533`, ChEMBL `CHEMBL203`).
- [ ] Initial FastAPI application runs locally with `/health` and `/api/targets` returning valid JSON.
- [ ] Raw TeachOpenCADD T001 EGFR dataset is ingested, validated, and stored via `CSVStorageAdapter`.
- [ ] Data cleaning pipeline distinguishes experimental assay records from unique compounds, strips salts with modification logging, generates canonical SMILES, and validates pIC50 values with 0% silent data corruption.
- [ ] 2048-bit Morgan fingerprints are computed for all valid compounds and stored linked to their `compound_id`, original SMILES, canonical SMILES, and target ID.
- [ ] Tanimoto similarity screening accurately scores molecules against user-chosen reference compounds with scores bounded in $[0.0, 1.0]$.
- [ ] Baseline Random Forest regressor achieves measurable validation on independent scaffold-held-out test sets, producing logged metrics (MAE, RMSE, $R^2$, Pearson $r$) and evaluation charts (Plotly/Matplotlib).
- [ ] Prediction endpoint processes single SMILES and multi-compound CSV uploads, returning ranked candidates with distinct fields for predicted pIC50, estimated IC50 (nM), reference similarity, retained original SMILES, and CSV export.
- [ ] All functionality is accessible via documented FastAPI REST endpoints at `http://127.0.0.1:8000/docs` with beginner-friendly modular structure and unit tests covering core preprocessing, cheminformatics, and ML logic.

---

*Last updated: 2026-11-11*
