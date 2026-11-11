# Project TODO

## Immediate (Phase 1 Setup)
- [ ] Confirm user review of `.gsd/` documentation.
- [ ] Initialize Python virtual environment (`.venv`) and create `requirements.txt`.
- [ ] Install and verify core dependencies: `fastapi`, `uvicorn`, `rdkit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `plotly`, `opencv-python`.
- [ ] Verify RDKit and OpenCV imports on Windows 64-bit Python.
- [ ] Implement target registry for EGFR.
- [ ] Implement `BaseStorageAdapter` and `CSVStorageAdapter`.
- [ ] Download/seed TeachOpenCADD T001 EGFR dataset to `data/raw/egfr/`.

## Upcoming (Phases 2-5)
- [ ] Data exploration and missing/duplicate profiling.
- [ ] Molecular standardization and salt stripping with modification logging.
- [ ] Activity validation and pIC50 consistency recalculation.
- [ ] 2048-bit Morgan fingerprint generation.
- [ ] Tanimoto similarity screening against reference compound (e.g. Gefitinib).
- [ ] 2D molecular structure depiction rendering (SVG via RDKit).
- [ ] Bemis-Murcko scaffold train/validation/test splitting.
- [ ] Random Forest baseline model training and artifact serialization.
- [ ] Diagnostic evaluation metrics and plots (Plotly/Matplotlib).
- [ ] Compound prediction engine with estimated IC50 (nM) and reference similarity ranking.
- [ ] Prediction CSV export.
- [ ] FastAPI REST API endpoints and integration tests.

