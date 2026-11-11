# Project Journal

## 2026-11-11 — Project Initialization & Architecture Refinement

- **Event:** Initialized GSD project workflow for DrugAffinity (`/new-project`).
- **Context:** User provided an exhaustive PRD (`DRUGAFFINITY_PRD.md`) and subsequent architectural refinements.
- **Key Actions:**
  1. Initialized git repository.
  2. Verified Python 3.13 availability (`D:\Users\ghosh\AppData\Local\Programs\Python\Python313\python.exe`) and confirmed official RDKit wheel availability for Windows cp313 on PyPI.
  3. Aligned architecture to a Python-first, frontend-agnostic, decoupled design:
     - FastAPI REST API + Swagger UI (`/docs`).
     - RDKit for cheminformatics; OpenCV installed for future visual assays.
     - `CSVStorageAdapter` for Phase 1; clean interface for future MongoDB plug-in. No SQLite/PostgreSQL.
     - Random Forest baseline with Bemis-Murcko scaffold splitting.
     - Preserved raw immutability and verified pIC50 formula consistency.
  4. Authored `.gsd/SPEC.md`, `.gsd/REQUIREMENTS.md`, `.gsd/ROADMAP.md`, `.gsd/STATE.md`, and `.gsd/DECISIONS.md`.
- **Next:** Await user review and proceed to `/plan 1` for Phase 1 execution.

