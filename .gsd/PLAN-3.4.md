---
phase: 3
plan: 3.4
wave: 1
gap_closure: false
status: draft_awaiting_approval
title: Cheminformatics & Similarity REST Endpoints
prerequisites:
  - Plan 3.1 (Morgan Fingerprints & Vector Storage)
  - Plan 3.2 (Reference Compound Selection & Bulk Tanimoto Screening Engine)
  - Plan 3.3 (2D Molecular Structure Depiction Rendering Engine)
baseline_tests: 196 passed
target_tests: 218+ passed (196 baseline + 22 new API tests)
---

# Plan 3.4: Cheminformatics & Similarity REST Endpoints

## Objective

Expose the verified Phase 2 and Phase 3 cheminformatics engines (`SimilarityScreeningService` and `MolecularVisualizationService`) via a secure, modular, and scientifically rigorous FastAPI REST API suite.

The API delivers:
1. Submitting a candidate reference compound to perform high-throughput Tanimoto similarity screening against the target compound library (EGFR; 5,531 unique standardized structures).
2. Configuring screening parameters (`top_k`, `min_similarity`, `exclude_exact_matches`).
3. Generating and attaching 2D molecular structure depictions (SVG / PNG Base64) with configurable resource limits (`max_depictions`).
4. Preserving un-averaged, record-level bioactivity data (original IC50, units, relation, pIC50, `record_uid`) linked directly to parent structures.
5. Verifying target library status and empirical artifact SHA-256 integrity through a valid expected-vs-actual hash comparison.
6. Enforcing RFC 7807 Problem Details error handling, safe logging, and mandatory scientific disclaimers.

---

## 1. Architectural Design & Dependency Management

```
                               Client Request
                                      │
                                      ▼
                  ┌───────────────────────────────────────┐
                  │         FastAPI Router Layer          │
                  │  (/api/similarity/screen, /depict)    │
                  └───────────────────┬───────────────────┘
                                      │
                         RFC 7807 Exception Mapping
                                      │
                                      ▼
                  ┌───────────────────────────────────────┐
                  │ Application-Scoped Dependency Provider│
                  │  (Singleton Instances via @lru_cache) │
                  └───────┬───────────────────────┬───────┘
                          │                       │
                          ▼                       ▼
            ┌──────────────────────────┐   ┌──────────────────────────┐
            │SimilarityScreeningService│   │MolecularVisualizationSvc │
            │  (Shared In-Memory Cache)│   │  (Stateless 2D Drawer)   │
            └─────────────┬────────────┘   └─────────────┬────────────┘
                          │                              │
                          ▼                              ▼
            ┌──────────────────────────┐   ┌──────────────────────────┐
            │    Target Library & Map  │   │   RDKit rdMolDraw2D      │
            │ (5,531 BitVects Cached)  │   │ (SVG XML / PNG Base64)   │
            └──────────────────────────┘   └──────────────────────────┘
```

### Dependency Injection & Thread-Safe Singleton Architecture:
- **Thread-Safe Exactly-Once Initialization:**
  Rather than relying solely on `@lru_cache` under concurrent cold-start requests, services utilize explicit double-checked locking (`threading.Lock()`) for thread-safe exactly-once instantiation:
  ```python
  import threading
  from typing import Optional
  from backend.cheminformatics.similarity import SimilarityScreeningService
  from backend.cheminformatics.visualization import MolecularVisualizationService

  _similarity_service_instance: Optional[SimilarityScreeningService] = None
  _similarity_service_lock = threading.Lock()

  _visualization_service_instance: Optional[MolecularVisualizationService] = None
  _visualization_service_lock = threading.Lock()

  def get_similarity_service() -> SimilarityScreeningService:
      global _similarity_service_instance
      if _similarity_service_instance is None:
          with _similarity_service_lock:
              if _similarity_service_instance is None:
                  _similarity_service_instance = SimilarityScreeningService()
      return _similarity_service_instance

  def get_visualization_service() -> MolecularVisualizationService:
      global _visualization_service_instance
      if _visualization_service_instance is None:
          with _visualization_service_lock:
              if _visualization_service_instance is None:
                  _visualization_service_instance = MolecularVisualizationService()
      return _visualization_service_instance
  ```
- **Thread-Safe, Read-Only Cache:** `SimilarityScreeningService` maintains in-memory caches of parsed bit-vectors (`_bitvect_cache`), metadata (`_fp_meta_cache`), and record mappings (`_record_map_cache`). Once loaded for a target (e.g. `egfr`), memory structures are strictly read-only, avoiding disk I/O and enabling sub-millisecond screening without concurrency hazards or race conditions. Concurrency test coverage validates both cold-start initialization and subsequent concurrent queries.

---

## 2. Scientific Integrity & Exact-Match Semantics

1. **Exact-Match Semantics via Canonical Structure Hash:**
   - **Tanimoto = 1.0 is NOT proof of chemical identity.** Topological bit collision or identical circular fragment path distributions between constitutional isomers or symmetrical analogues can produce Tanimoto 1.0 without identical chemical structure.
   - Exact structural identity is determined **exclusively** by equality of the 64-character canonical SHA-256 `structure_hash` generated from standardized isomeric SMILES via `MolecularCleaner`:
     $$\text{is\_exact\_match} \iff \text{candidate.structure\_hash} == \text{reference.structure\_hash}$$
   - In `RankedStructureResult`, `is_exact_match` reflects purely this structural identity definition. Tanimoto similarity and structural identity remain completely separate fields.
2. **`exclude_exact_matches=True` Behavior:**
   - When `exclude_exact_matches=True`, the service filters out only genuine structural self-matches (where `candidate.structure_hash == reference.structure_hash`).
   - Fingerprint-equivalent molecules with `similarity_score == 1.0` but different `structure_hash` are **explicitly retained** and presented at rank 1 with `is_exact_match: False`.
3. **Experimental Measurement Independence:**
   - Replicate assay measurements for the same chemical structure are never mathematically averaged. All individual experimental records associated with a parent structure are returned in the candidate's `records` array with original IC50, units, relation, pIC50, and dataset-version-scoped `record_uid`.
4. **Separation of Concepts:**
   - Structural similarity reflects 2D circular topological resemblance (Morgan/ECFP4). It does not predict target binding affinity, selectivity, pharmacokinetics, or efficacy. All API responses and OpenAPI documentation include mandatory scientific disclaimers.

---

## 3. Actual Service Interfaces & Signatures

The API layer directly reuses existing Phase 2 & 3 interfaces without duplicating or re-inventing scientific logic:

1. **`SimilarityScreeningService.screen_similarity(reference, config)`:**
   - **Signature:**
     ```python
     def screen_similarity(
         self,
         reference: Union[ReferenceCompoundInput, str],
         config: Optional[SimilaritySearchConfig] = None,
     ) -> SimilarityScreeningResponse:
     ```
   - **Input Models:**
     - `ReferenceCompoundInput(smiles=str, compound_name=Optional[str], target_id=str)`
     - `SimilaritySearchConfig(top_k=Optional[int], min_similarity=Optional[float], exclude_exact_matches=bool)`
   - **Output Model:**
     - `SimilarityScreeningResponse`: contains `target_id`, `reference_compound` (`StandardizedReferenceCompound`), `fingerprint_config`, `search_config`, `distribution` (`SimilarityDistributionSummary`), `results` (`List[RankedStructureResult]`), `disclaimer`, `execution_timestamp`, `screening_time_ms`.

2. **`MolecularVisualizationService.depict_molecule(smiles_or_mol, ...)`:**
   - **Signature:**
     ```python
     def depict_molecule(
         self,
         smiles_or_mol: Union[str, Chem.Mol],
         compound_name: Optional[str] = None,
         structure_hash: Optional[str] = None,
         config: Optional[MolecularDrawingConfig] = None,
         raise_on_error: bool = True,
         clean: bool = True,
         rank: Optional[int] = None,
         similarity_score: Optional[float] = None,
         is_exact_match: Optional[bool] = None,
     ) -> MolecularDepiction:
     ```

3. **`MolecularVisualizationService.depict_ranked_results(results, config)`:**
   - **Signature:**
     ```python
     def depict_ranked_results(
         self,
         results: List[RankedStructureResult],
         config: Optional[MolecularDrawingConfig] = None,
     ) -> MolecularDepictionBatch:
     ```
   - Maps 1-to-1 in order with candidates.

4. **Exception Classes:**
   - `ReferenceMoleculeValidationError(ValueError)` in `backend.cheminformatics.models`
   - `IncompatibleFingerprintConfigError(ValueError)` in `backend.cheminformatics.models`
   - `MolecularVisualizationError(ValueError)` in `backend.cheminformatics.models`
   - `TargetNotFoundError(KeyError)` in `backend.targets.registry`

---

## 4. Detailed Endpoint Specifications

### Endpoint 1: Reference-Compound Similarity Screening
- **Paths:**
  - `POST /api/similarity/screen` (Target ID specified in request body or defaulted to `'egfr'`)
  - `POST /api/similarity/screen/{target_id}` (Path parameter authoritative)
- **Target ID Resolution Precedence:**
  1. For `POST /api/similarity/screen/{target_id}`: The path parameter is strictly authoritative.
  2. If the request body also includes `target_id`:
     - If `body.target_id.strip().lower() == path.target_id.strip().lower()`: Validated and accepted.
     - If conflicting: Returns `400 Bad Request` with an RFC 7807 Problem Detail:  
       `"Conflicting target identifiers: URL path specifies '{path_target}' but request body specifies '{body_target}'"`.
  3. For `POST /api/similarity/screen`: The body `target_id` is used (defaulting to `"egfr"`).
  4. Target is validated against `TargetRegistry`. Unregistered targets return `404 Not Found`.

- **Request Schema (`SimilarityScreeningRequest`):**
  ```python
  class SimilarityScreeningRequest(BaseModel):
      target_id: Optional[str] = Field(
          default="egfr",
          description="Target identifier (e.g. 'egfr')",
          examples=["egfr"],
      )
      smiles: str = Field(
          ...,
          description="Reference chemical structure SMILES string",
          examples=["COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"],
      )
      compound_name: Optional[str] = Field(
          default=None,
          description="Optional reference compound name or identifier",
          examples=["Gefitinib"],
      )
      top_k: Optional[int] = Field(
          default=50,
          ge=1,
          le=1000,
          description="Maximum number of ranked candidates to return",
      )
      min_similarity: Optional[float] = Field(
          default=None,
          ge=0.0,
          le=1.0,
          description="Minimum Tanimoto similarity threshold in [0.0, 1.0]",
      )
      exclude_exact_matches: bool = Field(
          default=False,
          description="Whether to exclude exact structural matches (identical canonical structure hash)",
      )
      include_depictions: bool = Field(
          default=True,
          description="Whether to generate and attach 2D depictions for the reference and candidates",
      )
      max_depictions: int = Field(
          default=50,
          ge=0,
          le=100,
          description="Maximum number of candidate depictions to generate (independent of top_k)",
      )
      depiction_format: DepictionFormat = Field(
          default=DepictionFormat.SVG,
          description="Image format: 'svg', 'png', or 'both'",
      )
      depiction_width: int = Field(default=300, ge=50, le=1000, description="Image width in pixels")
      depiction_height: int = Field(default=300, ge=50, le=1000, description="Height in pixels")
  ```

- **Depiction Resource Decoupling:**
  - `top_k` controls candidate ranking volume (up to 1,000 structures).
  - `max_depictions` controls depiction generation volume (capped at 100, default 50).
  - If a user requests `top_k=200` and `max_depictions=50`, all 200 candidates are ranked and returned with complete chemical and assay metadata, but only the first 50 receive generated depictions (`depiction != None`). Candidates 51–200 have `depiction = None`, preventing excessive payload sizes and CPU time.

- **Response Schema (`SimilarityScreeningAPIResponse`):**
  ```python
  class RankedCandidateAPIResult(RankedStructureResult):
      depiction: Optional[MolecularDepiction] = None

  class SimilarityScreeningAPIResponse(BaseModel):
      target_id: str
      reference_compound: StandardizedReferenceCompound
      reference_depiction: Optional[MolecularDepiction] = None
      fingerprint_config: FingerprintConfig
      search_config: SimilaritySearchConfig
      distribution: SimilarityDistributionSummary
      results: List[RankedCandidateAPIResult]
      disclaimer: str
      execution_timestamp: str
      screening_time_ms: float
      depiction_time_ms: float
      total_execution_time_ms: float
  ```

---

### Endpoint 2: Standalone 2D Molecular Depiction
- **Path:** `POST /api/similarity/depict`
- **Summary:** Render a 2D depiction of any SMILES with customizable formatting and styling.
- **Request Schema (`MolecularDepictionRequest`):**
  ```python
  class MolecularDepictionRequest(BaseModel):
      smiles: str = Field(..., description="SMILES string to depict", examples=["c1ccccc1"])
      compound_name: Optional[str] = Field(default=None, description="Optional legend label", examples=["Benzene"])
      format: DepictionFormat = Field(default=DepictionFormat.SVG, description="Output format: 'svg', 'png', or 'both'")
      width: int = Field(default=300, ge=50, le=2000, description="Width in pixels")
      height: int = Field(default=300, ge=50, le=2000, description="Height in pixels")
      bond_line_width: float = Field(default=2.0, gt=0.0, le=10.0, description="Stroke thickness")
      atom_indices: bool = Field(default=False, description="Display atom numbers")
      show_stereochemistry: bool = Field(default=True, description="Render stereochemical wedges/dashes")
      add_chiral_annotations: bool = Field(default=True, description="Display (R)/(S)/(E)/(Z) annotations")
      transparent_background: bool = Field(default=False, description="Transparent canvas")
      background_color: Optional[str] = Field(default=None, description="Hex color (e.g. '#FFFFFF')")
      clean: bool = Field(default=True, description="Whether to standardize structure via cleaner first")
  ```
- **Response Schema:** Returns `MolecularDepiction`.

---

### Endpoint 3: Target Library Status & Artifact Hash Provenance Verification
- **Paths:** `GET /api/similarity/status` and `GET /api/similarity/{target_id}/status`
- **Summary:** Inspect target library readiness, configuration, and empirical artifact integrity.
- **Target-Specific Artifact Integrity Configuration Safeguard:**
  - **Manifest-Driven Verification:** Expected fingerprint and record-map SHA-256 values are maintained in a version-controlled, target-specific integrity manifest (`TARGET_ARTIFACT_INTEGRITY_MANIFEST`) located in `backend/cheminformatics/constants.py` (or target registry configuration), **never** hardcoded inside API router handlers.
  - **Decoupled Verification:** The service calculates actual SHA-256 hashes directly from on-disk file bytes at runtime, completely independent of metadata text.
  - **Safe Handling of Unregistered/Custom Baselines:** If a target does not have a registered baseline manifest (e.g. newly ingested custom target), it returns `actual_sha256`, `expected_sha256 = None`, and `verified = False` (with `status = "UNVERIFIED_NO_BASELINE_REGISTERED"`). It is **never** declared verified merely because a metadata file exists.
  - **Manifest Structure:**
    ```python
    TARGET_ARTIFACT_INTEGRITY_MANIFEST: Dict[str, Dict[str, str]] = {
        "egfr": {
            "fingerprints_csv": "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702",
            "record_map_csv": "3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402",
            "standardized_source_csv": "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792",
        }
    }
    ```
  - **Response Schema:**
    ```python
    class ArtifactIntegrityDetail(BaseModel):
        artifact_path: str
        expected_sha256: Optional[str] = None
        actual_sha256: str
        verified: bool
        verification_status: str = Field(
            ...,
            description="'VERIFIED', 'MISMATCH', or 'UNVERIFIED_NO_BASELINE_REGISTERED'",
        )

    class SimilarityLibraryStatusResponse(BaseModel):
        target_id: str
        target_name: str
        chembl_target_id: str
        uniprot_id: str
        is_ready: bool
        total_unique_structures: int
        total_mapped_records: int
        fingerprint_config: FingerprintConfig
        fingerprints_artifact: ArtifactIntegrityDetail
        record_map_artifact: ArtifactIntegrityDetail
        source_dataset_hash_matches_record_map: bool
        provenance_note: Optional[str]
    ```

---

### Endpoint 4: Default Benchmark Reference Compound
- **Path:** `GET /api/similarity/default-reference`
- **Summary:** Returns the benchmark reference molecule (Gefitinib; `CHEMBL939`) with canonical standardized representation, properties, and attached 2D depiction.

---

## 5. RFC 7807 Problem Details Error Handling

All error responses adhere strictly to RFC 7807 (`application/problem+json`). Server-side exceptions are mapped safely without exposing raw file paths, internal code directories, or tracebacks.

### RFC 7807 Schema:
```python
class ProblemDetail(BaseModel):
    type: str = Field(..., description="URI reference identifying the problem type")
    title: str = Field(..., description="Short, human-readable summary of problem")
    status: int = Field(..., description="HTTP status code")
    detail: str = Field(..., description="Human-readable explanation specific to this occurrence")
    instance: str = Field(..., description="URI reference identifying the specific occurrence")
    code: str = Field(..., description="Application-specific programmatic error code")
```

### Safe Logging Policy:
- **Sanitized SMILES Logging:** Full raw SMILES are **never** logged indiscriminately. Logs record truncated previews (`smiles[:16]... (len: N)`).
- **Internal Paths:** All filesystem paths are stripped from error messages before sending to API clients.

### Exception Mapping Matrix:
| Domain Exception | HTTP Status | Problem `code` | Problem `title` | Detail Message |
|---|---|---|---|---|
| `ReferenceMoleculeValidationError` | `400 Bad Request` | `INVALID_REFERENCE_STRUCTURE` | Invalid Reference Structure | Safe error description from `MolecularCleaner` |
| `TargetNotFoundError` | `404 Not Found` | `TARGET_NOT_FOUND` | Target Not Found | `"Target '{target_id}' is not registered."` |
| Target ID Conflict | `400 Bad Request` | `CONFLICTING_TARGET_IDENTIFIER` | Target ID Conflict | `"Conflicting target identifiers: URL path specifies '{p}' but body specifies '{b}'"` |
| `FileNotFoundError` (Missing library) | `404 Not Found` | `ARTIFACT_NOT_FOUND` | Library Artifact Not Found | `"Fingerprint library not found for target '{target_id}'. Fingerprints must be generated first."` |
| `IncompatibleFingerprintConfigError` | `422 Unprocessable` | `INCOMPATIBLE_FINGERPRINT_CONFIG` | Fingerprint Config Mismatch | Configuration parameter mismatch explanation |
| `MolecularVisualizationError` | `400 Bad Request` | `DEPICTION_RENDERING_ERROR` | Depiction Rendering Error | Safe rendering failure description |
| Unhandled Exceptions | `500 Internal Error` | `INTERNAL_SERVER_ERROR` | Internal Server Error | Generic error with unique trace ID; full traceback preserved in server log |

---

## 6. Performance Characterization & Timing Reporting

The API explicitly breaks down timings to avoid unrealistic performance promises:
1. **`screening_time_ms`:** Measures pure reference standardization, fingerprint generation, and native RDKit C++ bulk bit-vector comparison (~4 to 8 ms for 5,531 structures).
2. **`depiction_time_ms`:** Measures 2D coordinate calculation and depiction generation.
   - 0 depictions (`max_depictions=0` or `include_depictions=False`): ~0 ms.
   - 10 depictions: ~32 ms.
   - 50 depictions: ~165 ms.
3. **`total_execution_time_ms`:** End-to-end service execution time.

### Depiction Format Performance Implications:
- **SVG (`DepictionFormat.SVG`, default):** High-resolution, scalable XML string (~12–25 KB). Excellent for web rendering. Sub-4 ms/mol.
- **PNG (`DepictionFormat.PNG`):** Raster Base64 string (~10–18 KB). Uses Cairo. Sub-4 ms/mol.
- **BOTH (`DepictionFormat.BOTH`):** Generates both SVG XML and PNG Base64. Requires two separate rendering passes (~6–8 ms/mol); payload doubles. Documented as intended for export/archival use.

---

## 7. Comprehensive Test Plan (`tests/test_api_similarity.py` — Exactly 22 Tests)

A dedicated integration test suite covering **exactly 22 focused test cases** will be created:

1. **Default Screening:** `POST /api/similarity/screen` with Gefitinib returns `200 OK`, rank 1 has score 1.0, and `is_exact_match=True`.
2. **Path Parameter Routing:** `POST /api/similarity/screen/egfr` produces identical results to body-specified target.
3. **Case-Insensitive Target ID:** `POST /api/similarity/screen/EGFR` resolves correctly.
4. **Target ID Precedence & Conflict:**
   - Path `/egfr` and body `target_id="egfr"` succeeds.
   - Path `/egfr` and body `target_id="braf"` returns `400 Bad Request` with `CONFLICTING_TARGET_IDENTIFIER`.
5. **Unknown Target:** `POST /api/similarity/screen/nonexistent_target` returns `404 Not Found` with `TARGET_NOT_FOUND`.
6. **Chemical Validation Errors:**
   - Empty SMILES (`""`), whitespace, `"nan"`, `"null"` return `400 Bad Request`.
   - Syntactically invalid SMILES (`"C1CC(INVALID"`) returns `400 Bad Request`.
   - Valence violation (`"C(=O)(=O)(=O)C"`) returns `400 Bad Request`.
7. **RFC 7807 Schema Conformance:** Verify all 4xx/5xx responses adhere to `ProblemDetail` fields (`type`, `title`, `status`, `detail`, `instance`, `code`).
8. **Top-K Parameter Validation & Truncation:**
   - `top_k=5` returns exactly 5 ranked candidates.
   - `top_k=0` or `top_k=2000` returns `422 Unprocessable Entity`.
9. **Minimum Similarity Threshold:** `min_similarity=0.75` returns only structures with score $\ge 0.75$.
10. **Exact-Match Identification via Structure Hash:**
    - Verify `is_exact_match` is evaluated exclusively on standardized structure hash equality, remaining distinct from similarity score.
11. **Exclude Exact Matches Behavior:**
    - When `exclude_exact_matches=True`, self-match (Gefitinib) is filtered out; top candidate has score < 1.0.
    - If a candidate shares Tanimoto 1.0 but has a different `structure_hash`, verify it is **retained**.
12. **Depiction Resource Decoupling (`top_k` vs `max_depictions`):**
    - Request with `top_k=50` and `max_depictions=5` ranks 50 structures, but only ranks 1–5 have depictions; ranks 6–50 have `depiction=None` while retaining complete chemical and assay fields.
13. **Depiction Formats:**
    - `depiction_format='svg'` generates valid SVG XML.
    - `depiction_format='png'` generates valid PNG Base64 (`\x89PNG`).
    - `depiction_format='both'` generates both.
14. **Depiction Suppression:** `include_depictions=False` returns `depiction=None` for all candidates, achieving sub-10 ms response.
15. **Standalone Depiction Endpoint:** `POST /api/similarity/depict` returns `200 OK` with valid depiction for benzene, and `400 Bad Request` for invalid SMILES.
16. **Target Library Status Endpoint:** `GET /api/similarity/status` returns `is_ready: True`, 5,531 structures, 5,568 mapped records.
17. **Artifact Integrity Verification:**
    - Status endpoint reports `expected_sha256` and computes actual `actual_sha256` from disk bytes.
    - Both `fingerprints_artifact.verified` and `record_map_artifact.verified` are `True`.
18. **Default Reference Endpoint:** `GET /api/similarity/default-reference` returns Gefitinib structure, properties, and depiction.
19. **Un-Averaged Assay Record Preservation:**
    - Verify that candidate structures with duplicate records (e.g. `replicate_count > 1`) return separate, un-averaged records in the `records` list.
20. **Mandatory Scientific Disclaimer Presence:** Verify disclaimer string is present in every screening response.
21. **Zero Artifact Mutation:** Assert that all 7 dataset/fingerprint artifact SHA-256 hashes are bitwise identical before and after executing the test suite.
22. **Concurrent Screening Requests & Shared Service-Cache Safety:**
    - Execute multiple concurrent or interleaved screening requests using the shared `SimilarityScreeningService` singleton.
    - Verify that cached fingerprint data structures (`_bitvect_cache`, `_fp_df_cache`, `_record_map_cache`) remain identical and unmutated.
    - Verify that concurrent queries return deterministic, isolated results without crosstalk or race conditions.
    - Verify that disk artifacts remain bit-for-bit unmutated.

---

## 8. Implementation Tasks & Deliverables

<task type="auto">
  <name>Create Pydantic Schemas and RFC 7807 Problem Detail Models</name>
  <files>
    backend/api/schemas/similarity.py
    backend/api/schemas/__init__.py
  </files>
  <action>
    Implement SimilarityScreeningRequest, RankedCandidateAPIResult, SimilarityScreeningAPIResponse,
    MolecularDepictionRequest, SimilarityLibraryStatusResponse, ArtifactIntegrityDetail,
    DefaultReferenceResponse, and ProblemDetail.
  </action>
  <verify>python -c "from backend.api.schemas.similarity import SimilarityScreeningRequest, ProblemDetail; print('Schemas valid')"</verify>
  <done>All models instantiate, validate ranges, and serialize cleanly.</done>
</task>

<task type="auto">
  <name>Implement Similarity & Depiction API Router</name>
  <files>
    backend/api/routers/similarity.py
    backend/main.py
  </files>
  <action>
    Create router with screen, depict, status, and default-reference endpoints.
    Inject singleton services via @lru_cache.
    Implement RFC 7807 exception mapping without exposing paths or stack traces.
    Register router under /api/similarity in backend/main.py and root links.
  </action>
  <verify>python -c "from backend.main import create_app; app = create_app(); print('App built with routes:', [r.path for r in app.routes if 'similarity' in r.path])"</verify>
  <done>Routes /api/similarity/screen, /screen/{target_id}, /depict, /status, /{target_id}/status, and /default-reference registered.</done>
</task>

<task type="auto">
  <name>Implement Comprehensive API Integration Test Suite (22 Tests)</name>
  <files>
    tests/test_api_similarity.py
  </files>
  <action>
    Implement all 22 test cases using TestClient.
    Verify exact match semantics, depiction limits, target resolution, RFC 7807 errors, concurrency safety, and artifact immutability.
  </action>
  <verify>python -m pytest tests/test_api_similarity.py -v</verify>
  <done>All 22 tests pass with zero failures.</done>
</task>

<task type="auto">
  <name>Run Full Project Regression & Verify Artifact Hashes</name>
  <files>
    README.md
    .gsd/STATE.md
    .gsd/ROADMAP.md
  </files>
  <action>
    Execute full pytest suite across entire repository.
    Verify all 7 artifact SHA-256 hashes match canonical values.
    Update documentation with endpoint descriptions and final test counts.
  </action>
  <verify>python -m pytest -v</verify>
  <done>All 218+ tests pass; all 7 artifact hashes verified.</done>
</task>

## Success Criteria
- [ ] All 196 existing tests pass without modification or regression.
- [ ] Exactly 22 new API integration tests pass (total: 218 tests).
- [ ] All 7 core dataset and fingerprint artifacts retain exact SHA-256 hashes.
- [ ] Working tree clean on master.
