"""
Cheminformatics & Molecular Similarity REST API Router.

Provides production-ready, scientifically validated endpoints for:
- High-throughput reference-compound Tanimoto similarity screening.
- Decoupled 2D molecular depiction rendering (SVG / PNG Base64).
- Standalone 2D structure depiction.
- Target fingerprint library status and empirical artifact SHA-256 integrity verification.
- Default benchmark reference molecule retrieval (Gefitinib).

Adheres strictly to RFC 7807 Problem Details error responses and defensive immutability.
"""

import hashlib
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Path as FastApiPath, Query, Request
from fastapi.responses import JSONResponse

from backend.api.schemas.similarity import (
    ArtifactIntegrityDetail,
    DefaultReferenceResponse,
    MolecularDepictionRequest,
    ProblemDetail,
    RankedCandidateAPIResult,
    SimilarityLibraryStatusResponse,
    SimilarityScreeningAPIResponse,
    SimilarityScreeningRequest,
)
from backend.cheminformatics.constants import get_target_expected_hashes
from backend.cheminformatics.fingerprints import FingerprintService
from backend.cheminformatics.models import (
    DepictionFormat,
    IncompatibleFingerprintConfigError,
    MolecularDepiction,
    MolecularDrawingConfig,
    MolecularVisualizationError,
    ReferenceCompoundInput,
    ReferenceMoleculeValidationError,
    SimilaritySearchConfig,
)
from backend.cheminformatics.similarity import SimilarityScreeningService
from backend.cheminformatics.visualization import MolecularVisualizationService
from backend.targets import TargetNotFoundError, get_default_target_registry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/similarity", tags=["Similarity & Cheminformatics"])

# Thread-safe application-scoped singleton instances
_similarity_service_instance: Optional[SimilarityScreeningService] = None
_similarity_service_lock = threading.Lock()

_visualization_service_instance: Optional[MolecularVisualizationService] = None
_visualization_service_lock = threading.Lock()


def get_similarity_service() -> SimilarityScreeningService:
    """Thread-safe singleton dependency provider for SimilarityScreeningService."""
    global _similarity_service_instance
    if _similarity_service_instance is None:
        with _similarity_service_lock:
            if _similarity_service_instance is None:
                _similarity_service_instance = SimilarityScreeningService()
    return _similarity_service_instance


def get_visualization_service() -> MolecularVisualizationService:
    """Thread-safe singleton dependency provider for MolecularVisualizationService."""
    global _visualization_service_instance
    if _visualization_service_instance is None:
        with _visualization_service_lock:
            if _visualization_service_instance is None:
                _visualization_service_instance = MolecularVisualizationService()
    return _visualization_service_instance


def _raise_problem(
    status_code: int,
    title: str,
    detail: str,
    instance: str,
    code: str,
) -> None:
    """Raise an RFC 7807 compliant HTTPException with structured ProblemDetail."""
    problem = ProblemDetail(
        type=f"https://drugaffinity.org/errors/{code.lower().replace('_', '-')}",
        title=title,
        status=status_code,
        detail=detail,
        instance=instance,
        code=code,
    )
    raise HTTPException(
        status_code=status_code,
        detail=problem.model_dump(),
        headers={"Content-Type": "application/problem+json"},
    )


def _handle_similarity_exception(
    exc: Exception,
    instance: str,
    target_id: Optional[str] = None,
) -> None:
    """
    Map domain exceptions to RFC 7807 Problem Details responses without exposing
    internal filesystem paths, stack traces, or sensitive chemical logs.
    """
    clean_target = str(target_id).strip().lower() if target_id else "unknown"

    if isinstance(exc, ReferenceMoleculeValidationError):
        logger.warning("Reference molecular validation error on %s: %s", instance, exc)
        _raise_problem(
            status_code=400,
            title="Invalid Reference Chemical Structure",
            detail=str(exc),
            instance=instance,
            code="INVALID_REFERENCE_STRUCTURE",
        )

    elif isinstance(exc, TargetNotFoundError):
        logger.warning("Target lookup failed on %s: target '%s' not registered.", instance, clean_target)
        _raise_problem(
            status_code=404,
            title="Target Not Found",
            detail=f"Target '{clean_target}' is not registered in the target registry.",
            instance=instance,
            code="TARGET_NOT_FOUND",
        )

    elif isinstance(exc, FileNotFoundError):
        logger.warning("Artifact missing for target '%s' on %s: %s", clean_target, instance, exc)
        _raise_problem(
            status_code=404,
            title="Fingerprint Library Artifact Not Found",
            detail=f"Fingerprint library or record mapping not found for target '{clean_target}'. Fingerprints must be generated first.",
            instance=instance,
            code="ARTIFACT_NOT_FOUND",
        )

    elif isinstance(exc, IncompatibleFingerprintConfigError):
        logger.error("Fingerprint configuration mismatch on %s: %s", instance, exc)
        _raise_problem(
            status_code=422,
            title="Incompatible Fingerprint Configuration",
            detail=f"Fingerprint configuration mismatch for target '{clean_target}': {exc}",
            instance=instance,
            code="INCOMPATIBLE_FINGERPRINT_CONFIG",
        )

    elif isinstance(exc, MolecularVisualizationError):
        logger.warning("Molecular depiction rendering error on %s: %s", instance, exc)
        _raise_problem(
            status_code=400,
            title="Molecular Depiction Rendering Error",
            detail=str(exc),
            instance=instance,
            code="DEPICTION_RENDERING_ERROR",
        )

    elif isinstance(exc, HTTPException):
        raise exc

    else:
        logger.error(
            "Unexpected error handling similarity request on %s: %s",
            instance,
            exc,
            exc_info=True,
        )
        _raise_problem(
            status_code=500,
            title="Internal Server Error",
            detail="An unexpected internal server error occurred while processing the cheminformatics request.",
            instance=instance,
            code="INTERNAL_SERVER_ERROR",
        )


def _compute_file_sha256(file_path: Path) -> Optional[str]:
    """Compute direct SHA-256 hash of file bytes on disk."""
    if not file_path.exists() or not file_path.is_file():
        return None
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------------------
# Endpoint 1: Reference-Compound Similarity Screening
# ---------------------------------------------------------------------------

@router.post(
    "/screen",
    response_model=SimilarityScreeningAPIResponse,
    summary="Screen reference molecule against target fingerprint library",
    response_description="Tanimoto similarity screening results with optional 2D depictions",
)
@router.post(
    "/screen/{target_id}",
    response_model=SimilarityScreeningAPIResponse,
    summary="Screen reference molecule against target fingerprint library (Path-specified target)",
    response_description="Tanimoto similarity screening results with optional 2D depictions",
)
def screen_similarity(
    request: Request,
    body: SimilarityScreeningRequest,
    target_id: Optional[str] = None,
    similarity_service: SimilarityScreeningService = Depends(get_similarity_service),
    visualization_service: MolecularVisualizationService = Depends(get_visualization_service),
) -> SimilarityScreeningAPIResponse:
    """
    Execute reference-compound Tanimoto similarity screening against a target fingerprint library.

    - Computes Morgan/ECFP4 fingerprints using the target's verified configuration.
    - Decouples candidate ranking volume (`top_k`) from depiction resource generation (`max_depictions`).
    - Exact structural identity is evaluated exclusively by standardized structure hash equality.
    - Preserves un-averaged, individual experimental bioactivity records for all candidates.
    - Path parameter `target_id` takes precedence over request body. Conflicting target IDs return 400 Bad Request.
    """
    instance = request.url.path

    # 1. Target ID Resolution & Conflict Validation
    if target_id is not None:
        clean_target = target_id.strip().lower()
        if body.target_id:
            body_target = body.target_id.strip().lower()
            if body_target != clean_target:
                _raise_problem(
                    status_code=400,
                    title="Conflicting Target Identifiers",
                    detail=f"Conflicting target identifiers: URL path specifies '{clean_target}' but request body specifies '{body_target}'.",
                    instance=instance,
                    code="CONFLICTING_TARGET_IDENTIFIER",
                )
    else:
        clean_target = (body.target_id or "egfr").strip().lower()

    # 2. Verify target existence in registry
    registry = get_default_target_registry()
    try:
        registry.get_target(clean_target)
    except Exception as exc:
        _handle_similarity_exception(exc, instance, clean_target)

    # 3. Execute Similarity Screening
    try:
        ref_input = ReferenceCompoundInput(
            smiles=body.smiles,
            compound_name=body.compound_name,
            target_id=clean_target,
        )
        search_config = SimilaritySearchConfig(
            top_k=body.top_k,
            min_similarity=body.min_similarity,
            exclude_exact_matches=body.exclude_exact_matches,
        )

        sim_response = similarity_service.screen_similarity(
            reference=ref_input,
            config=search_config,
        )

    except Exception as exc:
        _handle_similarity_exception(exc, instance, clean_target)

    # 4. Generate 2D Depictions (Decoupled Resource Limits)
    t_depict_start = time.perf_counter()
    ref_depiction: Optional[MolecularDepiction] = None
    candidate_api_results: List[RankedCandidateAPIResult] = []

    draw_config = MolecularDrawingConfig(
        format=body.depiction_format,
        width=body.depiction_width,
        height=body.depiction_height,
    )

    if body.include_depictions and body.max_depictions > 0:
        # Render reference depiction
        try:
            ref_label = body.compound_name or sim_response.reference_compound.submitted_smiles[:16]
            ref_depiction = visualization_service.depict_molecule(
                smiles_or_mol=sim_response.reference_compound.standardized_smiles,
                compound_name=ref_label,
                structure_hash=sim_response.reference_compound.structure_hash,
                config=draw_config,
                raise_on_error=False,
                clean=False,  # Already standardized
            )
        except Exception as err:
            logger.warning("Failed to render reference depiction: %s", err)
            ref_depiction = None

        # Render depictions for first max_depictions candidates
        num_to_depict = min(len(sim_response.results), body.max_depictions)
        candidates_to_depict = sim_response.results[:num_to_depict]

        depiction_batch = visualization_service.depict_ranked_results(
            results=candidates_to_depict,
            config=draw_config,
        )

        # Assemble API candidates
        for i, cand in enumerate(sim_response.results):
            dep = depiction_batch.depictions[i] if i < num_to_depict else None
            candidate_api_results.append(
                RankedCandidateAPIResult(
                    rank=cand.rank,
                    structure_hash=cand.structure_hash,
                    standardized_smiles=cand.standardized_smiles,
                    similarity_score=cand.similarity_score,
                    is_exact_match=cand.is_exact_match,
                    fingerprint_status=cand.fingerprint_status,
                    replicate_count=cand.replicate_count,
                    associated_chembl_ids=cand.associated_chembl_ids,
                    duplicate_group_id=cand.duplicate_group_id,
                    records=cand.records,
                    depiction=dep,
                )
            )

        depiction_time_ms = round((time.perf_counter() - t_depict_start) * 1000.0, 3)

    else:
        # Depictions suppressed: assemble candidate API results without depiction
        for cand in sim_response.results:
            candidate_api_results.append(
                RankedCandidateAPIResult(
                    rank=cand.rank,
                    structure_hash=cand.structure_hash,
                    standardized_smiles=cand.standardized_smiles,
                    similarity_score=cand.similarity_score,
                    is_exact_match=cand.is_exact_match,
                    fingerprint_status=cand.fingerprint_status,
                    replicate_count=cand.replicate_count,
                    associated_chembl_ids=cand.associated_chembl_ids,
                    duplicate_group_id=cand.duplicate_group_id,
                    records=cand.records,
                    depiction=None,
                )
            )
        depiction_time_ms = 0.0

    total_time_ms = round(sim_response.screening_time_ms + depiction_time_ms, 3)

    return SimilarityScreeningAPIResponse(
        target_id=sim_response.target_id,
        reference_compound=sim_response.reference_compound,
        reference_depiction=ref_depiction,
        fingerprint_config=sim_response.fingerprint_config,
        search_config=sim_response.search_config,
        distribution=sim_response.distribution,
        results=candidate_api_results,
        disclaimer=sim_response.disclaimer,
        execution_timestamp=sim_response.execution_timestamp,
        screening_time_ms=sim_response.screening_time_ms,
        depiction_time_ms=depiction_time_ms,
        total_execution_time_ms=total_time_ms,
    )


# ---------------------------------------------------------------------------
# Endpoint 2: Standalone 2D Molecular Depiction
# ---------------------------------------------------------------------------

@router.post(
    "/depict",
    response_model=MolecularDepiction,
    summary="Generate 2D molecular depiction for any SMILES string",
    response_description="Rendered molecular structure depiction in SVG or PNG Base64",
)
def depict_structure(
    request: Request,
    body: MolecularDepictionRequest,
    visualization_service: MolecularVisualizationService = Depends(get_visualization_service),
) -> MolecularDepiction:
    """
    Generate high-resolution 2D chemical structure depiction (SVG or PNG Base64).
    """
    instance = request.url.path

    try:
        config = MolecularDrawingConfig(
            format=body.format,
            width=body.width,
            height=body.height,
            bond_line_width=body.bond_line_width,
            atom_indices=body.atom_indices,
            show_stereochemistry=body.show_stereochemistry,
            add_chiral_annotations=body.add_chiral_annotations,
            transparent_background=body.transparent_background,
            background_color=body.background_color,
        )

        return visualization_service.depict_molecule(
            smiles_or_mol=body.smiles,
            compound_name=body.compound_name,
            config=config,
            raise_on_error=True,
            clean=body.clean,
        )
    except Exception as exc:
        _handle_similarity_exception(exc, instance)


# ---------------------------------------------------------------------------
# Endpoint 3: Target Library Status & Empirical Artifact Integrity
# ---------------------------------------------------------------------------

@router.get(
    "/status",
    response_model=SimilarityLibraryStatusResponse,
    summary="Get default target library status and empirical artifact integrity",
)
@router.get(
    "/{target_id}/status",
    response_model=SimilarityLibraryStatusResponse,
    summary="Get target library status and empirical artifact integrity by target ID",
)
def get_library_status(
    request: Request,
    target_id: Optional[str] = None,
    similarity_service: SimilarityScreeningService = Depends(get_similarity_service),
) -> SimilarityLibraryStatusResponse:
    """
    Retrieve target fingerprint library status, record counts, active algorithm configuration,
    and empirical on-disk artifact SHA-256 verification.
    """
    instance = request.url.path
    clean_target = (target_id or "egfr").strip().lower()

    # Verify target existence
    registry = get_default_target_registry()
    try:
        target = registry.get_target(clean_target)
    except Exception as exc:
        _handle_similarity_exception(exc, instance, clean_target)

    try:
        fp_service = similarity_service.fingerprint_service
        fp_df, fp_meta = fp_service.load_dataset_fingerprints(clean_target)
        map_df, map_meta = fp_service.load_record_structure_mapping(clean_target)

        cfg_dict = fp_meta.get("config", {})
        fp_config = similarity_service.validate_fingerprint_config(cfg_dict)

        # Artifact file paths
        fp_path = Path("data") / "fingerprints" / clean_target / f"{clean_target.upper()}_compounds_fingerprints.csv"
        map_path = Path("data") / "fingerprints" / clean_target / f"{clean_target.upper()}_compounds_record_map.csv"
        std_source_path = Path("data") / "processed" / clean_target / f"{clean_target.upper()}_compounds_standardized.csv"

        # Calculate actual disk file SHA-256 hashes
        actual_fp_sha = _compute_file_sha256(fp_path) or ""
        actual_map_sha = _compute_file_sha256(map_path) or ""
        actual_std_sha = _compute_file_sha256(std_source_path) or ""

        # Retrieve expected baseline hashes from target integrity manifest
        expected_hashes = get_target_expected_hashes(clean_target) or {}
        expected_fp_sha = expected_hashes.get("fingerprints_csv")
        expected_map_sha = expected_hashes.get("record_map_csv")
        expected_std_sha = expected_hashes.get("standardized_source_csv")

        # Evaluate verification
        fp_verified = bool(expected_fp_sha and actual_fp_sha == expected_fp_sha)
        fp_status = (
            "VERIFIED" if fp_verified
            else ("MISMATCH" if expected_fp_sha else "UNVERIFIED_NO_BASELINE_REGISTERED")
        )

        map_verified = bool(expected_map_sha and actual_map_sha == expected_map_sha)
        map_status = (
            "VERIFIED" if map_verified
            else ("MISMATCH" if expected_map_sha else "UNVERIFIED_NO_BASELINE_REGISTERED")
        )

        # Check source dataset hash from record map metadata
        meta_source_sha = map_meta.get("source_dataset_sha256")
        source_hash_match = bool(meta_source_sha and actual_std_sha == meta_source_sha)

        return SimilarityLibraryStatusResponse(
            target_id=clean_target,
            target_name=target.name,
            chembl_target_id=target.chembl_id,
            uniprot_id=target.uniprot_id,
            is_ready=not fp_df.empty,
            total_unique_structures=len(fp_df),
            total_mapped_records=len(map_df),
            fingerprint_config=fp_config,
            fingerprints_artifact=ArtifactIntegrityDetail(
                artifact_path=str(fp_path).replace("\\", "/"),
                expected_sha256=expected_fp_sha,
                actual_sha256=actual_fp_sha,
                verified=fp_verified,
                verification_status=fp_status,
            ),
            record_map_artifact=ArtifactIntegrityDetail(
                artifact_path=str(map_path).replace("\\", "/"),
                expected_sha256=expected_map_sha,
                actual_sha256=actual_map_sha,
                verified=map_verified,
                verification_status=map_status,
            ),
            source_dataset_hash_matches_record_map=source_hash_match,
            provenance_note=fp_meta.get("provenance_note"),
        )

    except Exception as exc:
        _handle_similarity_exception(exc, instance, clean_target)


# ---------------------------------------------------------------------------
# Endpoint 4: Default Benchmark Reference Compound
# ---------------------------------------------------------------------------

@router.get(
    "/default-reference",
    response_model=DefaultReferenceResponse,
    summary="Get default benchmark reference compound (Gefitinib)",
)
def get_default_reference(
    request: Request,
    target_id: Optional[str] = Query(default="egfr", description="Target identifier (default: 'egfr')"),
    similarity_service: SimilarityScreeningService = Depends(get_similarity_service),
    visualization_service: MolecularVisualizationService = Depends(get_visualization_service),
) -> DefaultReferenceResponse:
    """
    Retrieve standardized chemical representation, properties, and 2D depiction
    for the platform benchmark reference molecule (Gefitinib, CHEMBL939).
    """
    instance = request.url.path
    clean_target = (target_id or "egfr").strip().lower()

    # Benchmark compound for EGFR
    gefitinib_smiles = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"

    try:
        ref_input = ReferenceCompoundInput(
            smiles=gefitinib_smiles,
            compound_name="Gefitinib",
            target_id=clean_target,
        )
        std_ref = similarity_service.validate_and_standardize_reference(ref_input)

        draw_cfg = MolecularDrawingConfig(
            format=DepictionFormat.SVG,
            width=300,
            height=300,
        )

        depiction = visualization_service.depict_molecule(
            smiles_or_mol=std_ref.standardized_smiles,
            compound_name="Gefitinib",
            structure_hash=std_ref.structure_hash,
            config=draw_cfg,
            raise_on_error=False,
            clean=False,
        )

        return DefaultReferenceResponse(
            target_id=clean_target,
            compound_name="Gefitinib",
            molecule_chembl_id="CHEMBL939",
            reference_compound=std_ref,
            depiction=depiction,
        )
    except Exception as exc:
        _handle_similarity_exception(exc, instance, clean_target)
