"""FastAPI Router for Plan 6.6 Preclinical Suitability Screening API (v2.1.2)."""

from __future__ import annotations

import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import Response

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.assessment.ranking import build_levels_2_3_4_for_candidates
from backend.assessment.registry import ENDPOINT_OPERATIONAL_STATUS, ENDPOINT_REGISTRY, get_operational_status
from backend.assessment.safety_gate import MultiDimensionalAssessmentService
from backend.ml.inference import BioactivityInferenceService
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus
from backend.reports import CandidateReportService, ReportConfig, ReportManifest
from backend.screening.models import (
    ExperimentalAssayRecord,
    ProvisionalCandidate,
    ScreeningRequest,
    ScreeningResult,
)
from backend.screening.service import (
    DEFAULT_REFERENCE_COMPOUND_ID,
    DEFAULT_REFERENCE_NAME,
    DEFAULT_REFERENCE_SMILES,
    InvalidReferenceSmilesError,
    TargetScreeningService,
)
from backend.screening.target_resolver import TargetResolver, UnsupportedTargetError
from backend.visualization import VisualizationConfig, VisualizationDashboardService, VisualizationManifest
from backend.api.schemas.screening import (
    DeduplicatedCandidateItem,
    PaginatedCandidatesResponse,
    RunStatusValue,
    ScreeningRunAcceptedResponse,
    ScreeningRunApiRequest,
    ScreeningRunStatusResponse,
    ScreeningSummaryResponse,
    ScreeningTargetsResponse,
    ScreeningVisualizationsResponse,
    VisualizationFigureItem,
)
from backend.api.schemas.similarity import ProblemDetail

router = APIRouter(prefix="/screening", tags=["Screening (Plan 6.6)"])

MAX_WORKERS: int = 2
MAX_QUEUED_JOBS: int = 2
MAX_ACTIVE_JOBS: int = MAX_WORKERS + MAX_QUEUED_JOBS  # 2 running + 2 queued
MAX_RETAINED_TERMINAL_RUNS: int = 25
ALLOWED_FIGURE_IDS = frozenset(
    {"V1a", "V1b", "V2", "V3", "V4", "V5_binary", "V5_regression", "V6", "V7", "V8", "V9"}
)

_worker_local = threading.local()


def _problem_exception(
    status: int,
    title: str,
    detail: str,
    code: str,
    instance: str,
) -> HTTPException:
    problem = ProblemDetail(
        type=f"https://drugaffinity.org/errors/{code.lower().replace('_', '-')}",
        title=title,
        status=status,
        detail=detail,
        instance=instance,
        code=code,
    )
    return HTTPException(status_code=status, detail=problem.model_dump())


def _validate_uuid4(screening_id: str, instance: str) -> str:
    try:
        parsed = uuid.UUID(screening_id, version=4)
    except ValueError as exc:
        raise _problem_exception(
            422,
            "Invalid Screening Identifier",
            "screening_id must be a valid UUID4 string.",
            "INVALID_SCREENING_ID",
            instance,
        ) from exc
    if str(parsed) != screening_id.lower():
        raise _problem_exception(
            422,
            "Invalid Screening Identifier",
            "screening_id must be a canonical UUID4 string.",
            "INVALID_SCREENING_ID",
            instance,
        )
    return str(parsed)


def _get_worker_services(workspace_root: Path) -> Tuple[TargetScreeningService, MultiDimensionalAssessmentService]:
    """Lazily initialize per-worker read-only service instances (never shared across threads)."""
    if not hasattr(_worker_local, "screening_svc"):
        _worker_local.screening_svc = TargetScreeningService()
    if not hasattr(_worker_local, "assessment_svc"):
        _worker_local.assessment_svc = MultiDimensionalAssessmentService(
            workspace_root=workspace_root,
            models_dir=workspace_root / "models" / "assessment",
        )
    return _worker_local.screening_svc, _worker_local.assessment_svc


def _deduplicate_candidates(
    screening_res: ScreeningResult,
) -> Tuple[List[ProvisionalCandidate], Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Deduplicate candidates strictly by stereochemistry-aware `structure_hash`
    across `prospective_shortlist`, `retrospective_outer_test`, and `borderline_review`.
    Preserves all associated compound IDs, source cohorts, and experimental records.
    """
    ordered: List[ProvisionalCandidate] = []
    by_hash: Dict[str, ProvisionalCandidate] = {}
    cohorts_by_hash: Dict[str, List[str]] = {}
    conflicts_by_hash: Dict[str, List[str]] = {}
    exp_keys_by_hash: Dict[str, set[Tuple[Any, ...]]] = {}

    sources = [
        ("prospective_shortlist", screening_res.prospective_shortlist),
        ("retrospective_outer_test", screening_res.retrospective_outer_test),
        ("borderline_review", screening_res.borderline_review),
    ]

    for cohort_label, cand_list in sources:
        for cand in cand_list:
            sh = cand.structure_hash
            if sh not in by_hash:
                copy_cand = cand.model_copy(deep=True)
                if copy_cand.primary_compound_id and copy_cand.primary_compound_id not in copy_cand.associated_compound_ids:
                    copy_cand.associated_compound_ids.insert(0, copy_cand.primary_compound_id)
                by_hash[sh] = copy_cand
                ordered.append(copy_cand)
                cohorts_by_hash[sh] = [cohort_label]
                conflicts_by_hash[sh] = []
                exp_keys_by_hash[sh] = {
                    (r.source_dataset, r.source_record_id, r.experimental_pic50, r.original_smiles)
                    for r in copy_cand.experimental_records
                }
            else:
                existing = by_hash[sh]
                if cohort_label not in cohorts_by_hash[sh]:
                    cohorts_by_hash[sh].append(cohort_label)
                for cid in [cand.primary_compound_id, *cand.associated_compound_ids]:
                    if cid and cid not in existing.associated_compound_ids:
                        existing.associated_compound_ids.append(cid)
                for rec in cand.experimental_records:
                    key = (rec.source_dataset, rec.source_record_id, rec.experimental_pic50, rec.original_smiles)
                    if key not in exp_keys_by_hash[sh]:
                        exp_keys_by_hash[sh].add(key)
                        existing.experimental_records.append(rec)
                if cand.ad_status and existing.ad_status and cand.ad_status != existing.ad_status:
                    msg = f"ad_status conflict across {cohort_label}: {existing.ad_status} vs {cand.ad_status}"
                    if msg not in conflicts_by_hash[sh]:
                        conflicts_by_hash[sh].append(msg)
                if cand.prediction_context != existing.prediction_context:
                    msg = (
                        f"prediction_context conflict across {cohort_label}: "
                        f"{existing.prediction_context} vs {cand.prediction_context}"
                    )
                    if msg not in conflicts_by_hash[sh]:
                        conflicts_by_hash[sh].append(msg)

    return ordered, cohorts_by_hash, conflicts_by_hash


@dataclass
class _RunRecord:
    screening_id: str
    request: ScreeningRunApiRequest
    run_dir: Path
    status: RunStatusValue = "QUEUED"
    progress_stage: str = "QUEUED"
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at_utc: Optional[str] = None
    completed_at_utc: Optional[str] = None
    raw_input_count: Optional[int] = None
    unique_candidate_count: Optional[int] = None
    error_summary: Optional[str] = None
    screening_result: Optional[ScreeningResult] = None
    dedup_candidates: List[ProvisionalCandidate] = field(default_factory=list)
    items: List[DeduplicatedCandidateItem] = field(default_factory=list)
    items_by_lookup: Dict[str, DeduplicatedCandidateItem] = field(default_factory=dict)
    vis_manifest: Optional[VisualizationManifest] = None
    report_manifest: Optional[ReportManifest] = None
    svg_paths_by_index: Dict[int, Path] = field(default_factory=dict)
    png_paths_by_index: Dict[int, Path] = field(default_factory=dict)
    figure_paths_by_id: Dict[str, Path] = field(default_factory=dict)
    active_downloads: int = 0


class ScreeningRunStore:
    """Thread-safe bounded job admission, run-scoped isolation, and retention store."""

    def __init__(
        self,
        *,
        workspace_root: Optional[Path] = None,
        runs_root: Optional[Path] = None,
        max_workers: int = MAX_WORKERS,
        max_active_jobs: int = MAX_ACTIVE_JOBS,
        max_retained_runs: int = MAX_RETAINED_TERMINAL_RUNS,
    ) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent.parent).resolve()
        self._runs_root = (runs_root or (self._root / "outputs" / "egfr" / "runs")).resolve()
        self._runs_root.mkdir(parents=True, exist_ok=True)
        self._max_active_jobs = max_active_jobs
        self._max_retained_runs = max_retained_runs
        self._lock = threading.Lock()
        self._runs: Dict[str, _RunRecord] = {}
        self._terminal_order: List[str] = []
        self._active_ids: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="screening")

    def submit_run(self, req: ScreeningRunApiRequest, instance: str) -> _RunRecord:
        screening_id = str(uuid.uuid4())
        run_dir = (self._runs_root / screening_id).resolve()

        with self._lock:
            if len(self._active_ids) >= self._max_active_jobs:
                raise _problem_exception(
                    429,
                    "Screening Queue Full",
                    f"Maximum active/queued screening capacity ({self._max_active_jobs}) reached. Retry later.",
                    "SCREENING_QUEUE_FULL",
                    instance,
                )
            rec = _RunRecord(screening_id=screening_id, request=req, run_dir=run_dir)
            self._runs[screening_id] = rec
            self._active_ids.add(screening_id)

        try:
            self._executor.submit(self._execute_run, screening_id)
        except Exception as exc:
            with self._lock:
                self._active_ids.discard(screening_id)
                rec.status = "FAILED"
                rec.progress_stage = "SUBMISSION_FAILED"
                rec.completed_at_utc = datetime.now(timezone.utc).isoformat()
                rec.error_summary = "Failed to enqueue screening task."
                self._terminal_order.append(screening_id)
                self._evict_terminal_runs_locked()
            raise _problem_exception(
                503,
                "Screening Queue Unavailable",
                "Failed to schedule screening execution.",
                "SCREENING_SUBMISSION_FAILED",
                instance,
            ) from exc

        return rec

    def _execute_run(self, screening_id: str) -> None:
        with self._lock:
            rec = self._runs.get(screening_id)
            if rec is None:
                self._active_ids.discard(screening_id)
                return
            rec.status = "RUNNING"
            rec.progress_stage = "SCREENING"
            rec.started_at_utc = datetime.now(timezone.utc).isoformat()
            req = rec.request
            run_dir = rec.run_dir

        try:
            screening_svc, assess_svc = _get_worker_services(self._root)
            if req.mode == "prospective":
                cand_dicts = [
                    {"compound_id": c.compound_id, "smiles": c.smiles}
                    for c in (req.candidates or [])
                ]
                s_res = screening_svc.screen_prospective(
                    ScreeningRequest(
                        target_name=req.target_name,
                        candidates=cand_dicts,
                        top_n=req.top_n,
                        min_predicted_pic50=req.min_predicted_pic50,
                        include_borderline=req.include_borderline,
                        reference_smiles=req.reference_smiles,
                    )
                )
            else:
                s_res = screening_svc.audit_retrospective_t001(
                    target_name=req.target_name,
                    top_n=req.top_n,
                    min_predicted_pic50=req.min_predicted_pic50,
                    include_borderline=req.include_borderline,
                    reference_smiles=req.reference_smiles,
                )

            dedup_cands, cohorts_map, conflicts_map = _deduplicate_candidates(s_res)
            with self._lock:
                rec.progress_stage = "ASSESSING"
                rec.raw_input_count = s_res.summary.total_submitted_or_loaded
                rec.unique_candidate_count = len(dedup_cands)

            assessments: List[MultiDimensionalAssessmentResult] = [
                assess_svc.assess_compound(
                    standardized_smiles=c.standardized_smiles,
                    structure_hash=c.structure_hash,
                )
                for c in dedup_cands
            ]
            assess_by_hash = {a.structure_hash: a for a in assessments}
            l234_by_hash = build_levels_2_3_4_for_candidates(dedup_cands, assessments)

            with self._lock:
                rec.progress_stage = "VISUALIZING"
            vis_dir = run_dir / "visualizations"
            vis_manifest = VisualizationDashboardService(
                config=VisualizationConfig(
                    output_dir=vis_dir,
                    dpi=150,
                    models_dir=self._root / "models" / "assessment",
                    outer_test_predictions_path=self._root / "data" / "predictions" / "egfr" / "outer_test_predictions.csv",
                    outer_test_report_path=self._root / "data" / "predictions" / "egfr" / "outer_test_evaluation_report.json",
                )
            ).generate_dashboard(screening_result=s_res, assessments=assessments)

            with self._lock:
                rec.progress_stage = "REPORTING"
            rep_dir = run_dir / "reports"
            rep_manifest = CandidateReportService(
                config=ReportConfig(
                    output_dir=rep_dir,
                    visualization_manifest_path=vis_dir / "visualization_manifest.json",
                    dpi=150,
                )
            ).generate_reports(
                screening_result=s_res,
                candidates=dedup_cands,
                assessments=assessments,
            )

            struct_by_idx = {s.candidate_index: s for s in rep_manifest.individual_structures}
            items: List[DeduplicatedCandidateItem] = []
            lookup: Dict[str, DeduplicatedCandidateItem] = {}
            svg_paths: Dict[int, Path] = {}
            png_paths: Dict[int, Path] = {}

            for idx, cand in enumerate(dedup_cands, start=1):
                st = struct_by_idx.get(idx)
                assess = assess_by_hash.get(cand.structure_hash)
                cid_key = cand.primary_compound_id or cand.structure_hash
                dep_status = st.depiction_status if st else "ERROR"
                if st and st.svg_path:
                    svg_paths[idx] = Path(st.svg_path)
                if st and st.png_path:
                    png_paths[idx] = Path(st.png_path)

                svg_url = (
                    f"/api/screening/{screening_id}/structures/{cid_key}?format=svg"
                    if dep_status == "SUCCESS" and idx in svg_paths
                    else None
                )
                png_url = (
                    f"/api/screening/{screening_id}/structures/{cid_key}?format=png"
                    if dep_status == "SUCCESS" and idx in png_paths
                    else None
                )

                item = DeduplicatedCandidateItem(
                    candidate_index=idx,
                    provisional_rank=cand.provisional_rank,
                    primary_compound_id=cand.primary_compound_id,
                    associated_compound_ids=list(cand.associated_compound_ids),
                    source_cohorts=list(cohorts_map.get(cand.structure_hash, [])),
                    classification_conflicts=list(conflicts_map.get(cand.structure_hash, [])),
                    structure_hash=cand.structure_hash,
                    standardized_smiles=cand.standardized_smiles,
                    prediction_context=cand.prediction_context,
                    is_in_sample_prediction=cand.is_in_sample_prediction,
                    predicted_pIC50=cand.predicted_pIC50,
                    estimated_ic50_nM=cand.estimated_ic50_nM,
                    ad_distance=cand.ad_distance,
                    ad_status=cand.ad_status,
                    ensemble_disagreement=cand.ensemble_disagreement,
                    tanimoto_similarity_to_reference=cand.tanimoto_similarity_to_reference,
                    experimental_egfr_records=list(cand.experimental_records),
                    has_conflicting_experimental_assays=cand.has_conflicting_experimental_assays,
                    molecular_properties=assess.molecular_properties if assess else None,
                    mandatory_toxicity=list(assess.mandatory_toxicity) if assess else [],
                    tox21_pathway_alerts=list(assess.tox21_pathway_alerts) if assess else [],
                    admet_developability_state=(
                        assess.admet_developability.developability_state if assess else None
                    ),
                    admet_endpoints=list(assess.admet_developability.endpoints) if assess else [],
                    depiction_status=dep_status,
                    structure_svg_url=svg_url,
                    structure_png_url=png_url,
                    level2_ranks=(l234_by_hash.get(cand.structure_hash) or {}).get("level2_ranks"),
                    level3_summary=(l234_by_hash.get(cand.structure_hash) or {}).get("level3_summary"),
                    level4_endpoints=(l234_by_hash.get(cand.structure_hash) or {}).get("level4_endpoints", []),
                )
                items.append(item)
                for alias in [cand.structure_hash, cand.primary_compound_id, *cand.associated_compound_ids]:
                    if alias and alias not in lookup:
                        lookup[alias] = item

            fig_paths = {f.figure_id: Path(f.file_path) for f in vis_manifest.figures}

            with self._lock:
                rec.screening_result = s_res
                rec.dedup_candidates = dedup_cands
                rec.items = items
                rec.items_by_lookup = lookup
                rec.vis_manifest = vis_manifest
                rec.report_manifest = rep_manifest
                rec.svg_paths_by_index = svg_paths
                rec.png_paths_by_index = png_paths
                rec.figure_paths_by_id = fig_paths
                rec.status = "COMPLETED"
                rec.progress_stage = "COMPLETED"
                rec.completed_at_utc = datetime.now(timezone.utc).isoformat()
                self._terminal_order.append(screening_id)
                self._evict_terminal_runs_locked()

        except Exception as exc:
            with self._lock:
                rec.status = "FAILED"
                rec.progress_stage = "FAILED"
                rec.completed_at_utc = datetime.now(timezone.utc).isoformat()
                rec.error_summary = f"Screening execution failed ({type(exc).__name__})."
                self._terminal_order.append(screening_id)
                self._evict_terminal_runs_locked()
        finally:
            with self._lock:
                self._active_ids.discard(screening_id)

    def _evict_terminal_runs_locked(self) -> None:
        """Evict oldest terminal runs beyond retention cap, skipping any with active downloads."""
        if len(self._terminal_order) <= self._max_retained_runs:
            return
        cutoff = len(self._terminal_order) - self._max_retained_runs
        remaining: List[str] = []
        for idx, sid in enumerate(self._terminal_order):
            rec = self._runs.get(sid)
            if rec is None:
                continue
            if idx < cutoff and rec.active_downloads == 0 and sid not in self._active_ids:
                shutil.rmtree(rec.run_dir, ignore_errors=True)
                self._runs.pop(sid, None)
            else:
                remaining.append(sid)
        self._terminal_order = remaining

    def get_run(self, screening_id: str, instance: str) -> _RunRecord:
        sid = _validate_uuid4(screening_id, instance)
        with self._lock:
            rec = self._runs.get(sid)
            if rec is None:
                raise _problem_exception(
                    404,
                    "Screening Run Not Found",
                    f"No screening run found for '{sid}'.",
                    "RUN_NOT_FOUND",
                    instance,
                )
            return rec

    def get_completed_run(self, screening_id: str, instance: str, *, pin_download: bool = False) -> _RunRecord:
        sid = _validate_uuid4(screening_id, instance)
        with self._lock:
            rec = self._runs.get(sid)
            if rec is None:
                raise _problem_exception(
                    404,
                    "Screening Run Not Found",
                    f"No screening run found for '{sid}'.",
                    "RUN_NOT_FOUND",
                    instance,
                )
            if rec.status in ("QUEUED", "RUNNING"):
                raise _problem_exception(
                    409,
                    "Screening Run Not Completed",
                    f"Screening run '{sid}' is currently {rec.status}.",
                    "RUN_NOT_COMPLETED",
                    instance,
                )
            if rec.status == "FAILED":
                raise _problem_exception(
                    409,
                    "Screening Run Failed",
                    rec.error_summary or "Screening run failed.",
                    "RUN_FAILED",
                    instance,
                )
            if pin_download:
                rec.active_downloads += 1
            return rec

    def release_download(self, screening_id: str) -> None:
        with self._lock:
            rec = self._runs.get(screening_id)
            if rec is not None:
                rec.active_downloads = max(0, rec.active_downloads - 1)
                self._evict_terminal_runs_locked()


_DEFAULT_STORE = ScreeningRunStore()


def get_screening_store() -> ScreeningRunStore:
    return _DEFAULT_STORE


@router.get("/targets", response_model=ScreeningTargetsResponse)
def get_screening_targets() -> ScreeningTargetsResponse:
    resolver = TargetResolver()
    meta = resolver.resolve("egfr", model_artifact_sha256="", manifest_sha256="")
    counts = {
        "RETAIN_PROMOTED": 0,
        "INFORMATIONAL_REVIEW_ONLY": 0,
        "EXPERIMENTAL_LOOKUP_ONLY": 0,
    }
    statuses: Dict[str, str] = {}
    for ep_id in ENDPOINT_REGISTRY:
        st = get_operational_status(ep_id)
        statuses[ep_id] = st
        counts[st] = counts.get(st, 0) + 1
    return ScreeningTargetsResponse(
        supported_targets=[meta],
        default_reference={
            "compound_id": DEFAULT_REFERENCE_COMPOUND_ID,
            "name": DEFAULT_REFERENCE_NAME,
            "smiles": DEFAULT_REFERENCE_SMILES,
        },
        endpoint_operational_counts=counts,
        endpoint_operational_statuses=statuses,
    )


@router.post("/run", status_code=202, response_model=ScreeningRunAcceptedResponse)
def start_screening_run(payload: ScreeningRunApiRequest) -> ScreeningRunAcceptedResponse:
    instance = "/api/screening/run"
    try:
        TargetResolver().resolve(
            payload.target_name,
            model_artifact_sha256="",
            manifest_sha256="",
        )
    except UnsupportedTargetError as exc:
        raise _problem_exception(404, "Unsupported Target", str(exc), "UNSUPPORTED_TARGET", instance) from exc

    if payload.reference_smiles is not None:
        cleaned = MolecularCleaner().clean_smiles(payload.reference_smiles)
        if cleaned.status != StandardizationStatus.SUCCESS or not cleaned.canonical_smiles:
            raise _problem_exception(
                400,
                "Invalid Reference SMILES",
                "Supplied reference_smiles could not be standardized.",
                "INVALID_REFERENCE_SMILES",
                instance,
            )

    root = Path(__file__).resolve().parent.parent.parent.parent
    try:
        BioactivityInferenceService(workspace_root=root)
        if not (root / "models" / "assessment").exists():
            raise FileNotFoundError("Assessment models directory missing.")
    except Exception as exc:
        raise _problem_exception(
            503,
            "Model Integrity Unavailable",
            "Required model or assessment artifacts failed integrity verification.",
            "MODEL_INTEGRITY_ERROR",
            instance,
        ) from exc

    rec = get_screening_store().submit_run(payload, instance)
    return ScreeningRunAcceptedResponse(
        screening_id=rec.screening_id,
        status=rec.status,
        status_url=f"/api/screening/{rec.screening_id}/status",
    )


@router.get("/{screening_id}/status", response_model=ScreeningRunStatusResponse)
def get_screening_status(screening_id: str) -> ScreeningRunStatusResponse:
    rec = get_screening_store().get_run(screening_id, f"/api/screening/{screening_id}/status")
    return ScreeningRunStatusResponse(
        screening_id=rec.screening_id,
        status=rec.status,
        progress_stage=rec.progress_stage,
        created_at_utc=rec.created_at_utc,
        started_at_utc=rec.started_at_utc,
        completed_at_utc=rec.completed_at_utc,
        raw_input_count=rec.raw_input_count,
        unique_candidate_count=rec.unique_candidate_count,
        error_summary=rec.error_summary,
    )


@router.get("/{screening_id}/summary", response_model=ScreeningSummaryResponse)
def get_screening_summary(screening_id: str) -> ScreeningSummaryResponse:
    rec = get_screening_store().get_completed_run(
        screening_id, f"/api/screening/{screening_id}/summary"
    )
    assert rec.screening_result is not None and rec.report_manifest is not None
    return ScreeningSummaryResponse(
        screening_id=rec.screening_id,
        mode=rec.screening_result.summary.mode,
        raw_input_count=rec.raw_input_count or 0,
        unique_candidate_count=rec.unique_candidate_count or 0,
        failed_input_count=rec.screening_result.summary.failed,
        historical_overlap_count=rec.screening_result.summary.historical_overlap_count,
        target_metadata=rec.screening_result.summary.target_metadata,
        reference_metadata=rec.screening_result.summary.reference_metadata,
        endpoint_operational_counts=rec.report_manifest.endpoint_operational_counts,
        candidate_accounting=rec.report_manifest.candidate_accounting,
        blockers=rec.report_manifest.blockers,
    )


@router.get("/{screening_id}/candidates", response_model=PaginatedCandidatesResponse)
def get_screening_candidates(
    screening_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PaginatedCandidatesResponse:
    rec = get_screening_store().get_completed_run(
        screening_id, f"/api/screening/{screening_id}/candidates"
    )
    total = len(rec.items)
    sliced = rec.items[offset : offset + limit]
    return PaginatedCandidatesResponse(
        screening_id=rec.screening_id,
        total=total,
        limit=limit,
        offset=offset,
        items=sliced,
    )


@router.get("/{screening_id}/candidates/{compound_id}", response_model=DeduplicatedCandidateItem)
def get_screening_candidate_detail(screening_id: str, compound_id: str) -> DeduplicatedCandidateItem:
    instance = f"/api/screening/{screening_id}/candidates/{compound_id}"
    rec = get_screening_store().get_completed_run(screening_id, instance)
    item = rec.items_by_lookup.get(compound_id)
    if item is None:
        raise _problem_exception(
            404,
            "Candidate Not Found",
            f"Candidate '{compound_id}' not found in screening run.",
            "CANDIDATE_NOT_FOUND",
            instance,
        )
    return item


@router.get("/{screening_id}/structures/{compound_id}")
def get_candidate_structure(
    screening_id: str,
    compound_id: str,
    background_tasks: BackgroundTasks,
    format: str = Query(default="svg", pattern="^(svg|png)$"),
) -> Response:
    instance = f"/api/screening/{screening_id}/structures/{compound_id}"
    store = get_screening_store()
    rec = store.get_completed_run(screening_id, instance, pin_download=True)
    try:
        item = rec.items_by_lookup.get(compound_id)
        if item is None:
            raise _problem_exception(
                404,
                "Candidate Not Found",
                f"Candidate '{compound_id}' not found in screening run.",
                "CANDIDATE_NOT_FOUND",
                instance,
            )
        if item.depiction_status != "SUCCESS":
            raise _problem_exception(
                422,
                "Structure Depiction Unavailable",
                "2D structure depiction failed for this candidate.",
                "DEPICTION_UNAVAILABLE",
                instance,
            )
        path_map = rec.svg_paths_by_index if format == "svg" else rec.png_paths_by_index
        fpath = path_map.get(item.candidate_index)
        if fpath is None or not fpath.exists():
            raise _problem_exception(
                404,
                "Structure Image Not Found",
                "Requested structure image is unavailable.",
                "STRUCTURE_NOT_FOUND",
                instance,
            )
        data = fpath.read_bytes()
        media = "image/svg+xml" if format == "svg" else "image/png"
        return Response(content=data, media_type=media)
    finally:
        background_tasks.add_task(store.release_download, rec.screening_id)


@router.get("/{screening_id}/visualizations", response_model=ScreeningVisualizationsResponse)
def get_screening_visualizations(screening_id: str) -> ScreeningVisualizationsResponse:
    rec = get_screening_store().get_completed_run(
        screening_id, f"/api/screening/{screening_id}/visualizations"
    )
    assert rec.vis_manifest is not None
    items = [
        VisualizationFigureItem(
            figure_id=f.figure_id,
            title=f.title,
            sha256=f.sha256,
            width_px=f.width_px,
            height_px=f.height_px,
            sample_counts=f.sample_counts,
            blockers=f.blockers,
            image_url=f"/api/screening/{rec.screening_id}/visualizations/{f.figure_id}",
        )
        for f in rec.vis_manifest.figures
    ]
    return ScreeningVisualizationsResponse(
        screening_id=rec.screening_id,
        plan_version=rec.vis_manifest.plan_version,
        blockers=rec.vis_manifest.blockers,
        figures=items,
    )


@router.get("/{screening_id}/visualizations/{figure_id}")
def get_screening_visualization_image(
    screening_id: str,
    figure_id: str,
    background_tasks: BackgroundTasks,
) -> Response:
    instance = f"/api/screening/{screening_id}/visualizations/{figure_id}"
    if figure_id not in ALLOWED_FIGURE_IDS:
        raise _problem_exception(
            404,
            "Visualization Figure Not Found",
            f"Unknown figure_id '{figure_id}'.",
            "FIGURE_NOT_FOUND",
            instance,
        )
    store = get_screening_store()
    rec = store.get_completed_run(screening_id, instance, pin_download=True)
    try:
        fpath = rec.figure_paths_by_id.get(figure_id)
        if fpath is None or not fpath.exists():
            raise _problem_exception(
                404,
                "Visualization Figure Unavailable",
                f"Figure '{figure_id}' is not available for this run.",
                "FIGURE_NOT_FOUND",
                instance,
            )
        return Response(content=fpath.read_bytes(), media_type="image/png")
    finally:
        background_tasks.add_task(store.release_download, rec.screening_id)


def _export_artifact_bytes(
    screening_id: str,
    filename: str,
    media_type: str,
    background_tasks: BackgroundTasks,
) -> Response:
    instance = f"/api/screening/{screening_id}/export/{filename.split('.')[-1]}"
    store = get_screening_store()
    rec = store.get_completed_run(screening_id, instance, pin_download=True)
    try:
        fpath = rec.run_dir / "reports" / filename
        if not fpath.exists():
            raise _problem_exception(
                404,
                "Export Artifact Not Found",
                f"Export file '{filename}' is not available.",
                "EXPORT_NOT_FOUND",
                instance,
            )
        return Response(
            content=fpath.read_bytes(),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    finally:
        background_tasks.add_task(store.release_download, rec.screening_id)


@router.get("/{screening_id}/export/csv")
def export_screening_csv(screening_id: str, background_tasks: BackgroundTasks) -> Response:
    return _export_artifact_bytes(screening_id, "candidates_report.csv", "text/csv", background_tasks)


@router.get("/{screening_id}/export/json")
def export_screening_json(screening_id: str, background_tasks: BackgroundTasks) -> Response:
    return _export_artifact_bytes(
        screening_id, "candidates_report.json", "application/json", background_tasks
    )


@router.get("/{screening_id}/export/pdf")
def export_screening_pdf(screening_id: str, background_tasks: BackgroundTasks) -> Response:
    return _export_artifact_bytes(
        screening_id, "screening_report.pdf", "application/pdf", background_tasks
    )
