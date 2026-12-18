"""Candidate Report & Structure Gallery Service Orchestrator (Plan 6.5 v2.1.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.assessment.ranking import build_levels_2_3_4_for_candidates
from backend.assessment.registry import ENDPOINT_REGISTRY, get_operational_status
from backend.reports.models import (
    CandidateAccounting,
    CandidateReportRecord,
    GalleryPageArtifact,
    GalleryTileRecord,
    IndividualStructureArtifact,
    ReportArtifact,
    ReportConfig,
    ReportManifest,
)
from backend.reports.report_generator import (
    CandidateReportExporter,
    clean_obsolete_report_files,
)
from backend.reports.structure_renderer import PaginatedStructureGalleryRenderer
from backend.screening.models import (
    ProvisionalCandidate,
    ReferenceLigandMetadata,
    ResolvedTargetMetadata,
    ScreeningResult,
)


def _operational_counts() -> Dict[str, int]:
    counts = {
        "RETAIN_PROMOTED": 0,
        "INFORMATIONAL_REVIEW_ONLY": 0,
        "EXPERIMENTAL_LOOKUP_ONLY": 0,
    }
    for ep_id in ENDPOINT_REGISTRY:
        st = get_operational_status(ep_id)
        counts[st] = counts.get(st, 0) + 1
    return counts


class CandidateReportService:
    """
    Read-only orchestrator generating Plan 6.5 individual SVG/PNG depictions,
    paginated 2D gallery PNGs, untruncated CSV/JSON reports, multi-page PDF,
    and canonical `report_manifest.json`.
    """

    def __init__(
        self,
        config: Optional[ReportConfig] = None,
        *,
        renderer: Optional[PaginatedStructureGalleryRenderer] = None,
        exporter: Optional[CandidateReportExporter] = None,
    ) -> None:
        self._config = config or ReportConfig()
        self._renderer = renderer or PaginatedStructureGalleryRenderer()
        self._exporter = exporter or CandidateReportExporter()

    def generate_reports(
        self,
        *,
        screening_result: Optional[ScreeningResult] = None,
        candidates: Optional[List[ProvisionalCandidate]] = None,
        assessments: Optional[List[MultiDimensionalAssessmentResult]] = None,
        selection_ordering_override: Optional[str] = None,
        v3_report_context: Optional[Dict[str, Any]] = None,
    ) -> ReportManifest:
        """Build all configured report outputs and write report_manifest.json."""
        cfg = self._config
        out_dir = cfg.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_obsolete_report_files(out_dir)

        target_meta: Optional[ResolvedTargetMetadata] = None
        ref_meta: Optional[ReferenceLigandMetadata] = None
        if candidates is not None:
            supplied = list(candidates)
            selection_ordering = selection_ordering_override or "caller_supplied_order"
        elif screening_result is not None:
            supplied = (
                list(screening_result.prospective_shortlist)
                + list(screening_result.retrospective_outer_test)
                + list(screening_result.borderline_review)
            )
            selection_ordering = selection_ordering_override or "screening_cohort_rank_order"
            target_meta = screening_result.summary.target_metadata
            ref_meta = screening_result.summary.reference_metadata
        else:
            supplied = []
            selection_ordering = selection_ordering_override or "empty_input"

        if cfg.max_candidates is not None and len(supplied) > cfg.max_candidates:
            included = supplied[: cfg.max_candidates]
            excluded = supplied[cfg.max_candidates :]
            accounting = CandidateAccounting(
                total_supplied=len(supplied),
                included=len(included),
                excluded=len(excluded),
                selection_ordering=selection_ordering,
                excluded_candidate_ids=[
                    c.primary_compound_id or c.structure_hash for c in excluded
                ],
                exclusion_reason=f"Explicit max_candidates={cfg.max_candidates} configured by caller.",
            )
        else:
            included = supplied
            accounting = CandidateAccounting(
                total_supplied=len(supplied),
                included=len(included),
                excluded=0,
                selection_ordering=selection_ordering,
                excluded_candidate_ids=[],
                exclusion_reason=None,
            )

        by_hash: Dict[str, MultiDimensionalAssessmentResult] = {
            a.structure_hash: a for a in (assessments or [])
        }
        l234_by_hash = build_levels_2_3_4_for_candidates(included, assessments or [])
        op_counts = _operational_counts()

        tiles: List[GalleryTileRecord] = []
        records: List[CandidateReportRecord] = []

        for idx, cand in enumerate(included, start=1):
            assess = by_hash.get(cand.structure_hash)
            tiles.append(
                GalleryTileRecord(
                    candidate_index=idx,
                    provisional_rank=cand.provisional_rank,
                    compound_id=cand.primary_compound_id,
                    structure_hash=cand.structure_hash,
                    standardized_smiles=cand.standardized_smiles,
                    depiction_status="SUCCESS",
                    predicted_pIC50=cand.predicted_pIC50,
                    estimated_ic50_nM=cand.estimated_ic50_nM,
                    tanimoto_similarity_to_reference=cand.tanimoto_similarity_to_reference,
                    ad_status=cand.ad_status,
                    prediction_context=cand.prediction_context,
                )
            )
            records.append(
                CandidateReportRecord(
                    candidate_index=idx,
                    provisional_rank=cand.provisional_rank,
                    primary_compound_id=cand.primary_compound_id,
                    associated_compound_ids=list(cand.associated_compound_ids),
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
                    reference_compound_id=cand.reference_compound_id,
                    reference_name=cand.reference_name,
                    experimental_egfr_records=list(cand.experimental_records),
                    has_conflicting_experimental_assays=cand.has_conflicting_experimental_assays,
                    molecular_properties=assess.molecular_properties if assess else None,
                    mandatory_toxicity=list(assess.mandatory_toxicity) if assess else [],
                    tox21_pathway_alerts=list(assess.tox21_pathway_alerts) if assess else [],
                    admet_developability_state=(
                        assess.admet_developability.developability_state if assess else None
                    ),
                    admet_endpoints=(
                        list(assess.admet_developability.endpoints) if assess else []
                    ),
                    assessment_available=assess is not None,
                    level2_ranks=(l234_by_hash.get(cand.structure_hash) or {}).get("level2_ranks"),
                    level3_summary=(l234_by_hash.get(cand.structure_hash) or {}).get("level3_summary"),
                    level4_endpoints=(l234_by_hash.get(cand.structure_hash) or {}).get("level4_endpoints", []),
                )
            )

        individual_structures: List[IndividualStructureArtifact] = []
        gallery_pages: List[GalleryPageArtifact] = []
        png_bytes_map: Dict[int, bytes] = {}
        if cfg.export_individual_images or cfg.export_gallery or cfg.export_pdf:
            individual_structures, gallery_pages, png_bytes_map = self._renderer.render_all(
                tiles,
                out_dir,
                cols=cfg.gallery_cols,
                rows=cfg.gallery_rows,
                dpi=cfg.dpi,
                export_individual=cfg.export_individual_images,
                export_gallery=cfg.export_gallery,
            )

        artifacts: List[ReportArtifact] = []
        blockers: List[str] = []
        embedded_figs: List[str] = []

        if cfg.export_pdf:
            pdf_art, embedded_figs, vis_blockers = self._exporter.export_pdf(
                records,
                accounting,
                op_counts,
                gallery_pages,
                png_bytes_map,
                cfg.visualization_manifest_path,
                out_dir / "screening_report.pdf",
                target_metadata=target_meta,
                reference_metadata=ref_meta,
                v3_report_context=v3_report_context,
            )
            artifacts.append(pdf_art)
            blockers.extend(vis_blockers)

        if cfg.export_json:
            artifacts.append(
                self._exporter.export_json(
                    records,
                    accounting,
                    op_counts,
                    blockers,
                    out_dir / "candidates_report.json",
                    target_metadata=target_meta,
                    reference_metadata=ref_meta,
                )
            )

        if cfg.export_csv:
            artifacts.append(
                self._exporter.export_csv(
                    records,
                    out_dir / "candidates_report.csv",
                )
            )

        manifest = ReportManifest(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            endpoint_operational_counts=op_counts,
            candidate_accounting=accounting,
            blockers=blockers,
            embedded_visualization_figures=embedded_figs,
            individual_structures=individual_structures,
            gallery_pages=gallery_pages,
            artifacts=artifacts,
        )
        (out_dir / "report_manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        return manifest
