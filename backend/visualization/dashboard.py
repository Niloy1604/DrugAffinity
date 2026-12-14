"""Visualization Dashboard Orchestrator (Plan 6.4 v2.1.3)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.screening.models import ProvisionalCandidate, ScreeningResult
from backend.visualization.data_prep import (
    SPLIT_MEMBERSHIP_BLOCKER,
    load_outer_test_data,
    load_persisted_endpoint_reports,
    load_persisted_reliability_bins,
)
from backend.visualization.models import FigureArtifact, VisualizationConfig, VisualizationManifest
from backend.visualization.plots_activity import (
    plot_v1a_outer_test_diagnostics,
    plot_v1b_candidate_potency_ranking,
    plot_v6_applicability_domain,
    plot_v7_experimental_vs_predicted,
)
from backend.visualization.plots_assessment import (
    plot_v2_toxicity_endpoints,
    plot_v3_admet_multidimensional,
    plot_v8_missing_data_heatmap,
    plot_v9_candidate_comparison,
)
from backend.visualization.plots_calibration import (
    plot_v4_calibration_diagnostics,
    plot_v5_metric_forest_comparisons,
)


class VisualizationDashboardService:
    """
    Read-only orchestrator generating Plan 6.4 V1–V10 Matplotlib figures and
    the canonical `visualization_manifest.json`.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self._config = config or VisualizationConfig()

    def generate_dashboard(
        self,
        *,
        screening_result: Optional[ScreeningResult] = None,
        assessments: Optional[List[MultiDimensionalAssessmentResult]] = None,
        reliability_bins_path: Optional[Path] = None,
    ) -> VisualizationManifest:
        """Render V1–V10 figures and write visualization_manifest.json."""
        cfg = self._config
        out_dir = cfg.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        assessment_list = list(assessments or [])

        candidates: List[ProvisionalCandidate] = []
        if screening_result is not None:
            candidates = (
                list(screening_result.prospective_shortlist)
                + list(screening_result.retrospective_outer_test)
                + list(screening_result.borderline_review)
            )

        df_outer, report_outer = load_outer_test_data(
            cfg.outer_test_predictions_path,
            cfg.outer_test_report_path,
        )
        binary_summaries, regression_summaries, missing_eps, op_counts = (
            load_persisted_endpoint_reports(cfg.models_dir)
        )
        rel_bins = load_persisted_reliability_bins(cfg.models_dir, reliability_bins_path)

        ad_section = (report_outer.get("applicability_domain") or {}).get("frozen_thresholds") or {}
        d90_val = float(ad_section.get("d90", 0.36170212765957444))
        d99_val = float(ad_section.get("d99", 0.7097277676950989))

        figures: List[FigureArtifact] = [
            plot_v1a_outer_test_diagnostics(
                df_outer,
                report_outer,
                out_dir / "v1a_egfr_outer_test_diagnostics.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v1b_candidate_potency_ranking(
                screening_result,
                out_dir / "v1b_candidate_potency_ranking.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v2_toxicity_endpoints(
                assessment_list,
                out_dir / "v2_toxicity_endpoints.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v3_admet_multidimensional(
                assessment_list,
                out_dir / "v3_admet_multidimensional.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v4_calibration_diagnostics(
                binary_summaries,
                out_dir / "v4_calibration_diagnostics.png",
                reliability_bins=rel_bins,
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            *plot_v5_metric_forest_comparisons(
                binary_summaries,
                regression_summaries,
                missing_eps,
                out_dir / "v5_binary_metric_forest.png",
                out_dir / "v5_regression_metric_forest.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v6_applicability_domain(
                screening_result,
                assessment_list,
                out_dir / "v6_applicability_domain.png",
                d90=d90_val,
                d99=d99_val,
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v7_experimental_vs_predicted(
                screening_result,
                out_dir / "v7_experimental_vs_predicted.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v8_missing_data_heatmap(
                assessment_list,
                out_dir / "v8_missing_data_heatmap.png",
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
            plot_v9_candidate_comparison(
                candidates,
                assessment_list,
                out_dir / "v9_candidate_comparison.png",
                top_k=cfg.top_k_comparison,
                dpi=cfg.dpi,
                export_svg=cfg.export_svg,
            ),
        ]

        blockers: List[str] = []
        if rel_bins is None:
            blockers.append(SPLIT_MEMBERSHIP_BLOCKER)

        manifest = VisualizationManifest(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            endpoint_operational_counts=op_counts,
            blockers=blockers,
            figures=figures,
        )
        manifest_path = out_dir / "visualization_manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest
