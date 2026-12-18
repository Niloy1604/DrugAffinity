"""Probability Calibration & Metric Forest Comparison Plots (V4, V5)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from backend.visualization.data_prep import SPLIT_MEMBERSHIP_BLOCKER
from backend.visualization.models import (
    CalibrationSummaryRecord,
    FigureArtifact,
    RegressionSummaryRecord,
    ReliabilityBinPoint,
)
from backend.visualization.style import (
    PALETTE,
    add_scientific_footer,
    configure_matplotlib_defaults,
    save_figure,
)


def _status_color(rec: CalibrationSummaryRecord) -> str:
    if rec.is_blocked_audit_only:
        return PALETTE["purple"]
    if rec.operational_status == "RETAIN_PROMOTED":
        return PALETTE["green"]
    return PALETTE["sky"]


def _endpoint_label(rec: CalibrationSummaryRecord) -> str:
    if rec.is_blocked_audit_only:
        return f"{rec.endpoint_id} [BLOCKED / AUDIT ONLY]"
    if rec.operational_status == "INFORMATIONAL_REVIEW_ONLY":
        return f"{rec.endpoint_id} [INFO_REVIEW]"
    return f"{rec.endpoint_id} [PROMOTED]"


def plot_v4_calibration_diagnostics(
    binary_summaries: List[CalibrationSummaryRecord],
    output_path: Path,
    *,
    reliability_bins: Optional[Dict[str, List[ReliabilityBinPoint]]] = None,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """
    V4: Persisted held_out_test Calibration Summary Diagnostics (ECE, Brier, Log-Loss
    with 95% scaffold-bootstrap CIs). Bin-by-bin reliability curves are BLOCKED unless
    explicitly persisted reliability-bin artifacts are supplied (never regenerates splits).
    """
    configure_matplotlib_defaults()
    blockers: List[str] = []
    if reliability_bins is None:
        blockers.append(SPLIT_MEMBERSHIP_BLOCKER)

    has_bins = bool(reliability_bins)
    n_cols = 4 if has_bins else 3
    fig_w = 19.0 if has_bins else 15.5
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(fig_w, max(6.0, 0.42 * max(len(binary_summaries), 4) + 2.2)),
        sharey=False,
        constrained_layout=True,
    )
    summary_axes = axes[:3]

    if not binary_summaries:
        for ax in axes:
            ax.text(0.5, 0.5, "No persisted calibration reports found.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        y_pos = np.arange(len(binary_summaries))
        labels = [_endpoint_label(r) for r in binary_summaries]
        colors = [_status_color(r) for r in binary_summaries]

        specs = [
            (summary_axes[0], "ece", "ece_ci_low", "ece_ci_high", None, "ECE (10 bins; lower is better)"),
            (summary_axes[1], "brier_score", "brier_ci_low", "brier_ci_high", "dummy_brier_score", "Brier Score (lower is better)"),
            (summary_axes[2], "log_loss", "log_loss_ci_low", "log_loss_ci_high", None, "Log-Loss (lower is better)"),
        ]

        for ax, val_k, lo_k, hi_k, base_k, title in specs:
            for idx, rec in enumerate(binary_summaries):
                val = getattr(rec, val_k)
                lo = getattr(rec, lo_k)
                hi = getattr(rec, hi_k)
                if val is None:
                    continue
                xerr = None
                if lo is not None and hi is not None:
                    xerr = [[max(0.0, val - lo)], [max(0.0, hi - val)]]
                ax.errorbar(
                    val,
                    idx,
                    xerr=xerr,
                    fmt="o",
                    color=colors[idx],
                    ecolor=colors[idx],
                    elinewidth=1.4,
                    capsize=3,
                    markersize=5.5,
                )
                if base_k is not None:
                    b_val = getattr(rec, base_k)
                    if b_val is not None:
                        ax.scatter(b_val, idx, marker="D", color=PALETTE["black"], s=26, zorder=5, label="Prior Baseline" if idx == 0 else None)
            ax.set_title(title)
            ax.set_xlabel("Held-Out Test Metric (95% Bootstrap CI)")

        summary_axes[0].set_yticks(y_pos)
        summary_axes[0].set_yticklabels(labels, fontsize=9.0)
        summary_axes[0].invert_yaxis()
        for ax in summary_axes[1:]:
            ax.set_yticks(y_pos)
            ax.set_yticklabels([])
            ax.invert_yaxis()
        if any(r.dummy_brier_score is not None for r in binary_summaries):
            summary_axes[1].legend(loc="lower right", fontsize=8.5)

        if has_bins and reliability_bins is not None:
            ax_rel = axes[3]
            ax_rel.plot([0, 1], [0, 1], "--", color=PALETTE["black"], linewidth=1.2, label="Perfect Calibration")
            curve_colors = [PALETTE["blue"], PALETTE["green"], PALETTE["vermillion"], PALETTE["purple"], PALETTE["orange"], PALETTE["sky"]]
            plotted_eps = 0
            for idx, (ep_id, pts) in enumerate(reliability_bins.items()):
                if not pts or plotted_eps >= 6:
                    continue
                xs = [p.mean_predicted for p in pts]
                ys = [p.fraction_positive for p in pts]
                ax_rel.plot(
                    xs,
                    ys,
                    marker="o",
                    markersize=4,
                    linewidth=1.5,
                    color=curve_colors[idx % len(curve_colors)],
                    label=ep_id.replace("_", " ")[:24],
                    alpha=0.9,
                )
                plotted_eps += 1
            ax_rel.set_xlim(0.0, 1.0)
            ax_rel.set_ylim(0.0, 1.0)
            ax_rel.set_xlabel("Mean Predicted Probability")
            ax_rel.set_ylabel("Empirical Positive Fraction")
            ax_rel.set_title(f"Reliability Curves (Top {plotted_eps} of {len(reliability_bins)} Endpoints)")
            ax_rel.legend(loc="upper left", fontsize=7.5, frameon=True)

    subtitle = (
        "Persisted *.report.json summary mode | Bin-by-bin reliability curves BLOCKED "
        "(no persisted Plan 6.3 split-membership artifact; split_scaffold_disjoint prohibited)"
        if reliability_bins is None
        else "Persisted *.report.json summary + supplied persisted reliability bins"
    )
    fig.suptitle(f"V4 — Calibration Summary Diagnostics ({len(binary_summaries)} binary bundles)\n{subtitle}", fontweight="bold", fontsize=10.0)
    add_scientific_footer(fig, "No universal ECE threshold registered; Tox21_NR-AR-LBD is audit-only (blocked)")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V4",
        title="Probability Calibration Summary Diagnostics (Held-Out Test)",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_binary_bundles": len(binary_summaries)},
        blockers=blockers,
        notes=["Tox21_NR-AR-LBD displayed for historical audit only [EXPERIMENTAL_LOOKUP_ONLY]."],
    )


def plot_v5_metric_forest_comparisons(
    binary_summaries: List[CalibrationSummaryRecord],
    regression_summaries: List[RegressionSummaryRecord],
    missing_bundle_endpoints: List[str],
    output_path_binary: Path,
    output_path_regression: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> List[FigureArtifact]:
    """
    V5: Held-out test metric forest comparisons across 15 persisted binary endpoints
    and ONLY the 2 persisted regression ADMET endpoints (AqSolDB, Caco2).
    """
    configure_matplotlib_defaults()
    artifacts: List[FigureArtifact] = []

    # 1. Binary Forest Plot (15 endpoints)
    fig_b, axes_b = plt.subplots(1, 4, figsize=(17.0, max(5.6, 0.36 * max(len(binary_summaries), 4) + 2.0)), sharey=True, constrained_layout=True)
    if not binary_summaries:
        for ax in axes_b:
            ax.text(0.5, 0.5, "No binary reports found.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        y_pos = np.arange(len(binary_summaries))
        labels = [_endpoint_label(r) for r in binary_summaries]
        colors = [_status_color(r) for r in binary_summaries]
        panel_specs = [
            (axes_b[0], "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", None, 0.5, "ROC-AUC (higher is better)"),
            (axes_b[1], "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "dummy_pr_auc", None, "PR-AUC (higher is better)"),
            (axes_b[2], "brier_score", "brier_ci_low", "brier_ci_high", "dummy_brier_score", None, "Brier (lower is better)"),
            (axes_b[3], "log_loss", "log_loss_ci_low", "log_loss_ci_high", None, None, "Log-Loss (lower is better)"),
        ]
        for ax, vk, lk, hk, bk, const_b, title in panel_specs:
            if const_b is not None:
                ax.axvline(const_b, color=PALETTE["black"], linestyle="--", linewidth=1.0, label="Dummy = 0.5")
            for idx, rec in enumerate(binary_summaries):
                val, lo, hi = getattr(rec, vk), getattr(rec, lk), getattr(rec, hk)
                if val is None:
                    continue
                xerr = [[max(0.0, val - lo)], [max(0.0, hi - val)]] if (lo is not None and hi is not None) else None
                ax.errorbar(val, idx, xerr=xerr, fmt="o", color=colors[idx], ecolor=colors[idx], elinewidth=1.4, capsize=3, markersize=5)
                if bk is not None and getattr(rec, bk) is not None:
                    ax.scatter(getattr(rec, bk), idx, marker="D", color=PALETTE["black"], s=24, zorder=5)
            ax.set_title(title)
            ax.set_xlabel("Value (95% CI)")
        axes_b[0].set_yticks(y_pos)
        axes_b[0].set_yticklabels(labels, fontsize=7.8)
        axes_b[0].invert_yaxis()

    missing_note = f"No persisted model bundle (UNAVAILABLE / Lookup Only): {', '.join(missing_bundle_endpoints)}"
    fig_b.suptitle(f"V5a — Binary Classification Metric Comparisons ({len(binary_summaries)} persisted bundles)", fontweight="bold")
    add_scientific_footer(fig_b, missing_note)
    wb, hb, shab, svgb = save_figure(fig_b, output_path_binary, dpi=dpi, export_svg=export_svg)
    artifacts.append(
        FigureArtifact(
            figure_id="V5_binary",
            title="Binary Endpoints Metric Forest Comparison (15 Persisted Bundles)",
            file_path=str(output_path_binary),
            svg_path=svgb,
            sha256=shab,
            width_px=wb,
            height_px=hb,
            sample_counts={"n_binary_bundles": len(binary_summaries)},
            notes=[missing_note],
        )
    )

    # 2. Regression Forest Plot (ONLY the 2 persisted regression ADMET endpoints)
    fig_r, axes_r = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True, constrained_layout=True)
    if not regression_summaries:
        for ax in axes_r:
            ax.text(0.5, 0.5, "No persisted regression reports found.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        y_pos_r = np.arange(len(regression_summaries))
        labels_r = [f"{r.endpoint_id}\n({r.units})" for r in regression_summaries]
        reg_specs = [
            (axes_r[0], "mae", "mae_ci_low", "mae_ci_high", "dummy_mae", "MAE (lower is better)"),
            (axes_r[1], "r2", "r2_ci_low", "r2_ci_high", None, "R^2 (higher is better)"),
            (axes_r[2], "spearman_rho", "spearman_ci_low", "spearman_ci_high", None, "Spearman rho (higher is better)"),
        ]
        for ax, vk, lk, hk, bk, title in reg_specs:
            for idx, rec in enumerate(regression_summaries):
                val, lo, hi = getattr(rec, vk), getattr(rec, lk), getattr(rec, hk)
                if val is None:
                    continue
                xerr = [[max(0.0, val - lo)], [max(0.0, hi - val)]] if (lo is not None and hi is not None) else None
                ax.errorbar(val, idx, xerr=xerr, fmt="o", color=PALETTE["green"], ecolor=PALETTE["green"], elinewidth=1.6, capsize=3.5, markersize=6)
                if bk is not None and getattr(rec, bk) is not None:
                    ax.scatter(getattr(rec, bk), idx, marker="D", color=PALETTE["black"], s=32, zorder=5, label="Dummy Baseline" if idx == 0 else None)
            ax.set_title(title)
            ax.set_xlabel("Held-Out Test Value (95% CI)")
        axes_r[0].set_yticks(y_pos_r)
        axes_r[0].set_yticklabels(labels_r, fontsize=8.5)
        axes_r[0].invert_yaxis()
        axes_r[0].legend(loc="best", fontsize=7.5)

    fig_r.suptitle(
        f"V5b — Regression ADMET Metric Comparisons ({len(regression_summaries)} Persisted Bundles: AqSolDB & Caco-2 Only)",
        fontweight="bold",
    )
    add_scientific_footer(fig_r, "PPBR, Clearance_hepatocyte, Clearance_microsome remain EXPERIMENTAL_LOOKUP_ONLY / UNAVAILABLE")
    wr, hr, shar, svgr = save_figure(fig_r, output_path_regression, dpi=dpi, export_svg=export_svg)
    artifacts.append(
        FigureArtifact(
            figure_id="V5_regression",
            title="Regression ADMET Metric Forest Comparison (AqSolDB & Caco-2 Only)",
            file_path=str(output_path_regression),
            svg_path=svgr,
            sha256=shar,
            width_px=wr,
            height_px=hr,
            sample_counts={"n_regression_bundles": len(regression_summaries)},
            notes=["PPBR_plasma_protein_binding, Clearance_hepatocyte, and Clearance_microsome remain lookup-only/unavailable."],
        )
    )

    return artifacts
