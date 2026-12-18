"""EGFR Bioactivity, Ranking, AD & Experimental Comparison Plots (V1a, V1b, V6, V7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.screening.models import ProvisionalCandidate, ScreeningResult
from backend.visualization.models import FigureArtifact
from backend.visualization.style import (
    AD_COLORS,
    CONTEXT_COLORS,
    PALETTE,
    add_scientific_footer,
    configure_matplotlib_defaults,
    save_figure,
)


def plot_v1a_outer_test_diagnostics(
    df: pd.DataFrame,
    report: Dict[str, Any],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """V1a: Frozen Phase 4.4 held-out outer_test Predicted vs Experimental pIC50 & residuals."""
    configure_matplotlib_defaults()
    valid = df.dropna(subset=["experimental_pIC50", "predicted_pIC50"]).copy()
    n_excluded = int(len(df) - len(valid))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)

    exp_y = valid["experimental_pIC50"].to_numpy(dtype=float)
    pred_y = valid["predicted_pIC50"].to_numpy(dtype=float)
    resid = pred_y - exp_y

    ax1.scatter(exp_y, pred_y, s=14, alpha=0.45, color=PALETTE["blue"], edgecolors="none")
    lo = float(min(exp_y.min(), pred_y.min()) - 0.3) if len(valid) else 3.0
    hi = float(max(exp_y.max(), pred_y.max()) + 0.3) if len(valid) else 11.5
    ax1.plot([lo, hi], [lo, hi], "--", color=PALETTE["black"], linewidth=1.2, label="1:1 Identity")
    for tier_val, lbl in [(6.0, "pIC50 = 6.0 (1 uM)"), (8.0, "pIC50 = 8.0 (10 nM)")]:
        ax1.axvline(tier_val, color=PALETTE["gray"], linestyle=":", linewidth=0.9)
        ax1.axhline(tier_val, color=PALETTE["gray"], linestyle=":", linewidth=0.9, label=lbl)

    m = report.get("overall_metrics", {})
    cis = report.get("scaffold_bootstrap_95_ci", {})
    mae_w = m.get("mae_w", float("nan"))
    rmse_w = m.get("rmse_w", float("nan"))
    r2_w = m.get("r2_w", float("nan"))
    rho_s = m.get("spearman_rho_s", float("nan"))
    mae_ci = cis.get("mae_w", {})
    ci_lo = mae_ci.get("ci_lower", mae_ci.get("ci_low"))
    ci_hi = mae_ci.get("ci_upper", mae_ci.get("ci_high"))
    ci_avail = mae_ci.get("is_available", True) and ci_lo is not None and ci_hi is not None
    ci_str = f"[{float(ci_lo):.4f}, {float(ci_hi):.4f}]" if ci_avail else "[unavailable]"
    metrics_txt = (
        f"N = {len(valid)} records ({m.get('n_unique_structures', '?')} unique)\n"
        f"MAE_w = {mae_w:.4f} {ci_str} (lower better)\n"
        f"RMSE_w = {rmse_w:.4f} (lower better)\n"
        f"R2_w = {r2_w:.4f} (higher better) | rho_s = {rho_s:.4f}\n"
        f"R2_w = 1 - sum[wi(yi-y_hat)^2]/sum[wi(yi-y_bar_w)^2]"
    )
    ax1.text(
        0.03,
        0.97,
        metrics_txt,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Experimental pIC50 (-log10 M)")
    ax1.set_ylabel("Predicted pIC50 (-log10 M)")
    ax1.set_title("Predicted vs. Experimental pIC50 (Held-Out Outer Test)")
    ax1.legend(loc="lower right", frameon=True)

    ax2.scatter(exp_y, resid, s=14, alpha=0.45, color=PALETTE["vermillion"], edgecolors="none")
    ax2.axhline(0.0, color=PALETTE["black"], linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Experimental pIC50 (-log10 M)")
    ax2.set_ylabel("Residual: Predicted - Experimental (pIC50)")
    ax2.set_title(f"Residual Diagnostics (N = {len(valid)}, excluded = {n_excluded})")

    fig.suptitle("V1a — Frozen Phase 4.4 EGFR Random Forest Outer-Test Evaluation", fontweight="bold")
    add_scientific_footer(fig, "Retrospective held-out scaffold evaluation only")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V1a",
        title="EGFR Outer-Test Predicted vs. Experimental pIC50 & Residuals",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_plotted": int(len(valid)), "n_excluded": n_excluded},
    )


def plot_v1b_candidate_potency_ranking(
    screening_result: Optional[ScreeningResult],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """V1b: Candidate cohort potency & provisional ranking profile separated by context."""
    configure_matplotlib_defaults()
    candidates: List[ProvisionalCandidate] = []
    n_excluded = 0
    if screening_result is not None:
        candidates.extend(screening_result.prospective_shortlist)
        candidates.extend(screening_result.retrospective_outer_test)
        candidates.extend(screening_result.borderline_review)
        n_excluded = len(screening_result.excluded_neither_records) + len(
            screening_result.failed_records
        )

    plotted = [c for c in candidates if c.predicted_pIC50 is not None]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    if not plotted:
        ax.text(
            0.5,
            0.5,
            f"No eligible candidates with predicted pIC50 (N = 0, excluded/failed = {n_excluded}).",
            ha="center",
            va="center",
            fontsize=11,
            color=PALETTE["gray"],
            transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        ordered = sorted(
            plotted,
            key=lambda c: (c.provisional_rank is None, c.provisional_rank or 0, -(c.predicted_pIC50 or 0.0)),
        )
        x_vals = np.arange(1, len(ordered) + 1)
        for ctx in ("PROSPECTIVE_UNSEEN", "HELD_OUT_RETROSPECTIVE", "IN_SAMPLE"):
            idxs = [i for i, c in enumerate(ordered) if c.prediction_context == ctx]
            if not idxs:
                continue
            ax.scatter(
                x_vals[idxs],
                [ordered[i].predicted_pIC50 for i in idxs],
                label=f"{ctx} (n={len(idxs)})",
                color=CONTEXT_COLORS.get(ctx, PALETTE["gray"]),
                s=36,
                alpha=0.85,
            )

        exp_x, exp_y = [], []
        for i, c in enumerate(ordered):
            vals = [r.experimental_pic50 for r in c.experimental_records if r.experimental_pic50 is not None]
            if vals:
                exp_x.append(float(x_vals[i]))
                exp_y.append(float(np.mean(vals)))
        if exp_x:
            ax.scatter(
                exp_x,
                exp_y,
                marker="D",
                facecolors="none",
                edgecolors=PALETTE["black"],
                s=44,
                label=f"Mean Exp. pIC50 Overlay (n={len(exp_x)})",
            )

        ax.axhline(6.0, color=PALETTE["gray"], linestyle="--", linewidth=0.9, label="pIC50 = 6.0 (1 uM)")
        ax.set_xlabel("Provisional Rank / Cohort Order (1 = highest predicted pIC50)")
        ax.set_ylabel("pIC50 (-log10 M)")
        ax.legend(loc="best", frameon=True)
        ax.text(
            0.02,
            0.04,
            f"T001 NEITHER / Dataset Excluded (not in cohort): {n_excluded}",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"),
        )

    ax.set_title("V1b — Candidate Cohort Potency & Provisional Ranking Profile", fontweight="bold")
    add_scientific_footer(fig, "Provisional potency-only ranking; cohorts never mixed")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V1b",
        title="Candidate Cohort Potency & Provisional Ranking Profile",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_plotted": len(plotted), "n_excluded": n_excluded},
    )


def plot_v6_applicability_domain(
    screening_result: Optional[ScreeningResult],
    assessments: Optional[List[MultiDimensionalAssessmentResult]],
    output_path: Path,
    *,
    d90: float = 0.36170212765957444,
    d99: float = 0.7097277676950989,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """
    V6: EGFR applicability-domain distance vs. ensemble_disagreement, plus optional
    separate ADMET AD-distance distributions. NEVER plots residual quantiles vs AD.
    """
    configure_matplotlib_defaults()
    candidates: List[ProvisionalCandidate] = []
    if screening_result is not None:
        candidates = (
            list(screening_result.prospective_shortlist)
            + list(screening_result.retrospective_outer_test)
            + list(screening_result.borderline_review)
        )
    valid = [c for c in candidates if c.ad_distance is not None]

    has_admet_ad = False
    admet_dists: Dict[str, List[float]] = {"AqSolDB_aqueous_solubility": [], "Caco2_permeability": []}
    if assessments:
        for res in assessments:
            for ep in res.admet_developability.endpoints:
                if ep.endpoint_id in admet_dists and ep.ad_distance is not None:
                    admet_dists[ep.endpoint_id].append(float(ep.ad_distance))
                    has_admet_ad = True

    ncols = 3 if has_admet_ad else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 4.8), constrained_layout=True)
    ax1, ax2 = axes[0], axes[1]

    if not valid:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No EGFR AD records (N = 0).", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        dists = np.array([float(c.ad_distance) for c in valid], dtype=float)
        ax1.hist(dists, bins=25, color=PALETTE["sky"], edgecolor=PALETTE["black"], alpha=0.85)
        ax1.axvline(d90, color=PALETTE["green"], linestyle="--", linewidth=1.4, label=f"D90 = {d90:.4f}")
        ax1.axvline(d99, color=PALETTE["vermillion"], linestyle="--", linewidth=1.4, label=f"D99 = {d99:.4f}")
        ax1.set_xlim(0.0, 1.0)
        ax1.set_xlabel("EGFR AD Distance (1 - max Tanimoto)")
        ax1.set_ylabel("Candidate Count")
        ax1.set_title(f"EGFR AD Distance Distribution (N = {len(valid)})")
        ax1.legend(loc="best")

        for status_key in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
            pts = [c for c in valid if c.ad_status == status_key and c.ensemble_disagreement is not None]
            if not pts:
                continue
            lbl = (
                f"{status_key} (n={len(pts)}; INSUFFICIENT_SAMPLE <10)"
                if len(pts) < 10
                else f"{status_key} (n={len(pts)})"
            )
            ax2.scatter(
                [c.ad_distance for c in pts],
                [c.ensemble_disagreement for c in pts],
                color=AD_COLORS.get(status_key, PALETTE["gray"]),
                label=lbl,
                s=34 if len(pts) >= 10 else 56,
                alpha=0.85,
                edgecolors=PALETTE["black"] if len(pts) < 10 else "none",
                linewidths=0.6 if len(pts) < 10 else 0.0,
            )
        ax2.axvline(d90, color=PALETTE["green"], linestyle="--", linewidth=1.1)
        ax2.axvline(d99, color=PALETTE["vermillion"], linestyle="--", linewidth=1.1)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_xlabel("EGFR AD Distance (1 - max Tanimoto)")
        ax2.set_ylabel("RF Ensemble Disagreement (pIC50 tree std)")
        ax2.set_title("AD Distance vs. Ensemble Disagreement")
        ax2.legend(loc="best")

    if has_admet_ad:
        ax3 = axes[2]
        for ep_id, vals in admet_dists.items():
            if vals:
                ax3.hist(vals, bins=15, alpha=0.6, label=f"{ep_id} (n={len(vals)})")
        ax3.set_xlim(0.0, 1.0)
        ax3.set_xlabel("Endpoint AD Distance (1 - max Tanimoto)")
        ax3.set_ylabel("Candidate Count")
        ax3.set_title("ADMET Promoted AD Distances (Separate)")
        ax3.legend(loc="best")

    fig.suptitle(
        "V6 — Applicability Domain & Ensemble Disagreement "
        "(AD = Structural Similarity, NOT Confidence; Spread != Calibrated Uncertainty)",
        fontweight="bold",
        fontsize=10.5,
    )
    add_scientific_footer(fig, "Empirical residual quantiles kept exclusively in V3")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V6",
        title="Applicability-Domain Distance & RF Ensemble Disagreement",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_egfr_ad": len(valid)},
    )


def plot_v7_experimental_vs_predicted(
    screening_result: Optional[ScreeningResult],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """V7: Experimental EGFR pIC50 range bars vs. predicted_pIC50 separated by cohort."""
    configure_matplotlib_defaults()
    candidates: List[ProvisionalCandidate] = []
    if screening_result is not None:
        candidates = (
            list(screening_result.prospective_shortlist)
            + list(screening_result.retrospective_outer_test)
            + list(screening_result.borderline_review)
        )

    with_exp = []
    no_exp_count = 0
    for c in candidates:
        vals = [r.experimental_pic50 for r in c.experimental_records if r.experimental_pic50 is not None]
        if vals and c.predicted_pIC50 is not None:
            with_exp.append((c, vals))
        else:
            no_exp_count += 1

    fig, ax = plt.subplots(figsize=(8.0, 5.4), constrained_layout=True)
    if not with_exp:
        ax.text(
            0.5,
            0.5,
            f"No paired experimental + predicted pIC50 records (no_exp = {no_exp_count}).",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=PALETTE["gray"],
        )
        ax.set_axis_off()
    else:
        all_vals = []
        for ctx in ("PROSPECTIVE_UNSEEN", "HELD_OUT_RETROSPECTIVE", "IN_SAMPLE"):
            sub = [(c, vals) for c, vals in with_exp if c.prediction_context == ctx]
            if not sub:
                continue
            xs = [float(np.median(vals)) for _, vals in sub]
            xerr_low = [float(np.median(vals) - min(vals)) for _, vals in sub]
            xerr_hi = [float(max(vals) - np.median(vals)) for _, vals in sub]
            ys = [float(c.predicted_pIC50) for c, _ in sub]
            all_vals.extend(xs + ys)
            ax.errorbar(
                xs,
                ys,
                xerr=[xerr_low, xerr_hi],
                fmt="o",
                color=CONTEXT_COLORS.get(ctx, PALETTE["gray"]),
                ecolor=PALETTE["gray"],
                elinewidth=1.0,
                capsize=2.5,
                markersize=5,
                alpha=0.85,
                label=f"{ctx} (n={len(sub)})",
            )

        conflicts = [(c, vals) for c, vals in with_exp if c.has_conflicting_experimental_assays]
        if conflicts:
            ax.scatter(
                [float(np.median(vals)) for _, vals in conflicts],
                [float(c.predicted_pIC50) for c, _ in conflicts],
                marker="X",
                s=70,
                color=PALETTE["vermillion"],
                zorder=5,
                label=f"Conflicting Assays (n={len(conflicts)})",
            )

        lo, hi = min(all_vals) - 0.3, max(all_vals) + 0.3
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["black"], linewidth=1.1, label="1:1 Identity")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Experimental pIC50 (median with min-max replicate range)")
        ax.set_ylabel("Predicted pIC50 (-log10 M)")
        ax.legend(loc="best")
        ax.text(
            0.02,
            0.96,
            f"Candidates without experimental record: {no_exp_count}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"),
        )

    ax.set_title("V7 — Experimental Measurements vs. Computational Predictions", fontweight="bold")
    add_scientific_footer(fig, "Experimental assays preserved separately; never silently averaged")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V7",
        title="Experimental Evidence vs. Computational Prediction Distinction",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_paired": len(with_exp), "n_no_experimental": no_exp_count},
    )
