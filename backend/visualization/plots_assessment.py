"""Toxicity, ADMET, Missing-Data & Multi-Dimensional Comparison Plots (V2, V3, V8, V9)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from backend.assessment.models import EndpointAssessmentRecord, MultiDimensionalAssessmentResult
from backend.assessment.registry import ENDPOINT_REGISTRY, get_operational_status
from backend.screening.models import ProvisionalCandidate
from backend.visualization.models import FigureArtifact
from backend.visualization.style import (
    PALETTE,
    STATUS_COLORS,
    add_scientific_footer,
    configure_matplotlib_defaults,
    save_figure,
)


def _find_endpoint(res: MultiDimensionalAssessmentResult, endpoint_id: str) -> Optional[EndpointAssessmentRecord]:
    for ep in res.mandatory_toxicity + res.tox21_pathway_alerts + res.admet_developability.endpoints:
        if ep.endpoint_id == endpoint_id:
            return ep
    return None


def plot_v2_toxicity_endpoints(
    assessments: List[MultiDimensionalAssessmentResult],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """
    V2: Endpoint-wise Toxicity visualization across 4 Mandatory + 12 Tox21 endpoints.
    Strictly separates Experimental Binary Matches (Panel A) from Computational
    Predicted Probabilities (Panel B), preserving 9/7/6 operational classifications.
    """
    configure_matplotlib_defaults()
    tox_specs = [s for s in ENDPOINT_REGISTRY.values() if s.category in ("TOXICITY_MANDATORY", "TOXICITY_TOX21")]
    ep_ids = [s.endpoint_id for s in tox_specs]

    fig, (ax_exp, ax_prob) = plt.subplots(1, 2, figsize=(13.5, 7.2), sharey=True, constrained_layout=True)
    y_pos = np.arange(len(ep_ids))

    if not assessments:
        for ax in (ax_exp, ax_prob):
            ax.text(0.5, 0.5, "No candidate assessments supplied (N = 0).", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        for idx, spec in enumerate(tox_specs):
            ep_id = spec.endpoint_id
            op_status = get_operational_status(ep_id)
            recs = [r for res in assessments if (r := _find_endpoint(res, ep_id)) is not None]

            # Panel A: Experimental Binary Matches ONLY (never predicted probabilities)
            exp_vals: List[float] = []
            for r in recs:
                for item in r.experimental_records:
                    exp_vals.append(float(item.experimental_value))
            if exp_vals:
                mean_exp = float(np.mean(exp_vals))
                ax_exp.scatter(mean_exp, idx, color=PALETTE["blue"], marker="s", s=55, zorder=4)
                ax_exp.text(mean_exp + 0.03, idx, f"n={len(exp_vals)} exp", va="center", fontsize=7.5)
            else:
                ax_exp.scatter(0.5, idx, color=PALETTE["gray"], marker="x", s=40, alpha=0.75)
                lbl = "NOT_EVALUATED (Lookup Only / Blocked)" if op_status == "EXPERIMENTAL_LOOKUP_ONLY" else "No Exp. Match"
                ax_exp.text(0.54, idx, lbl, va="center", fontsize=7.2, color="#555555")

            # Panel B: Computational Predicted Probabilities ONLY (blocked endpoints never plotted as available)
            if op_status == "EXPERIMENTAL_LOOKUP_ONLY":
                ax_prob.barh(idx, 1.0, height=0.55, color=PALETTE["light_gray"], hatch="///", edgecolor=PALETTE["gray"], alpha=0.6)
                ax_prob.text(0.5, idx, "BLOCKED (Lookup Only — No Model Prediction)", ha="center", va="center", fontsize=7.5, color="#333333")
            else:
                probs = [float(r.predicted_probability) for r in recs if r.predicted_probability is not None]
                if probs:
                    mean_p = float(np.mean(probs))
                    col = PALETTE["green"] if op_status == "RETAIN_PROMOTED" else PALETTE["sky"]
                    ax_prob.hlines(idx, 0.0, mean_p, color=col, linewidth=2.2)
                    ax_prob.scatter(mean_p, idx, color=col, s=50, zorder=4)
                    if len(probs) > 1:
                        ax_prob.hlines(idx, min(probs), max(probs), color=PALETTE["black"], linewidth=1.0, alpha=0.6)
                    tag = "[RETAIN_PROMOTED]" if op_status == "RETAIN_PROMOTED" else "[INFO_REVIEW_ONLY]"
                    ax_prob.text(min(mean_p + 0.02, 0.72), idx + 0.22, f"{mean_p:.3f} {tag}", fontsize=6.8, color="#222222")
                else:
                    ax_prob.text(0.5, idx, "NOT_EVALUATED (Unavailable)", ha="center", va="center", fontsize=7.5, color="#555555")

        ax_exp.set_yticks(y_pos)
        ax_exp.set_yticklabels(ep_ids)
        ax_exp.invert_yaxis()
        ax_exp.axhline(3.5, color=PALETTE["black"], linestyle="--", linewidth=1.0)
        ax_prob.axhline(3.5, color=PALETTE["black"], linestyle="--", linewidth=1.0)

        ax_exp.set_xlim(-0.1, 1.25)
        ax_exp.set_xticks([0.0, 1.0])
        ax_exp.set_xticklabels(["0 (Neg)", "1 (Pos)"])
        ax_exp.set_xlabel("Observed Experimental Outcome (EXPERIMENTAL_MEASURED)")
        ax_exp.set_title("Panel A — Experimental Binary Matches Only")

        ax_prob.set_xlim(0.0, 1.05)
        ax_prob.set_xlabel("Predicted Probability [0.0, 1.0] (Model Signals)")
        ax_prob.set_title("Panel B — Predicted Probabilities Only (Cohort Mean)")

    fig.suptitle(
        f"V2 — Endpoint-Wise Toxicity Evidence & Predictions (N = {len(assessments)} candidates) | "
        "Tox21 = in-vitro pathway alerts only (NOT clinical toxicity; never aggregated)",
        fontweight="bold",
        fontsize=10.5,
    )
    add_scientific_footer(fig, "Experimental matches and predicted probabilities are not interchangeable")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V2",
        title="Toxicity Endpoint-Wise Experimental Matches vs. Predicted Probabilities",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_candidates": len(assessments), "n_endpoints": len(ep_ids)},
    )


def plot_v3_admet_multidimensional(
    assessments: List[MultiDimensionalAssessmentResult],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """
    V3: ADMET Developability visualization with per-endpoint regression residual
    intervals (AqSolDB, Caco2 in native units), lookup-only coverage, and
    RDKit physicochemical space.
    """
    configure_matplotlib_defaults()
    fig, ((ax_aq, ax_caco), (ax_cov, ax_phy)) = plt.subplots(2, 2, figsize=(12.5, 8.6), constrained_layout=True)

    if not assessments:
        for ax in (ax_aq, ax_caco, ax_cov, ax_phy):
            ax.text(0.5, 0.5, "No candidate assessments supplied (N = 0).", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        # Panel A1: AqSolDB_aqueous_solubility ONLY (native units log mol/L)
        aq_x, aq_y, aq_q80, aq_q95 = [], [], [], []
        for idx, res in enumerate(assessments):
            ep = _find_endpoint(res, "AqSolDB_aqueous_solubility")
            if ep is not None and ep.predicted_value is not None:
                aq_x.append(idx + 1)
                aq_y.append(float(ep.predicted_value))
                aq_q80.append(float(ep.empirical_residual_q80 or 0.0))
                aq_q95.append(float(ep.empirical_residual_q95 or 0.0))
        if aq_x:
            ax_aq.errorbar(aq_x, aq_y, yerr=aq_q95, fmt="none", ecolor=PALETTE["light_gray"], elinewidth=2.5, label="Emp. Residual q95")
            ax_aq.errorbar(aq_x, aq_y, yerr=aq_q80, fmt="o", color=PALETTE["blue"], ecolor=PALETTE["sky"], elinewidth=1.4, markersize=5, label="Predicted +/- q80")
            ax_aq.legend(loc="best", fontsize=7.5)
        else:
            ax_aq.text(0.5, 0.5, "No AqSolDB predictions available", ha="center", va="center", transform=ax_aq.transAxes)
        ax_aq.set_xlabel("Candidate Index")
        ax_aq.set_ylabel("Predicted Solubility (log mol/L)")
        ax_aq.set_title("Panel A1 — AqSolDB Solubility\n(EMPIRICAL_VALIDATION_RESIDUAL_INTERVAL)")

        # Panel A2: Caco2_permeability ONLY (native units log(10^-6 cm/s))
        ca_x, ca_y, ca_q80, ca_q95 = [], [], [], []
        for idx, res in enumerate(assessments):
            ep = _find_endpoint(res, "Caco2_permeability")
            if ep is not None and ep.predicted_value is not None:
                ca_x.append(idx + 1)
                ca_y.append(float(ep.predicted_value))
                ca_q80.append(float(ep.empirical_residual_q80 or 0.0))
                ca_q95.append(float(ep.empirical_residual_q95 or 0.0))
        if ca_x:
            ax_caco.errorbar(ca_x, ca_y, yerr=ca_q95, fmt="none", ecolor=PALETTE["light_gray"], elinewidth=2.5, label="Emp. Residual q95")
            ax_caco.errorbar(ca_x, ca_y, yerr=ca_q80, fmt="o", color=PALETTE["green"], ecolor=PALETTE["sky"], elinewidth=1.4, markersize=5, label="Predicted +/- q80")
            ax_caco.legend(loc="best", fontsize=7.5)
        else:
            ax_caco.text(0.5, 0.5, "No Caco-2 predictions available", ha="center", va="center", transform=ax_caco.transAxes)
        ax_caco.set_xlabel("Candidate Index")
        ax_caco.set_ylabel("Predicted Permeability (log(10^-6 cm/s))")
        ax_caco.set_title("Panel A2 — Caco-2 Permeability\n(EMPIRICAL_VALIDATION_RESIDUAL_INTERVAL)")

        # Panel B: Lookup-Only ADMET Coverage (PPBR, Clearance_hepatocyte, Clearance_microsome)
        lookup_eps = ["PPBR_plasma_protein_binding", "Clearance_hepatocyte", "Clearance_microsome"]
        matched_counts, unavail_counts = [], []
        for ep_id in lookup_eps:
            m_cnt = sum(
                1
                for res in assessments
                if (ep := _find_endpoint(res, ep_id)) is not None and ep.status == "EXPERIMENTAL_MATCH"
            )
            matched_counts.append(m_cnt)
            unavail_counts.append(len(assessments) - m_cnt)
        x_b = np.arange(len(lookup_eps))
        ax_cov.bar(x_b, matched_counts, color=PALETTE["blue"], label="EXPERIMENTAL_MATCH")
        ax_cov.bar(x_b, unavail_counts, bottom=matched_counts, color=PALETTE["light_gray"], edgecolor=PALETTE["gray"], label="NOT_EVALUATED (Lookup Only)")
        ax_cov.set_xticks(x_b)
        ax_cov.set_xticklabels(["PPBR\n(% bound)", "Hepatocyte Cl.\n(uL/min/10^6)", "Microsome Cl.\n(mL/min/kg)"])
        ax_cov.set_ylabel("Candidate Count")
        ax_cov.set_title("Panel B — Lookup-Only ADMET Coverage")
        ax_cov.legend(loc="best", fontsize=7.5)

        # Panel C: Physicochemical Heuristic Space (MW vs cLogP colored by TPSA)
        mws = [res.molecular_properties.mw_da for res in assessments]
        logps = [res.molecular_properties.clogp for res in assessments]
        tpsas = [res.molecular_properties.tpsa_angstrom2 for res in assessments]
        sc = ax_phy.scatter(mws, logps, c=tpsas, cmap="viridis", s=40, alpha=0.85, edgecolors="#333333", linewidths=0.4)
        cbar = fig.colorbar(sc, ax=ax_phy)
        cbar.set_label("TPSA (A^2)")
        ax_phy.axvline(500.0, color=PALETTE["gray"], linestyle="--", linewidth=0.9, label="Ro5 MW = 500 Da")
        ax_phy.axhline(5.0, color=PALETTE["gray"], linestyle=":", linewidth=0.9, label="Ro5 cLogP = 5")
        ax_phy.set_xlabel("Molecular Weight (Da)")
        ax_phy.set_ylabel("Calculated LogP (cLogP)")
        ax_phy.set_title("Panel C — Physicochemical Space (PHYSICOCHEMICAL_HEURISTIC)")
        ax_phy.legend(loc="best", fontsize=7.5)

    fig.suptitle(f"V3 — ADMET Developability & Physicochemical Space (N = {len(assessments)} candidates)", fontweight="bold")
    add_scientific_footer(fig, "Missing ADMET != safety failure; residual quantiles != generic CIs")

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V3",
        title="ADMET Multi-Dimensional & Physicochemical Visualization",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_candidates": len(assessments)},
    )


def plot_v8_missing_data_heatmap(
    assessments: List[MultiDimensionalAssessmentResult],
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """V8: Candidate x 22-Endpoint evidence availability and missingness matrix."""
    configure_matplotlib_defaults()
    all_ep_ids = [s.endpoint_id for s in ENDPOINT_REGISTRY.values()]
    status_order = [
        "EXPERIMENTAL_MATCH",
        "PREDICTED_IN_DOMAIN",
        "INFORMATIONAL_REVIEW_ONLY",
        "BORDERLINE",
        "OUT_OF_DOMAIN",
        "EXPERIMENTAL_LOOKUP_ONLY",
        "NOT_EVALUATED",
    ]
    status_to_idx = {st: i for i, st in enumerate(status_order)}

    max_rows = 30
    shown_assessments = assessments[:max_rows]
    fig, (ax_mat, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(14.5, min(12.5, max(5.2, 0.34 * max(len(shown_assessments), 4) + 2.4))),
        gridspec_kw={"width_ratios": [4.2, 1.0]},
        constrained_layout=True,
    )

    not_eval_total = 0
    if not assessments:
        ax_mat.text(0.5, 0.5, "No candidate assessments supplied (N = 0).", ha="center", va="center", transform=ax_mat.transAxes)
        ax_mat.set_axis_off()
        ax_bar.set_axis_off()
    else:
        for res in assessments:
            for ep_id in all_ep_ids:
                ep = _find_endpoint(res, ep_id)
                st = ep.status if ep is not None else "NOT_EVALUATED"
                if st in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY"):
                    not_eval_total += 1

        grid = np.full((len(shown_assessments), len(all_ep_ids)), status_to_idx["NOT_EVALUATED"], dtype=int)
        evaluated_counts: List[int] = []
        for r_idx, res in enumerate(shown_assessments):
            ev_cnt = 0
            for c_idx, ep_id in enumerate(all_ep_ids):
                ep = _find_endpoint(res, ep_id)
                st = ep.status if ep is not None else "NOT_EVALUATED"
                grid[r_idx, c_idx] = status_to_idx.get(st, status_to_idx["NOT_EVALUATED"])
                if st not in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY"):
                    ev_cnt += 1
            evaluated_counts.append(ev_cnt)

        from matplotlib.colors import ListedColormap

        cmap = ListedColormap([STATUS_COLORS[st] for st in status_order])
        ax_mat.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=len(status_order) - 1)
        ax_mat.set_xticks(np.arange(len(all_ep_ids)))
        ax_mat.set_xticklabels(all_ep_ids, rotation=55, ha="right", fontsize=8.0)
        ax_mat.set_yticks(np.arange(len(shown_assessments)))
        ax_mat.set_yticklabels([f"#{i + 1} ({res.structure_hash[:8]})" for i, res in enumerate(shown_assessments)], fontsize=8.2)
        title_suffix = f" (showing {len(shown_assessments)} of {len(assessments)})" if len(assessments) > max_rows else ""
        ax_mat.set_title(f"22-Endpoint Evidence Availability Matrix{title_suffix} (Missing != Safe)")
        ax_mat.grid(False)

        patches = [mpatches.Patch(color=STATUS_COLORS[st], label=st) for st in status_order]
        ax_mat.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4, fontsize=7.8, frameon=True)

        y_pos = np.arange(len(shown_assessments))
        ax_bar.barh(y_pos, evaluated_counts, color=PALETTE["blue"])
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([])
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, len(all_ep_ids))
        ax_bar.set_xlabel("Evaluated Endpoints")
        ax_bar.set_title(f"Coverage (/{len(all_ep_ids)})")

    fig.suptitle("V8 — Missing-Data & Endpoint Availability Audit (Missing evidence is NOT evidence of safety)", fontweight="bold")
    add_scientific_footer(fig)

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V8",
        title="Missing-Data & 22-Endpoint Availability Heatmap",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_candidates": len(assessments), "n_endpoints": len(all_ep_ids), "n_not_evaluated_cells": not_eval_total},
    )


def plot_v9_candidate_comparison(
    candidates: List[ProvisionalCandidate],
    assessments: List[MultiDimensionalAssessmentResult],
    output_path: Path,
    *,
    top_k: int = 15,
    dpi: int = 300,
    export_svg: bool = False,
) -> FigureArtifact:
    """
    V9: Side-by-side multi-dimensional candidate scorecard in native units.
    Never computes a composite weighted suitability score.
    """
    configure_matplotlib_defaults()
    by_hash: Dict[str, MultiDimensionalAssessmentResult] = {a.structure_hash: a for a in assessments}
    rows = candidates[:top_k]

    columns = [
        "Candidate",
        "Pred pIC50",
        "Tanimoto",
        "EGFR AD",
        "hERG Prob",
        "Ames Prob",
        "AqSolDB\n(log mol/L)",
        "Caco-2\n(log 10^-6 cm/s)",
        "MW (Da)",
        "cLogP",
        "TPSA (A^2)",
        "Ro5",
        "PAINS/Brenk",
    ]

    fig, ax = plt.subplots(figsize=(15.5, max(4.2, 0.42 * max(len(rows), 2) + 2.0)), constrained_layout=True)
    ax.set_axis_off()

    if not rows:
        ax.text(0.5, 0.5, "No shortlisted candidates supplied (N = 0).", ha="center", va="center", transform=ax.transAxes)
    else:
        cell_text: List[List[str]] = []
        for idx, cand in enumerate(rows):
            res = by_hash.get(cand.structure_hash)
            cid = (cand.primary_compound_id or cand.structure_hash)[:12]
            p_pic50 = f"{cand.predicted_pIC50:.2f}" if cand.predicted_pIC50 is not None else "N/A (Not Eval)"
            tan = f"{cand.tanimoto_similarity_to_reference:.2f}" if cand.tanimoto_similarity_to_reference is not None else "N/A"
            ad_st = cand.ad_status or "N/A"

            def _fmt_prob(ep_id: str) -> str:
                if res is None:
                    return "N/A (Not Eval)"
                ep = _find_endpoint(res, ep_id)
                if ep is None or ep.status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY"):
                    return "N/A (Not Eval)"
                if ep.predicted_probability is not None:
                    return f"{ep.predicted_probability:.2f}"
                if ep.experimental_records:
                    return f"Exp:{ep.experimental_records[0].experimental_value:.0f}"
                return "N/A (Not Eval)"

            def _fmt_reg(ep_id: str) -> str:
                if res is None:
                    return "N/A (Not Eval)"
                ep = _find_endpoint(res, ep_id)
                if ep is None or ep.status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY"):
                    return "N/A (Not Eval)"
                if ep.predicted_value is not None:
                    return f"{ep.predicted_value:.2f}"
                return "N/A (Not Eval)"

            if res is not None:
                mp = res.molecular_properties
                mw = f"{mp.mw_da:.1f}"
                clogp = f"{mp.clogp:.2f}"
                tpsa = f"{mp.tpsa_angstrom2:.1f}"
                ro5 = str(mp.lipinski_ro5_violations)
                alerts = str(len(mp.pains_alerts) + len(mp.brenk_alerts))
            else:
                mw = clogp = tpsa = ro5 = alerts = "N/A"

            cell_text.append(
                [
                    f"#{cand.provisional_rank or idx + 1} {cid}",
                    p_pic50,
                    tan,
                    ad_st,
                    _fmt_prob("hERG_channel_blockade"),
                    _fmt_prob("Ames_mutagenicity"),
                    _fmt_reg("AqSolDB_aqueous_solubility"),
                    _fmt_reg("Caco2_permeability"),
                    mw,
                    clogp,
                    tpsa,
                    ro5,
                    alerts,
                ]
            )

        table = ax.table(cellText=cell_text, colLabels=columns, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7.6)
        table.scale(1.0, 1.35)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#2B4C7E")
                cell.set_text_props(color="white", fontweight="bold")
            elif "N/A" in cell.get_text().get_text():
                cell.set_facecolor(PALETTE["light_gray"])

    fig.suptitle(
        f"V9 — Multi-Dimensional Candidate Comparison (Top {len(rows)}; Native Units; No Composite Suitability Score)",
        fontweight="bold",
    )
    add_scientific_footer(fig)

    w, h, sha, svg = save_figure(fig, output_path, dpi=dpi, export_svg=export_svg)
    return FigureArtifact(
        figure_id="V9",
        title="Candidate-Level Multi-Dimensional Comparison Scorecard",
        file_path=str(output_path),
        svg_path=svg,
        sha256=sha,
        width_px=w,
        height_px=h,
        sample_counts={"n_candidates": len(rows)},
    )
