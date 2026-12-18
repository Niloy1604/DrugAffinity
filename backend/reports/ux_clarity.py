"""
Phase 10 — UX Clarity, Quantitative AD Trust Context, Actionable Missing-Data
Guidance, Transparent Decision Rules & Unblocked V4 Reliability Diagram Renderer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel

DecisionRuleStatus = Literal[
    "REJECT_SAFETY_FLAG",
    "HOLD_OOD_OR_LOW_POTENCY",
    "PASS_PRELIMINARY_SCREEN_FOR_ASSAY",
]

AD_TRUST_CONTEXT: Dict[str, str] = {
    "IN_DOMAIN": (
        "Structurally close to training set (outer-test MAE = 0.625 pIC50, n=805); "
        "model interpolation is supported, NOT experimental confirmation."
    ),
    "BORDERLINE": (
        "Moderate distance from training set (outer-test MAE = 0.818 pIC50, n=319); "
        "elevated extrapolation uncertainty — verify experimentally."
    ),
    "OUT_OF_DOMAIN": (
        "Outside training chemical space (outer-test MAE = 0.916 pIC50, Spearman = -0.643, n=7); "
        "high extrapolation risk — do not rely on point prediction."
    ),
    "UNAVAILABLE": "Applicability domain could not be computed.",
}

_MISSING_GUIDANCE: Dict[str, str] = {
    "DILI_hepatotoxicity": "No validated model (dataset failed split gate); run primary hepatocyte DILI assay before advancing.",
    "ClinTox_CT_TOX": "No validated model (dataset failed split gate); perform preclinical safety pharmacology review.",
    "PPBR_plasma_protein_binding": "Lookup-only PK endpoint; run experimental human plasma protein binding assay.",
    "Clearance_hepatocyte": "Lookup-only PK endpoint; run human hepatocyte intrinsic clearance assay.",
    "Clearance_microsome": "Lookup-only PK endpoint; run human liver microsome stability assay.",
    "Tox21_NR-AR-LBD": "Operationally blocked model; inspect experimental Tox21 lookup only.",
}


class UxClaritySummary(BaseModel):
    ad_status: str
    ad_trust_context: str
    confidence_label: str = "NOT_CALIBRATED (use conformal intervals / calibrated probabilities only)"
    decision_rule: DecisionRuleStatus
    decision_rationale: str
    missing_endpoint_actions: Dict[str, str]


def get_ad_trust_context(ad_status: str) -> str:
    return AD_TRUST_CONTEXT.get(ad_status, AD_TRUST_CONTEXT["UNAVAILABLE"])


def get_missing_endpoint_guidance(endpoint_id: str) -> str:
    return _MISSING_GUIDANCE.get(
        endpoint_id,
        "No validated model available; obtain experimental assay measurement.",
    )


def evaluate_preliminary_decision_rule(
    *,
    predicted_pIC50: float,
    ad_status: str,
    toxicity_gate_status: str,
    missing_endpoints: List[str],
) -> UxClaritySummary:
    if toxicity_gate_status == "FAIL":
        rule: DecisionRuleStatus = "REJECT_SAFETY_FLAG"
        rationale = "Mandatory toxicity gate flagged FAIL; deprioritize unless experimental follow-up clears liability."
    elif ad_status == "OUT_OF_DOMAIN" or predicted_pIC50 < 6.0:
        rule = "HOLD_OOD_OR_LOW_POTENCY"
        rationale = (
            f"Held for review: AD={ad_status}, predicted_pIC50={predicted_pIC50:.2f} (<6.0 or OUT_OF_DOMAIN)."
        )
    else:
        rule = "PASS_PRELIMINARY_SCREEN_FOR_ASSAY"
        rationale = (
            f"Eligible for experimental confirmation: AD={ad_status}, predicted_pIC50={predicted_pIC50:.2f}, "
            f"toxicity_gate={toxicity_gate_status}. Not a clinical suitability guarantee."
        )

    return UxClaritySummary(
        ad_status=ad_status,
        ad_trust_context=get_ad_trust_context(ad_status),
        decision_rule=rule,
        decision_rationale=rationale,
        missing_endpoint_actions={ep: get_missing_endpoint_guidance(ep) for ep in missing_endpoints},
    )


def render_unblocked_v4_reliability_figure(
    reliability_bins_path: Path,
    output_png_path: Path,
) -> Path:
    """Render unblocked V4 bin-by-bin reliability curves from persisted Phase 6 artifacts."""
    data = json.loads(reliability_bins_path.read_text(encoding="utf-8"))
    endpoints = data.get("endpoints", {})
    promoted = [
        (ep_id, info["reliability"])
        for ep_id, info in endpoints.items()
        if info.get("operational_status") == "RETAIN_PROMOTED"
    ][:6]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    for ep_id, rel in promoted:
        xs = [x for x, y in zip(rel["mean_predicted_prob"], rel["empirical_pos_fraction"]) if x is not None and y is not None]
        ys = [y for x, y in zip(rel["mean_predicted_prob"], rel["empirical_pos_fraction"]) if x is not None and y is not None]
        if xs:
            ax.plot(xs, ys, marker="o", label=f"{ep_id} (ECE={rel['ece']:.3f})")

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title("V4 Reliability Diagrams (Unblocked — Persisted Held-Out Bins)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png_path)
    plt.close(fig)
    return output_png_path
