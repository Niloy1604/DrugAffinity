"""
Plan 6.7 v1.3.0 — Level 2 Independent Per-Endpoint Ranks, Level 3 Transparent
Multi-Evidence Shortlist, and Level 4 Independent ML Confidence/Uncertainty Contracts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from backend.assessment.models import EndpointAssessmentRecord, MultiDimensionalAssessmentResult

ApplicabilityDomainState = Literal["IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN", "UNAVAILABLE"]
CalibrationStatusState = Literal["CALIBRATED_VALIDATED", "PARTIALLY_VALIDATED", "NOT_CALIBRATED"]
ConfidenceDisplayStatusState = Literal[
    "STATISTICALLY_VALIDATED",
    "PARTIALLY_VALIDATED",
    "UNCALIBRATED",
    "HEURISTIC_ONLY",
    "MISLABELED",
    "IMPLEMENTATION_ERROR",
    "SUPPRESSED_NOT_CALIBRATED",
]

TOXICITY_RISK_ENDPOINTS = {"hERG_channel_blockade", "Ames_mutagenicity"}
EGFR_ACTIVITY_ENDPOINT = "EGFR_bioactivity_pIC50_ge_6"


class Level4EndpointUncertainty(BaseModel):
    """Level 4 independent confidence, calibration, and uncertainty output per endpoint."""

    endpoint_id: str
    predicted_value: Optional[float] = None
    predicted_activity_probability: Optional[float] = None
    predicted_risk_probability: Optional[float] = None
    predicted_pathway_signal_probability: Optional[float] = None
    applicability_domain: ApplicabilityDomainState
    uncertainty_estimate: Optional[float] = None
    prediction_interval: Optional[Tuple[float, float]] = None
    calibration_status: CalibrationStatusState
    confidence_display_status: ConfidenceDisplayStatusState
    scientific_note: str


class Level2CandidateEndpointRanks(BaseModel):
    """Independent per-endpoint candidate ranks (never combined into a composite score)."""

    aqsoldb_solubility_rank: Optional[int] = None
    caco2_permeability_rank: Optional[int] = None
    toxicity_risk_ranks: Dict[str, int] = Field(default_factory=dict)
    tox21_pathway_signal_ranks: Dict[str, int] = Field(default_factory=dict)


class Level3EvidenceSummary(BaseModel):
    """Transparent unvalidated multi-evidence candidate summary (Level 3)."""

    structure_hash: str
    primary_compound_id: Optional[str] = None
    egfr_potency_rank: Optional[int] = None
    predicted_pIC50: Optional[float] = None
    estimated_ic50_nM: Optional[float] = None
    egfr_ad_status: str
    ensemble_disagreement: Optional[float] = None
    aqsoldb_solubility_rank: Optional[int] = None
    caco2_permeability_rank: Optional[int] = None
    admet_developability_state: str
    toxicity_gate_status: str
    mandatory_toxicity_risk_flags: List[str] = Field(default_factory=list)
    tox21_pathway_alert_count: int = 0
    experimental_match_count: int = 0
    has_conflicting_experimental_assays: bool = False
    has_conflicting_experimental_evidence: bool = False
    not_evaluated_endpoint_count: int = 0
    out_of_domain_endpoint_count: int = 0
    unavailable_ad_endpoint_count: int = 0
    prioritization_type: Literal["EXPLORATORY_UNVALIDATED_EVIDENCE_SUMMARY"] = (
        "EXPLORATORY_UNVALIDATED_EVIDENCE_SUMMARY"
    )
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


def _map_endpoint_ad(ep: EndpointAssessmentRecord) -> ApplicabilityDomainState:
    if ep.status == "PREDICTED_IN_DOMAIN":
        return "IN_DOMAIN"
    if ep.status == "BORDERLINE":
        return "BORDERLINE"
    if ep.status == "OUT_OF_DOMAIN":
        return "OUT_OF_DOMAIN"
    return "UNAVAILABLE"


def build_level4_endpoint_uncertainty(ep: EndpointAssessmentRecord) -> Level4EndpointUncertainty:
    """Build Level 4 output contract for one endpoint without inflating or fabricating uncertainty."""
    ad_state = _map_endpoint_ad(ep)
    act_p: Optional[float] = None
    risk_p: Optional[float] = None
    path_p: Optional[float] = None

    if ep.predicted_probability is not None:
        if ep.endpoint_id == EGFR_ACTIVITY_ENDPOINT:
            act_p = float(ep.predicted_probability)
        elif ep.endpoint_id in TOXICITY_RISK_ENDPOINTS:
            risk_p = float(ep.predicted_probability)
        elif ep.endpoint_id.startswith("Tox21_"):
            path_p = float(ep.predicted_probability)

    if ep.task_type == "binary" and ep.predicted_probability is not None:
        if ad_state == "IN_DOMAIN" and ep.status == "PREDICTED_IN_DOMAIN":
            cal_status: CalibrationStatusState = "CALIBRATED_VALIDATED"
            disp_status: ConfidenceDisplayStatusState = "STATISTICALLY_VALIDATED"
            note = "Calibrated probability on IN_DOMAIN structure (isotonic/sigmoid on scaffold-disjoint calibration split)."
        elif ep.status == "INFORMATIONAL_REVIEW_ONLY":
            cal_status = "PARTIALLY_VALIDATED"
            disp_status = "PARTIALLY_VALIDATED"
            note = "Informational Tox21 pathway signal only; not promoted to safety gating."
        else:
            cal_status = "PARTIALLY_VALIDATED"
            disp_status = "PARTIALLY_VALIDATED"
            note = f"Calibrated probability evaluated outside strict IN_DOMAIN ({ad_state}); interpret with caution."
    elif ep.task_type == "regression" and ep.predicted_value is not None:
        cal_status = "NOT_CALIBRATED"
        disp_status = "SUPPRESSED_NOT_CALIBRATED"
        note = (
            "Regression uncertainty and empirical q80/q95 quantiles are NOT validated prediction intervals; "
            "interval suppressed."
        )
    else:
        cal_status = "NOT_CALIBRATED"
        disp_status = "SUPPRESSED_NOT_CALIBRATED"
        note = "No calibrated predictive model output available for this endpoint."

    return Level4EndpointUncertainty(
        endpoint_id=ep.endpoint_id,
        predicted_value=ep.predicted_value,
        predicted_activity_probability=act_p,
        predicted_risk_probability=risk_p,
        predicted_pathway_signal_probability=path_p,
        applicability_domain=ad_state,
        uncertainty_estimate=None,
        prediction_interval=None,
        calibration_status=cal_status,
        confidence_display_status=disp_status,
        scientific_note=note,
    )


def _rank_descending(values_by_hash: Dict[str, float]) -> Dict[str, int]:
    """Assign 1-based deterministic ranks descending by value, breaking ties by structure_hash ascending."""
    ordered = sorted(values_by_hash.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    return {sh: idx for idx, (sh, _) in enumerate(ordered, start=1)}


def build_levels_2_3_4_for_candidates(
    candidates: Sequence[Any],
    assessments: Sequence[MultiDimensionalAssessmentResult],
) -> Dict[str, Dict[str, Any]]:
    """
    Build Level 2 independent ranks, Level 3 transparent evidence summaries, and
    Level 4 endpoint uncertainty contracts keyed by structure_hash.
    """
    assess_by_hash = {a.structure_hash: a for a in assessments}

    aqsoldb_vals: Dict[str, float] = {}
    caco2_vals: Dict[str, float] = {}
    tox_risk_vals: Dict[str, Dict[str, float]] = {ep: {} for ep in TOXICITY_RISK_ENDPOINTS}
    tox21_vals: Dict[str, Dict[str, float]] = {}

    for cand in candidates:
        sh = cand.structure_hash
        assess = assess_by_hash.get(sh)
        if assess is None:
            continue
        for ep in assess.admet_developability.endpoints:
            if ep.endpoint_id == "AqSolDB_aqueous_solubility" and ep.predicted_value is not None:
                aqsoldb_vals[sh] = float(ep.predicted_value)
            elif ep.endpoint_id == "Caco2_permeability" and ep.predicted_value is not None:
                caco2_vals[sh] = float(ep.predicted_value)
        for ep in assess.mandatory_toxicity:
            if ep.endpoint_id in TOXICITY_RISK_ENDPOINTS and ep.predicted_probability is not None:
                tox_risk_vals[ep.endpoint_id][sh] = float(ep.predicted_probability)
        for ep in assess.tox21_pathway_alerts:
            if ep.predicted_probability is not None:
                tox21_vals.setdefault(ep.endpoint_id, {})[sh] = float(ep.predicted_probability)

    aq_ranks = _rank_descending(aqsoldb_vals)
    caco2_ranks = _rank_descending(caco2_vals)
    tox_ranks = {ep: _rank_descending(vals) for ep, vals in tox_risk_vals.items()}
    tox21_ranks = {ep: _rank_descending(vals) for ep, vals in tox21_vals.items()}

    results: Dict[str, Dict[str, Any]] = {}
    for cand in candidates:
        sh = cand.structure_hash
        assess = assess_by_hash.get(sh)

        l2_ranks = Level2CandidateEndpointRanks(
            aqsoldb_solubility_rank=aq_ranks.get(sh),
            caco2_permeability_rank=caco2_ranks.get(sh),
            toxicity_risk_ranks={ep: rmap[sh] for ep, rmap in tox_ranks.items() if sh in rmap},
            tox21_pathway_signal_ranks={ep: rmap[sh] for ep, rmap in tox21_ranks.items() if sh in rmap},
        )

        l4_endpoints: List[Level4EndpointUncertainty] = []
        mandatory_flags: List[str] = []
        tox21_alert_cnt = 0
        exp_match_cnt = len(getattr(cand, "experimental_records", []) or [])
        has_conflict_assess = False
        not_eval_cnt = 0
        ood_cnt = 0
        unavail_ad_cnt = 0

        if assess is not None:
            all_eps = (
                list(assess.mandatory_toxicity)
                + list(assess.tox21_pathway_alerts)
                + list(assess.admet_developability.endpoints)
            )
            for ep in all_eps:
                l4 = build_level4_endpoint_uncertainty(ep)
                l4_endpoints.append(l4)
                if ep.experimental_records:
                    exp_match_cnt += len(ep.experimental_records)
                if ep.has_conflicting_experimental_evidence:
                    has_conflict_assess = True
                if ep.status == "NOT_EVALUATED":
                    not_eval_cnt += 1
                if l4.applicability_domain == "OUT_OF_DOMAIN":
                    ood_cnt += 1
                if l4.applicability_domain == "UNAVAILABLE":
                    unavail_ad_cnt += 1

            for ep in assess.mandatory_toxicity:
                if ep.predicted_probability is not None and ep.predicted_probability >= 0.5:
                    mandatory_flags.append(f"{ep.endpoint_id}:p={ep.predicted_probability:.3f}")
                elif ep.experimental_records:
                    mandatory_flags.append(f"{ep.endpoint_id}:experimental_match")

            for ep in assess.tox21_pathway_alerts:
                if ep.predicted_probability is not None and ep.predicted_probability >= 0.5:
                    tox21_alert_cnt += 1

        l3_summary = Level3EvidenceSummary(
            structure_hash=sh,
            primary_compound_id=getattr(cand, "primary_compound_id", None),
            egfr_potency_rank=getattr(cand, "provisional_rank", None),
            predicted_pIC50=getattr(cand, "predicted_pIC50", None),
            estimated_ic50_nM=getattr(cand, "estimated_ic50_nM", None),
            egfr_ad_status=str(getattr(cand, "ad_status", "UNAVAILABLE")),
            ensemble_disagreement=getattr(cand, "ensemble_disagreement", None),
            aqsoldb_solubility_rank=l2_ranks.aqsoldb_solubility_rank,
            caco2_permeability_rank=l2_ranks.caco2_permeability_rank,
            admet_developability_state=(
                assess.admet_developability.developability_state if assess else "NOT_EVALUATED"
            ),
            toxicity_gate_status=(assess.toxicity_gate_status if assess else "NOT_EVALUATED"),
            mandatory_toxicity_risk_flags=mandatory_flags,
            tox21_pathway_alert_count=tox21_alert_cnt,
            experimental_match_count=exp_match_cnt,
            has_conflicting_experimental_assays=bool(
                getattr(cand, "has_conflicting_experimental_assays", False)
            ),
            has_conflicting_experimental_evidence=has_conflict_assess,
            not_evaluated_endpoint_count=not_eval_cnt,
            out_of_domain_endpoint_count=ood_cnt,
            unavailable_ad_endpoint_count=unavail_ad_cnt,
        )

        results[sh] = {
            "level2_ranks": l2_ranks,
            "level3_summary": l3_summary,
            "level4_endpoints": l4_endpoints,
        }

    return results
