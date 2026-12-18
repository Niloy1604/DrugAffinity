"""v3.1 8-Gate Scientific Candidate Qualification & Source-Neutral Evidence-Based Ranking.

Separates:
  - WHEN generative AI is invoked (existing library first, conditional shortfall)
  - HOW candidates earn a place in the qualified shortlist (8 mandatory gates)
  - HOW qualified candidates are ranked (source-neutral scientific performance)
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from rdkit import Chem

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.generative.pareto import ParetoObjectiveVector, assign_pareto_fronts
from backend.physics.qualification_docking import (
    DockingQualificationRecord,
    evaluate_docking_qualification,
)
from backend.physics.sa_score import compute_sa_score
from backend.screening.models import ProvisionalCandidate
from backend.screening.selection import CandidateOrigin

GateOutcome = Literal["PASS", "FAIL", "INCONCLUSIVE", "NOT_EVALUATED"]

LifecycleStatus = Literal[
    "GENERATED_UNVALIDATED_HYPOTHESIS",
    "CHEMICALLY_VALIDATED",
    "SYNTHESIS_FEASIBILITY_ASSESSED",
    "DOCKING_EVALUATED",
    "PRECLINICAL_EVIDENCE_INCOMPLETE",
    "EXPERIMENTALLY_VALIDATED",
]

UNSTABLE_REACTIVE_BRENK = {
    "alkyl_halide",
    "Thiocarbonyl_group",
    "acyl_halide",
    "epoxide",
    "aziridine",
    "peroxide",
}


class GateResult(BaseModel):
    gate_number: int
    gate_name: str
    status: GateOutcome
    reason: str


class BiologicalAccessibilityAssessment(BaseModel):
    """Section H: Explicit separation of binding-site access, permeability, exposure & engagement."""

    binding_site_accessibility: str
    cellular_permeability_caco2_logPapp: Optional[float] = None
    cellular_permeability_status: str
    mw_da: float
    clogp: float
    tpsa_angstrom2: float
    exposure_aqsoldb_logS: Optional[float] = None
    exposure_status: str
    target_context: str = "Human EGFR intracellular tyrosine kinase domain (requires cell-membrane permeation)"
    target_engagement_disclaimer: str = (
        "Computational docking and Caco-2 permeability estimates do NOT prove intracellular target engagement."
    )
    missing_access_barriers: List[str] = Field(default_factory=list)


class SynthesisFeasibilityAssessment(BaseModel):
    """Section I: Chemical stability, reactive alerts, SA_Score & synthesis route status."""

    pains_alerts: List[str] = Field(default_factory=list)
    brenk_alerts: List[str] = Field(default_factory=list)
    unstable_reactive_motifs: List[str] = Field(default_factory=list)
    has_allene_or_strained_motif: bool = False
    stereochemistry_defined: bool = True
    sa_score: Optional[float] = None
    sa_category: Optional[str] = None
    synthesis_status: Literal["PLAUSIBLE_ROUTE_DOCUMENTED", "SYNTHESIS_FEASIBILITY_UNESTABLISHED"] = (
        "SYNTHESIS_FEASIBILITY_UNESTABLISHED"
    )
    synthesis_rationale: str


class QualificationPolicyConfig(BaseModel):
    """Target-specific 8-gate qualification thresholds (no universal cutoffs)."""

    target_id: str = "egfr"
    min_pic50_threshold: float = 6.0
    max_herg_risk_probability: float = 0.70
    min_caco2_logPapp: float = -5.8
    max_sa_score: float = 4.5
    require_plausible_synthesis: bool = True
    require_docking_pass: bool = True
    exclude_out_of_domain: bool = True
    required_mandatory_endpoints: Tuple[str, ...] = ("hERG_channel_blockade",)


class CandidateQualificationRecord(BaseModel):
    """Complete Section J qualification decision & lifecycle status for one candidate."""

    structure_hash: str
    candidate_id: str
    candidate_origin: CandidateOrigin
    standardized_smiles: str

    gates: List[GateResult] = Field(default_factory=list)
    all_mandatory_gates_passed: bool = False
    failed_gates: List[str] = Field(default_factory=list)
    final_qualification_status: Literal["QUALIFIED", "NOT_QUALIFIED"] = "NOT_QUALIFIED"
    lifecycle_status: LifecycleStatus = "PRECLINICAL_EVIDENCE_INCOMPLETE"
    ranking_position: Optional[int] = None
    ranking_rationale: str = "Not ranked (failed one or more mandatory qualification gates)."

    docking: DockingQualificationRecord
    biological_accessibility: BiologicalAccessibilityAssessment
    synthesis_feasibility: SynthesisFeasibilityAssessment


def _assess_chemical_and_synthesis(
    smiles: str,
    assess: Optional[MultiDimensionalAssessmentResult],
    *,
    plausible_route_documented: bool = False,
    max_sa_score: float = 4.5,
) -> SynthesisFeasibilityAssessment:
    mol = Chem.MolFromSmiles(smiles)
    pains = list(assess.molecular_properties.pains_alerts) if assess else []
    brenk = list(assess.molecular_properties.brenk_alerts) if assess else []
    unstable = [a for a in brenk if a in UNSTABLE_REACTIVE_BRENK]
    has_allene = ("=C=" in smiles) or ("C=C=" in smiles)
    has_chiral = ("@" in smiles) or (
        mol is not None and len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)) == 0
    )

    sa_val: Optional[float] = None
    sa_cat: Optional[str] = None
    try:
        sa_res = compute_sa_score(smiles)
        sa_val = float(sa_res.sa_score)
        sa_cat = sa_res.category
    except Exception:
        pass

    if plausible_route_documented and not unstable and not has_allene and (sa_val is not None and sa_val <= max_sa_score):
        syn_status: Literal["PLAUSIBLE_ROUTE_DOCUMENTED", "SYNTHESIS_FEASIBILITY_UNESTABLISHED"] = (
            "PLAUSIBLE_ROUTE_DOCUMENTED"
        )
        rationale = f"Plausible synthesis route documented; SA_Score={sa_val:.2f} <= {max_sa_score}; no unstable motifs."
    else:
        syn_status = "SYNTHESIS_FEASIBILITY_UNESTABLISHED"
        reasons = []
        if not plausible_route_documented:
            reasons.append("no documented synthesis route/precedent")
        if unstable:
            reasons.append(f"unstable reactive motifs={unstable}")
        if has_allene:
            reasons.append("strained allene motif (=C=)")
        if sa_val is not None and sa_val > max_sa_score:
            reasons.append(f"SA_Score={sa_val:.2f} > {max_sa_score}")
        rationale = (
            "Valid SMILES/SA score alone does not establish practical synthesis: " + "; ".join(reasons)
        )

    return SynthesisFeasibilityAssessment(
        pains_alerts=pains,
        brenk_alerts=brenk,
        unstable_reactive_motifs=unstable,
        has_allene_or_strained_motif=has_allene,
        stereochemistry_defined=has_chiral,
        sa_score=round(sa_val, 3) if sa_val is not None else None,
        sa_category=sa_cat,
        synthesis_status=syn_status,
        synthesis_rationale=rationale,
    )


def _assess_biological_accessibility(
    assess: Optional[MultiDimensionalAssessmentResult],
    docking: DockingQualificationRecord,
    *,
    min_caco2: float,
) -> BiologicalAccessibilityAssessment:
    mw = float(assess.molecular_properties.mw_da) if assess else 0.0
    clogp = float(assess.molecular_properties.clogp) if assess else 0.0
    tpsa = float(assess.molecular_properties.tpsa_angstrom2) if assess else 0.0

    caco2_val: Optional[float] = None
    caco2_st = "NOT_EVALUATED"
    aq_val: Optional[float] = None
    aq_st = "NOT_EVALUATED"
    missing_barriers: List[str] = [
        "PPBR_plasma_protein_binding (EXPERIMENTAL_LOOKUP_ONLY)",
        "Clearance_hepatocyte (EXPERIMENTAL_LOOKUP_ONLY)",
        "Clearance_microsome (EXPERIMENTAL_LOOKUP_ONLY)",
    ]

    if assess is not None:
        for ep in assess.admet_developability.endpoints:
            if ep.endpoint_id == "Caco2_permeability":
                caco2_val = ep.predicted_value
                if ep.predicted_value is None or ep.status in ("NOT_EVALUATED", "OUT_OF_DOMAIN"):
                    caco2_st = f"NOT_EVALUATED ({ep.status})"
                elif ep.predicted_value >= min_caco2:
                    caco2_st = f"PASS (logPapp={ep.predicted_value:.2f} >= {min_caco2})"
                else:
                    caco2_st = f"FAIL_LOW_PERMEABILITY (logPapp={ep.predicted_value:.2f} < {min_caco2})"
            elif ep.endpoint_id == "AqSolDB_aqueous_solubility":
                aq_val = ep.predicted_value
                aq_st = f"PREDICTED ({ep.predicted_value:.2f} log mol/L)" if ep.predicted_value is not None else f"NOT_EVALUATED ({ep.status})"

    if caco2_val is None:
        missing_barriers.append("Caco2_permeability")
    if aq_val is None:
        missing_barriers.append("AqSolDB_aqueous_solubility")

    bs_access = (
        f"DOCKING_VALIDATED ({docking.binding_site_compatibility})"
        if docking.docking_status in ("DOCKING_QUALIFIED", "DOCKING_PASSED")
        else f"NOT_ESTABLISHED ({docking.docking_status})"
    )

    return BiologicalAccessibilityAssessment(
        binding_site_accessibility=bs_access,
        cellular_permeability_caco2_logPapp=caco2_val,
        cellular_permeability_status=caco2_st,
        mw_da=round(mw, 2),
        clogp=round(clogp, 2),
        tpsa_angstrom2=round(tpsa, 2),
        exposure_aqsoldb_logS=aq_val,
        exposure_status=aq_st,
        missing_access_barriers=missing_barriers,
    )


def evaluate_candidate_8_gates(
    *,
    candidate: ProvisionalCandidate,
    origin: CandidateOrigin,
    assessment: Optional[MultiDimensionalAssessmentResult],
    docking: Optional[DockingQualificationRecord] = None,
    plausible_synthesis_documented: bool = False,
    policy: Optional[QualificationPolicyConfig] = None,
) -> CandidateQualificationRecord:
    """Evaluate all 8 mandatory qualification gates without allowing compensation across gates."""
    cfg = policy or QualificationPolicyConfig()
    dock = docking or evaluate_docking_qualification(candidate.standardized_smiles)
    syn = _assess_chemical_and_synthesis(
        candidate.standardized_smiles,
        assessment,
        plausible_route_documented=plausible_synthesis_documented,
        max_sa_score=cfg.max_sa_score,
    )
    bio_acc = _assess_biological_accessibility(assessment, dock, min_caco2=cfg.min_caco2_logPapp)

    gates: List[GateResult] = []
    mol = Chem.MolFromSmiles(candidate.standardized_smiles)

    # Gate 1: Valid chemical identity
    g1_ok = mol is not None and bool(candidate.structure_hash) and bool(candidate.standardized_smiles)
    gates.append(
        GateResult(
            gate_number=1,
            gate_name="Valid chemical identity",
            status="PASS" if g1_ok else "FAIL",
            reason="Valid canonical/isomeric SMILES & structure hash" if g1_ok else "Invalid molecular structure",
        )
    )

    # Gate 2: Target-specific potency eligibility
    pic50 = candidate.predicted_pIC50
    g2_ok = pic50 is not None and pic50 >= cfg.min_pic50_threshold
    gates.append(
        GateResult(
            gate_number=2,
            gate_name="Target-specific potency eligibility",
            status="PASS" if g2_ok else "FAIL",
            reason=f"predicted_pIC50={pic50:.3f} >= {cfg.min_pic50_threshold}" if g2_ok else f"predicted_pIC50={pic50} < {cfg.min_pic50_threshold}",
        )
    )

    # Gate 3: Applicability-domain and prediction reliability
    g3_ok = not (cfg.exclude_out_of_domain and candidate.ad_status == "OUT_OF_DOMAIN")
    gates.append(
        GateResult(
            gate_number=3,
            gate_name="Applicability-domain & reliability",
            status="PASS" if g3_ok else "FAIL",
            reason=f"AD={candidate.ad_status}" if g3_ok else "OUT_OF_DOMAIN excluded by policy",
        )
    )

    # Gate 4: Validated docking protocol & credible pose
    if not cfg.require_docking_pass:
        g4_st: GateOutcome = "PASS"
        g4_reason = f"Docking check waived by policy ({dock.docking_status})"
    elif dock.docking_status in ("DOCKING_QUALIFIED", "DOCKING_PASSED"):
        g4_st = "PASS"
        g4_reason = f"{dock.docking_status} (score={dock.docking_score_kcal_mol} kcal/mol)"
    elif dock.docking_status == "DOCKING_EXECUTED":
        g4_st = "INCONCLUSIVE"
        g4_reason = (
            f"DOCKING_EXECUTED (exploratory only, score={dock.docking_score_kcal_mol} kcal/mol): "
            "target docking protocol has not passed reference-ligand validation."
        )
    elif dock.docking_status in ("DOCKING_NOT_EVALUATED", "BINDING_POSE_INCONCLUSIVE", "DOCKING_INCONCLUSIVE"):
        g4_st = "NOT_EVALUATED" if dock.docking_status == "DOCKING_NOT_EVALUATED" else "INCONCLUSIVE"
        g4_reason = f"{dock.docking_status}: {dock.pose_confidence_or_validation}"
    else:
        g4_st = "FAIL"
        g4_reason = f"{dock.docking_status}: {dock.pose_confidence_or_validation}"
    gates.append(GateResult(gate_number=4, gate_name="Validated docking & credible pose", status=g4_st, reason=g4_reason))

    # Gate 5: Mandatory safety endpoint eligibility
    g5_st: GateOutcome = "PASS"
    g5_reasons: List[str] = []
    if assessment is None:
        g5_st = "NOT_EVALUATED"
        g5_reasons.append("No multi-dimensional assessment available")
    else:
        ep_map = {ep.endpoint_id: ep for ep in assessment.mandatory_toxicity}
        for req_id in cfg.required_mandatory_endpoints:
            ep = ep_map.get(req_id)
            if ep is None or ep.status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY", "OUT_OF_DOMAIN") or ep.predicted_probability is None:
                g5_st = "NOT_EVALUATED"
                g5_reasons.append(f"{req_id} missing/OOD ({ep.status if ep else 'MISSING'})")
            elif req_id == "hERG_channel_blockade" and ep.predicted_probability > cfg.max_herg_risk_probability:
                g5_st = "FAIL"
                g5_reasons.append(f"hERG_risk={ep.predicted_probability:.3f} > {cfg.max_herg_risk_probability}")
    gates.append(
        GateResult(
            gate_number=5,
            gate_name="Mandatory safety endpoint eligibility",
            status=g5_st,
            reason="; ".join(g5_reasons) if g5_reasons else "Mandatory safety endpoints evaluated within threshold",
        )
    )

    # Gate 6: Chemical stability and structural-alert eligibility
    g6_ok = (not syn.unstable_reactive_motifs) and (not syn.has_allene_or_strained_motif) and (len(syn.pains_alerts) == 0)
    g6_reason = (
        "No PAINS or unstable reactive motifs"
        if g6_ok
        else f"Alerts: PAINS={syn.pains_alerts}, unstable_Brenk={syn.unstable_reactive_motifs}, allene={syn.has_allene_or_strained_motif}"
    )
    gates.append(
        GateResult(
            gate_number=6,
            gate_name="Chemical stability & structural alerts",
            status="PASS" if g6_ok else "FAIL",
            reason=g6_reason,
        )
    )

    # Gate 7: Plausible synthesis feasibility
    g7_ok = (not cfg.require_plausible_synthesis) or (syn.synthesis_status == "PLAUSIBLE_ROUTE_DOCUMENTED")
    gates.append(
        GateResult(
            gate_number=7,
            gate_name="Plausible synthesis feasibility",
            status="PASS" if g7_ok else "FAIL",
            reason=syn.synthesis_rationale,
        )
    )

    # Gate 8: Relevant permeability & target-access assessment
    caco2_v = bio_acc.cellular_permeability_caco2_logPapp
    if caco2_v is None:
        g8_st: GateOutcome = "NOT_EVALUATED"
        g8_reason = "Caco-2 cellular permeability not evaluated"
    elif caco2_v >= cfg.min_caco2_logPapp:
        g8_st = "PASS"
        g8_reason = bio_acc.cellular_permeability_status
    else:
        g8_st = "FAIL"
        g8_reason = bio_acc.cellular_permeability_status
    gates.append(GateResult(gate_number=8, gate_name="Permeability & biological target access", status=g8_st, reason=g8_reason))

    failed = [f"Gate {g.gate_number} ({g.gate_name}): {g.status} - {g.reason}" for g in gates if g.status != "PASS"]
    all_passed = len(failed) == 0

    if all_passed:
        lifecycle: LifecycleStatus = "DOCKING_EVALUATED"
    elif dock.docking_status in ("DOCKING_PASSED", "DOCKING_FAILED", "BINDING_POSE_INCONCLUSIVE"):
        lifecycle = "DOCKING_EVALUATED"
    elif syn.synthesis_status == "PLAUSIBLE_ROUTE_DOCUMENTED":
        lifecycle = "SYNTHESIS_FEASIBILITY_ASSESSED"
    elif g1_ok and origin == "GENERATED":
        lifecycle = "GENERATED_UNVALIDATED_HYPOTHESIS"
    else:
        lifecycle = "PRECLINICAL_EVIDENCE_INCOMPLETE"

    return CandidateQualificationRecord(
        structure_hash=candidate.structure_hash,
        candidate_id=candidate.primary_compound_id or candidate.structure_hash[:12],
        candidate_origin=origin,
        standardized_smiles=candidate.standardized_smiles,
        gates=gates,
        all_mandatory_gates_passed=all_passed,
        failed_gates=failed,
        final_qualification_status="QUALIFIED" if all_passed else "NOT_QUALIFIED",
        lifecycle_status=lifecycle,
        docking=dock,
        biological_accessibility=bio_acc,
        synthesis_feasibility=syn,
    )


def rank_qualified_candidates_evidence_based(
    qualified_records: List[CandidateQualificationRecord],
    candidates_by_hash: Dict[str, ProvisionalCandidate],
    assessments_by_hash: Dict[str, MultiDimensionalAssessmentResult],
) -> List[CandidateQualificationRecord]:
    """
    Source-neutral evidence-based ranking of candidates that passed ALL 8 mandatory gates.
    Origin (EXISTING_LIBRARY vs GENERATED) NEVER determines rank.
    """
    eligible = [r for r in qualified_records if r.all_mandatory_gates_passed]
    if not eligible:
        return []

    vectors: List[ParetoObjectiveVector] = []
    for r in eligible:
        cand = candidates_by_hash[r.structure_hash]
        assess = assessments_by_hash.get(r.structure_hash)
        aq = r.biological_accessibility.exposure_aqsoldb_logS
        caco2 = r.biological_accessibility.cellular_permeability_caco2_logPapp
        herg = None
        ames = None
        qed = assess.molecular_properties.qed if assess else None
        if assess:
            for ep in assess.mandatory_toxicity:
                if ep.endpoint_id == "hERG_channel_blockade":
                    herg = ep.predicted_probability
                elif ep.endpoint_id == "Ames_mutagenicity":
                    ames = ep.predicted_probability
        vectors.append(
            ParetoObjectiveVector(
                structure_hash=r.structure_hash,
                predicted_pIC50=cand.predicted_pIC50,
                aqsoldb_logS=aq,
                caco2_logPapp=caco2,
                herg_risk_probability=herg,
                ames_risk_probability=ames,
                qed=qed,
            )
        )

    pmap = assign_pareto_fronts(vectors)

    # Sort purely by scientific performance: Pareto front asc, predicted_pIC50 desc, docking_score asc (more negative better), hash
    ordered = sorted(
        eligible,
        key=lambda r: (
            pmap[r.structure_hash][0],
            -(candidates_by_hash[r.structure_hash].predicted_pIC50 or 0.0),
            r.docking.docking_score_kcal_mol if r.docking.docking_score_kcal_mol is not None else 0.0,
            r.structure_hash,
        ),
    )

    ranked: List[CandidateQualificationRecord] = []
    for idx, rec in enumerate(ordered, start=1):
        flabel = pmap[rec.structure_hash][1]
        dock_str = (
            f"{rec.docking.docking_score_kcal_mol:.2f} kcal/mol"
            if rec.docking.docking_score_kcal_mol is not None
            else "N/A"
        )
        p_val = candidates_by_hash[rec.structure_hash].predicted_pIC50
        ranked.append(
            rec.model_copy(
                update={
                    "ranking_position": idx,
                    "ranking_rationale": (
                        f"Source-neutral rank #{idx} ({flabel}, pIC50={p_val:.3f}, "
                        f"docking={dock_str}, origin={rec.candidate_origin})"
                    ),
                }
            )
        )
    return ranked
