"""Explicit Ranking, Target-Specific Benchmark, Conditional Generative AI & Source-Priority Selection (v3.0.0).

Separates the complete retrospective benchmark cohort from the prioritized
candidate shortlist, ensuring caller-supplied order is never presented as a ranking.

Conditional Generative AI & Source-Priority Policy:
  1. Stage 1: Evaluate EXISTING_LIBRARY candidates against the target-specific,
     endpoint-specific benchmark (e.g. EGFR predicted pIC50 potency estimate).
  2. Stage 2: Only if existing_qualified_count < requested_candidate_count,
     activate Generative AI to address the shortfall. Otherwise record
     GENERATION_NOT_REQUIRED and never invoke the generator.
  3. Stage 3: Generated compounds must pass standardization, deduplication,
     novelty assessment, target prediction, AD assessment, and the exact same
     scientific eligibility criteria as existing compounds.
  4. Stage 4: Existing qualifying compounds always occupy priority positions ahead
     of generated compounds as an operational screening policy, NOT evidence of
     biological superiority.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.generative.pareto import ParetoObjectiveVector, assign_pareto_fronts
from backend.screening.models import ProvisionalCandidate

RankingMode = Literal["pareto_then_potency", "potency_only", "none"]
CandidateOrigin = Literal["EXISTING_LIBRARY", "GENERATED"]
GenerationStatus = Literal[
    "GENERATION_NOT_REQUIRED",
    "GENERATION_TRIGGERED_EXISTING_SHORTFALL",
    "GENERATION_COMPLETED_WITH_QUALIFYING_CANDIDATES",
    "GENERATION_COMPLETED_NO_QUALIFYING_CANDIDATES",
    "GENERATION_FAILED",
    "GENERATION_UNAVAILABLE",
]


class TargetBenchmarkSpec(BaseModel):
    """Target-specific and endpoint-specific benchmark definition (never conflates potency with binding affinity)."""

    target_id: str = "egfr"
    endpoint_name: str = "EGFR bioactivity potency (pIC50)"
    measurement_type: str = "POTENCY_PIC50_ESTIMATE (not experimental binding affinity or docking score)"
    units: str = "-log10(M)"
    direction: Literal["higher_is_more_potent", "lower_is_stronger"] = "higher_is_more_potent"
    threshold_value: Optional[float] = 6.0
    threshold_justification: str = (
        "TeachOpenCADD T001 EGFR bioactivity classification threshold (pIC50 >= 6.0, i.e., <= 1 uM); "
        "operational potency benchmark, not clinical or experimental validation."
    )


DEFAULT_TARGET_BENCHMARKS: Dict[str, TargetBenchmarkSpec] = {
    "egfr": TargetBenchmarkSpec(),
}


def get_target_benchmark_spec(
    target_id: str,
    *,
    threshold_override: Optional[float] = None,
) -> TargetBenchmarkSpec:
    """Return target-specific benchmark spec without assuming EGFR's threshold applies universally."""
    tid = target_id.strip().lower()
    base = DEFAULT_TARGET_BENCHMARKS.get(tid)
    if base is None:
        base = TargetBenchmarkSpec(
            target_id=tid,
            endpoint_name=f"{tid.upper()} target-specific endpoint",
            measurement_type="TARGET_SPECIFIC_MODEL_ESTIMATE",
            units="target_native_units",
            threshold_value=threshold_override,
            threshold_justification=f"Caller-configured target-specific benchmark for {tid.upper()}.",
        )
    if threshold_override is not None:
        return base.model_copy(update={"threshold_value": threshold_override})
    return base


class GeneratedProvenanceMetadata(BaseModel):
    """Full provenance for automatically generated candidates."""

    generator_model: str
    generator_version: str = "v3.0.0"
    generation_run_id: str
    structure_hash: str
    novel_vs_t001: bool
    novel_vs_existing_library: bool
    known_in_reference_collections: bool
    generation_timestamp_utc: str


class SelectionPolicyConfig(BaseModel):
    """Explicit, auditable shortlist selection configuration."""

    target_id: str = "egfr"
    ranking_mode: RankingMode = "pareto_then_potency"
    min_pic50_threshold: Optional[float] = 6.0
    top_k: Optional[int] = 20
    max_per_scaffold: Optional[int] = 2
    exclude_out_of_domain: bool = True
    min_pareto_objectives: int = 5
    required_mandatory_endpoints: Tuple[str, ...] = ("hERG_channel_blockade",)
    source_priority_policy: Literal["EXISTING_LIBRARY_FIRST"] = "EXISTING_LIBRARY_FIRST"
    benchmark_spec: Optional[TargetBenchmarkSpec] = None


class CandidateExclusionRecord(BaseModel):
    """Records why an eligible candidate was excluded from the prioritized shortlist."""

    structure_hash: str
    primary_compound_id: Optional[str] = None
    candidate_origin: CandidateOrigin = "EXISTING_LIBRARY"
    predicted_pIC50: Optional[float] = None
    bemis_murcko_scaffold: str
    pareto_front: Optional[int] = None
    exclusion_reason: Literal[
        "BELOW_BENCHMARK_THRESHOLD",
        "BELOW_PIC50_THRESHOLD",
        "OUT_OF_DOMAIN_EXCLUDED",
        "MISSING_MANDATORY_SAFETY_ENDPOINT",
        "INCOMPLETE_EVIDENCE",
        "SCAFFOLD_QUOTA_EXCEEDED",
        "EXCEEDED_TOP_K",
        "DUPLICATE_OF_EXISTING_LIBRARY",
        "NO_SHORTLIST_SELECTION_PERFORMED",
    ]


class ShortlistCandidateEntry(BaseModel):
    """Shortlisted candidate with explicit rank, origin, reliability, Pareto front, and scaffold metadata."""

    shortlist_rank: int
    candidate_origin: CandidateOrigin = "EXISTING_LIBRARY"
    structure_hash: str
    primary_compound_id: Optional[str] = None
    standardized_smiles: str

    # Potency, calibrated activity probability & uncertainty (strictly separated)
    predicted_pIC50: float
    calibrated_activity_probability: Optional[float] = None
    activity_probability_status: Literal[
        "CALIBRATED_EGFR_ACTIVITY_PROBABILITY",
        "NOT_CALIBRATED",
    ] = "NOT_CALIBRATED"
    prediction_uncertainty: str = "UNCERTAINTY_NOT_ESTIMATED"
    ad_status: str
    model_reliability_category: str
    supporting_validation_cohort: str

    # Scaffold & Pareto multi-objective metadata
    bemis_murcko_scaffold: str
    pareto_front: Optional[int] = None
    pareto_front_label: Optional[str] = None
    pareto_tradeoff_note: Optional[str] = None
    evaluated_objective_count: int = 1
    total_pareto_objectives: int = 6
    aqsoldb_logS: Optional[float] = None
    caco2_logPapp: Optional[float] = None
    herg_risk_probability: Optional[float] = None
    ames_risk_probability: Optional[float] = None
    qed: Optional[float] = None
    not_evaluated_objectives: List[str] = Field(default_factory=list)

    # Provenance for GENERATED candidates
    generated_provenance: Optional[GeneratedProvenanceMetadata] = None


class ShortlistSelectionResult(BaseModel):
    """Complete output of the explicit conditional shortlist selection layer."""

    policy: SelectionPolicyConfig
    benchmark_spec: TargetBenchmarkSpec
    selection_performed: bool
    selection_ordering_label: str
    threshold_governance_note: str = (
        "Target-specific potency/endpoint threshold (e.g. EGFR pIC50 >= 6.0) is an operational "
        "classification benchmark, not experimentally measured binding affinity or clinical validation."
    )
    source_priority_governance_note: str = (
        "EXISTING_LIBRARY compounds occupy priority positions ahead of GENERATED compounds "
        "as an operational screening policy, NOT as evidence of biological superiority of "
        "existing compounds or inferiority of generated compounds."
    )

    # Required conditional generation-status fields
    generation_status: GenerationStatus = "GENERATION_NOT_REQUIRED"
    generation_trigger_reason: Optional[str] = None
    generation_not_required_reason: Optional[str] = None
    requested_candidate_count: Optional[int] = None
    existing_qualified_count: int = 0
    candidate_shortfall_before_generation: int = 0

    generated_proposed_count: int = 0
    generated_valid_count: int = 0
    generated_unique_count: int = 0
    generated_benchmark_pass_count: int = 0
    generated_rejected_count: int = 0

    final_selected_count: int = 0
    final_shortfall_count: int = 0

    # Counts & diversity summaries
    requested_count: Optional[int] = None
    total_eligible_candidates: int
    passed_threshold_count: int
    selected_count: int
    existing_selected_count: int = 0
    generated_selected_count: int = 0
    shortfall_count: int = 0

    excluded_count: int
    exclusion_reason_counts: Dict[str, int] = Field(default_factory=dict)
    unique_scaffolds_in_eligible: int
    unique_scaffolds_in_shortlist: int
    pareto_front_counts_in_eligible: Dict[str, int] = Field(default_factory=dict)
    pareto_directions: Dict[str, str] = Field(
        default_factory=lambda: {
            "predicted_pIC50": "maximize (RF predicted potency estimate)",
            "aqsoldb_logS": "maximize (RF predicted; NOT_EVALUATED if unavailable)",
            "caco2_logPapp": "maximize (RF predicted; NOT_EVALUATED if unavailable)",
            "herg_risk_probability": "minimize (calibrated RF predicted; NOT_EVALUATED if unavailable)",
            "ames_risk_probability": "minimize (calibrated RF predicted; NOT_EVALUATED if unavailable)",
            "qed": "maximize (RDKit descriptor)",
        }
    )
    shortlist_candidates: List[ShortlistCandidateEntry] = Field(default_factory=list)
    selected_candidate_objects: List[ProvisionalCandidate] = Field(default_factory=list)
    not_qualified_exploratory: List[CandidateExclusionRecord] = Field(default_factory=list)
    exclusions: List[CandidateExclusionRecord] = Field(default_factory=list)


def compute_bemis_murcko_scaffold(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES, or ACYCLIC_SCAFFOLD if empty."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID_SMILES"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaf if scaf else "ACYCLIC_SCAFFOLD"


def _extract_pareto_vector(
    cand: ProvisionalCandidate,
    assess: Optional[MultiDimensionalAssessmentResult],
) -> Tuple[ParetoObjectiveVector, Dict[str, Optional[float]], List[str]]:
    """Build ParetoObjectiveVector using only genuinely evaluated objectives."""
    aqsoldb: Optional[float] = None
    caco2: Optional[float] = None
    herg: Optional[float] = None
    ames: Optional[float] = None
    qed: Optional[float] = None
    not_eval: List[str] = []

    if assess is not None:
        qed = assess.molecular_properties.qed
        for ep in assess.mandatory_toxicity:
            if ep.endpoint_id == "hERG_channel_blockade" and ep.predicted_probability is not None:
                herg = float(ep.predicted_probability)
            elif ep.endpoint_id == "Ames_mutagenicity" and ep.predicted_probability is not None:
                ames = float(ep.predicted_probability)
        for ep in assess.admet_developability.endpoints:
            if ep.endpoint_id == "AqSolDB_aqueous_solubility" and ep.predicted_value is not None:
                aqsoldb = float(ep.predicted_value)
            elif ep.endpoint_id == "Caco2_permeability" and ep.predicted_value is not None:
                caco2 = float(ep.predicted_value)

    if aqsoldb is None:
        not_eval.append("AqSolDB_aqueous_solubility")
    if caco2 is None:
        not_eval.append("Caco2_permeability")
    if herg is None:
        not_eval.append("hERG_channel_blockade")
    if ames is None:
        not_eval.append("Ames_mutagenicity")
    if qed is None:
        not_eval.append("QED")

    vec = ParetoObjectiveVector(
        structure_hash=cand.structure_hash,
        predicted_pIC50=cand.predicted_pIC50,
        aqsoldb_logS=aqsoldb,
        caco2_logPapp=caco2,
        herg_risk_probability=herg,
        ames_risk_probability=ames,
        qed=qed,
    )
    vals = {
        "aqsoldb_logS": aqsoldb,
        "caco2_logPapp": caco2,
        "herg_risk_probability": herg,
        "ames_risk_probability": ames,
        "qed": qed,
    }
    return vec, vals, not_eval


def _extract_calibrated_activity_and_reliability(
    cand: ProvisionalCandidate,
    assess: Optional[MultiDimensionalAssessmentResult],
    origin: CandidateOrigin,
) -> Tuple[Optional[float], str, str, str]:
    """Return (calibrated_prob, prob_status, reliability_category, supporting_cohort)."""
    cal_prob: Optional[float] = None
    prob_status = "NOT_CALIBRATED"
    if assess is not None:
        egfr_ep = getattr(assess, "egfr_activity_classification", None)
        if egfr_ep is not None and egfr_ep.predicted_probability is not None:
            cal_prob = float(egfr_ep.predicted_probability)
            prob_status = "CALIBRATED_EGFR_ACTIVITY_PROBABILITY"

    if origin == "GENERATED":
        rel_cat = "GENERATED_NOVEL_HYPOTHESIS_UNVALIDATED"
        cohort_note = "De novo generated molecule; no held-out validation for generated structure"
    elif cand.ad_status == "IN_DOMAIN":
        rel_cat = "FAMILIAR_IN_DOMAIN_CALIBRATED" if cal_prob is not None else "FAMILIAR_IN_DOMAIN_UNCALIBRATED"
        cohort_note = "EGFR T001 held-out OUTER_TEST (n=1,105) + calibrated EGFR_bioactivity_pIC50_ge_6"
    elif cand.ad_status == "BORDERLINE":
        rel_cat = "BORDERLINE_EXTRAPOLATION"
        cohort_note = "EGFR T001 held-out OUTER_TEST borderline stratum (n=315)"
    else:
        rel_cat = "OUT_OF_DOMAIN_UNVALIDATED"
        cohort_note = "EGFR T001 OUT_OF_DOMAIN (n=7 < 10; INSUFFICIENT_SAMPLE)"

    return cal_prob, prob_status, rel_cat, cohort_note


def _rank_pool(
    pool: List[ProvisionalCandidate],
    assess_by_hash: Dict[str, MultiDimensionalAssessmentResult],
    cfg: SelectionPolicyConfig,
    scaffolds: Dict[str, str],
    origin: CandidateOrigin,
) -> Tuple[
    List[ProvisionalCandidate],
    Dict[str, Tuple[int, str, str]],
    Dict[str, Dict[str, Optional[float]]],
    Dict[str, List[str]],
    Dict[str, int],
    List[CandidateExclusionRecord],
    Dict[str, int],
]:
    passed: List[ProvisionalCandidate] = []
    exclusions: List[CandidateExclusionRecord] = []
    excl_counts: Dict[str, int] = {}

    for c in pool:
        if cfg.exclude_out_of_domain and c.ad_status == "OUT_OF_DOMAIN":
            exclusions.append(
                CandidateExclusionRecord(
                    structure_hash=c.structure_hash,
                    primary_compound_id=c.primary_compound_id,
                    candidate_origin=origin,
                    predicted_pIC50=c.predicted_pIC50,
                    bemis_murcko_scaffold=scaffolds[c.structure_hash],
                    exclusion_reason="OUT_OF_DOMAIN_EXCLUDED",
                )
            )
            excl_counts["OUT_OF_DOMAIN_EXCLUDED"] = excl_counts.get("OUT_OF_DOMAIN_EXCLUDED", 0) + 1
            continue

        if cfg.min_pic50_threshold is not None and (
            c.predicted_pIC50 is None or c.predicted_pIC50 < cfg.min_pic50_threshold
        ):
            exclusions.append(
                CandidateExclusionRecord(
                    structure_hash=c.structure_hash,
                    primary_compound_id=c.primary_compound_id,
                    candidate_origin=origin,
                    predicted_pIC50=c.predicted_pIC50,
                    bemis_murcko_scaffold=scaffolds[c.structure_hash],
                    exclusion_reason="BELOW_PIC50_THRESHOLD",
                )
            )
            excl_counts["BELOW_PIC50_THRESHOLD"] = excl_counts.get("BELOW_PIC50_THRESHOLD", 0) + 1
            continue

        assess_obj = assess_by_hash.get(c.structure_hash)
        if assess_obj is not None:
            if cfg.required_mandatory_endpoints:
                ep_map = {
                    ep.endpoint_id: ep
                    for ep in list(assess_obj.mandatory_toxicity) + list(assess_obj.admet_developability.endpoints)
                }
                missing_req = [
                    eid
                    for eid in cfg.required_mandatory_endpoints
                    if eid not in ep_map
                    or ep_map[eid].status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY", "OUT_OF_DOMAIN")
                    or (ep_map[eid].predicted_probability is None and ep_map[eid].predicted_value is None and not ep_map[eid].experimental_records)
                ]
                if missing_req:
                    exclusions.append(
                        CandidateExclusionRecord(
                            structure_hash=c.structure_hash,
                            primary_compound_id=c.primary_compound_id,
                            candidate_origin=origin,
                            predicted_pIC50=c.predicted_pIC50,
                            bemis_murcko_scaffold=scaffolds[c.structure_hash],
                            exclusion_reason="MISSING_MANDATORY_SAFETY_ENDPOINT",
                        )
                    )
                    excl_counts["MISSING_MANDATORY_SAFETY_ENDPOINT"] = excl_counts.get("MISSING_MANDATORY_SAFETY_ENDPOINT", 0) + 1
                    continue

            if cfg.min_pareto_objectives > 1:
                _, _, ne_check = _extract_pareto_vector(c, assess_obj)
                eval_cov = 6 - len(ne_check)
                if eval_cov < cfg.min_pareto_objectives:
                    exclusions.append(
                        CandidateExclusionRecord(
                            structure_hash=c.structure_hash,
                            primary_compound_id=c.primary_compound_id,
                            candidate_origin=origin,
                            predicted_pIC50=c.predicted_pIC50,
                            bemis_murcko_scaffold=scaffolds[c.structure_hash],
                            exclusion_reason="INCOMPLETE_EVIDENCE",
                        )
                    )
                    excl_counts["INCOMPLETE_EVIDENCE"] = excl_counts.get("INCOMPLETE_EVIDENCE", 0) + 1
                    continue

        passed.append(c)

    pareto_map: Dict[str, Tuple[int, str, str]] = {}
    obj_vals_map: Dict[str, Dict[str, Optional[float]]] = {}
    not_eval_map: Dict[str, List[str]] = {}
    front_counts: Dict[str, int] = {}

    if passed:
        vectors: List[ParetoObjectiveVector] = []
        for c in passed:
            vec, vals, ne = _extract_pareto_vector(c, assess_by_hash.get(c.structure_hash))
            vectors.append(vec)
            obj_vals_map[c.structure_hash] = vals
            not_eval_map[c.structure_hash] = ne
        if cfg.ranking_mode == "pareto_then_potency":
            pareto_map = assign_pareto_fronts(vectors)
            for _, (_, flabel, _) in pareto_map.items():
                front_counts[flabel] = front_counts.get(flabel, 0) + 1

    if cfg.ranking_mode == "pareto_then_potency":
        ordered = sorted(
            passed,
            key=lambda c: (
                pareto_map[c.structure_hash][0],
                -(c.predicted_pIC50 or 0.0),
                c.structure_hash,
            ),
        )
    else:
        ordered = sorted(
            passed,
            key=lambda c: (-(c.predicted_pIC50 or 0.0), c.structure_hash),
        )

    return ordered, pareto_map, obj_vals_map, not_eval_map, front_counts, exclusions, excl_counts


def select_and_rank_with_source_priority(
    existing_candidates: List[ProvisionalCandidate],
    existing_assessments: List[MultiDimensionalAssessmentResult],
    *,
    generated_candidates: Optional[List[ProvisionalCandidate]] = None,
    generated_assessments: Optional[List[MultiDimensionalAssessmentResult]] = None,
    generated_provenance_by_hash: Optional[Dict[str, GeneratedProvenanceMetadata]] = None,
    generated_proposed_count: int = 0,
    generated_valid_count: int = 0,
    generated_validated_count: int = 0,
    generated_rejected_count: int = 0,
    generation_status: GenerationStatus = "GENERATION_NOT_REQUIRED",
    generation_trigger_reason: Optional[str] = None,
    generation_not_required_reason: Optional[str] = None,
    existing_qualified_count_override: Optional[int] = None,
    candidate_shortfall_before_generation: int = 0,
    policy: Optional[SelectionPolicyConfig] = None,
) -> ShortlistSelectionResult:
    """
    Rank EXISTING_LIBRARY candidates first, then fill remaining slots (up to top_k)
    with qualifying GENERATED candidates under the exact same eligibility criteria.
    """
    cfg = policy or SelectionPolicyConfig()
    bm_spec = cfg.benchmark_spec or get_target_benchmark_spec(
        cfg.target_id, threshold_override=cfg.min_pic50_threshold
    )
    existing_assess_by_hash = {a.structure_hash: a for a in existing_assessments}
    gen_assess_by_hash = {a.structure_hash: a for a in (generated_assessments or [])}
    prov_map = generated_provenance_by_hash or {}

    existing_hashes = {c.structure_hash for c in existing_candidates}
    gen_list_raw = list(generated_candidates or [])

    scaffolds: Dict[str, str] = {
        c.structure_hash: compute_bemis_murcko_scaffold(c.standardized_smiles)
        for c in existing_candidates + gen_list_raw
    }
    unique_eligible_scaffolds = len({s for s in scaffolds.values() if s != "INVALID_SMILES"})

    if cfg.ranking_mode == "none":
        exclusions = [
            CandidateExclusionRecord(
                structure_hash=c.structure_hash,
                primary_compound_id=c.primary_compound_id,
                candidate_origin="EXISTING_LIBRARY",
                predicted_pIC50=c.predicted_pIC50,
                bemis_murcko_scaffold=scaffolds[c.structure_hash],
                exclusion_reason="NO_SHORTLIST_SELECTION_PERFORMED",
            )
            for c in existing_candidates
        ]
        return ShortlistSelectionResult(
            policy=cfg,
            benchmark_spec=bm_spec,
            selection_performed=False,
            selection_ordering_label="no_shortlist_selection_performed",
            generation_status="GENERATION_NOT_REQUIRED",
            generation_not_required_reason="Ranking mode set to 'none'; no shortlist selection requested.",
            requested_candidate_count=cfg.top_k,
            requested_count=cfg.top_k,
            total_eligible_candidates=len(existing_candidates),
            passed_threshold_count=0,
            selected_count=0,
            final_selected_count=0,
            excluded_count=len(existing_candidates),
            exclusion_reason_counts={"NO_SHORTLIST_SELECTION_PERFORMED": len(existing_candidates)} if existing_candidates else {},
            unique_scaffolds_in_eligible=unique_eligible_scaffolds,
            unique_scaffolds_in_shortlist=0,
            exclusions=exclusions,
        )

    # Deduplicate generated candidates against existing library
    gen_dedup: List[ProvisionalCandidate] = []
    exclusions: List[CandidateExclusionRecord] = []
    excl_counts: Dict[str, int] = {}
    seen_gen: set[str] = set()
    for gc in gen_list_raw:
        if gc.structure_hash in existing_hashes or gc.structure_hash in seen_gen:
            exclusions.append(
                CandidateExclusionRecord(
                    structure_hash=gc.structure_hash,
                    primary_compound_id=gc.primary_compound_id,
                    candidate_origin="GENERATED",
                    predicted_pIC50=gc.predicted_pIC50,
                    bemis_murcko_scaffold=scaffolds[gc.structure_hash],
                    exclusion_reason="DUPLICATE_OF_EXISTING_LIBRARY",
                )
            )
            excl_counts["DUPLICATE_OF_EXISTING_LIBRARY"] = excl_counts.get("DUPLICATE_OF_EXISTING_LIBRARY", 0) + 1
            continue
        seen_gen.add(gc.structure_hash)
        gen_dedup.append(gc)

    # Tier 1: Existing library
    ex_ord, ex_pmap, ex_ovals, ex_ne, ex_fcounts, ex_excl, ex_ec = _rank_pool(
        existing_candidates, existing_assess_by_hash, cfg, scaffolds, "EXISTING_LIBRARY"
    )
    exclusions.extend(ex_excl)
    for k, v in ex_ec.items():
        excl_counts[k] = excl_counts.get(k, 0) + v

    # Tier 2: Generated candidates (exact same eligibility criteria)
    ge_ord, ge_pmap, ge_ovals, ge_ne, ge_fcounts, ge_excl, ge_ec = _rank_pool(
        gen_dedup, gen_assess_by_hash, cfg, scaffolds, "GENERATED"
    )
    exclusions.extend(ge_excl)
    for k, v in ge_ec.items():
        excl_counts[k] = excl_counts.get(k, 0) + v

    combined_front_counts = dict(ex_fcounts)
    for k, v in ge_fcounts.items():
        combined_front_counts[k] = combined_front_counts.get(k, 0) + v

    scaffold_counts: Dict[str, int] = {}
    selected_entries: List[ShortlistCandidateEntry] = []
    selected_objs: List[ProvisionalCandidate] = []
    shortlist_scaffolds: set[str] = set()
    existing_selected = 0
    generated_selected = 0

    def _consume_pool(
        ordered_pool: List[ProvisionalCandidate],
        pmap: Dict[str, Tuple[int, str, str]],
        ovals_map: Dict[str, Dict[str, Optional[float]]],
        ne_map: Dict[str, List[str]],
        assess_lookup: Dict[str, MultiDimensionalAssessmentResult],
        origin: CandidateOrigin,
    ) -> None:
        nonlocal existing_selected, generated_selected
        for c in ordered_pool:
            scaf = scaffolds[c.structure_hash]
            p_info = pmap.get(c.structure_hash)
            p_front = p_info[0] if p_info else None

            if cfg.top_k is not None and cfg.top_k > 0 and len(selected_entries) >= cfg.top_k:
                exclusions.append(
                    CandidateExclusionRecord(
                        structure_hash=c.structure_hash,
                        primary_compound_id=c.primary_compound_id,
                        candidate_origin=origin,
                        predicted_pIC50=c.predicted_pIC50,
                        bemis_murcko_scaffold=scaf,
                        pareto_front=p_front,
                        exclusion_reason="EXCEEDED_TOP_K",
                    )
                )
                excl_counts["EXCEEDED_TOP_K"] = excl_counts.get("EXCEEDED_TOP_K", 0) + 1
                continue

            if cfg.max_per_scaffold is not None and cfg.max_per_scaffold > 0:
                if scaffold_counts.get(scaf, 0) >= cfg.max_per_scaffold:
                    exclusions.append(
                        CandidateExclusionRecord(
                            structure_hash=c.structure_hash,
                            primary_compound_id=c.primary_compound_id,
                            candidate_origin=origin,
                            predicted_pIC50=c.predicted_pIC50,
                            bemis_murcko_scaffold=scaf,
                            pareto_front=p_front,
                            exclusion_reason="SCAFFOLD_QUOTA_EXCEEDED",
                        )
                    )
                    excl_counts["SCAFFOLD_QUOTA_EXCEEDED"] = excl_counts.get("SCAFFOLD_QUOTA_EXCEEDED", 0) + 1
                    continue

            scaffold_counts[scaf] = scaffold_counts.get(scaf, 0) + 1
            shortlist_scaffolds.add(scaf)
            rank_num = len(selected_entries) + 1
            ov = ovals_map.get(c.structure_hash, {})
            ne = ne_map.get(c.structure_hash, [])
            assess = assess_lookup.get(c.structure_hash)
            cal_prob, prob_status, rel_cat, cohort_note = _extract_calibrated_activity_and_reliability(
                c, assess, origin
            )

            if origin == "EXISTING_LIBRARY":
                existing_selected += 1
            else:
                generated_selected += 1

            selected_entries.append(
                ShortlistCandidateEntry(
                    shortlist_rank=rank_num,
                    candidate_origin=origin,
                    structure_hash=c.structure_hash,
                    primary_compound_id=c.primary_compound_id,
                    standardized_smiles=c.standardized_smiles,
                    predicted_pIC50=float(c.predicted_pIC50 or 0.0),
                    calibrated_activity_probability=cal_prob,
                    activity_probability_status=prob_status,  # type: ignore[arg-type]
                    prediction_uncertainty="UNCERTAINTY_NOT_ESTIMATED",
                    ad_status=c.ad_status,
                    model_reliability_category=rel_cat,
                    supporting_validation_cohort=cohort_note,
                    bemis_murcko_scaffold=scaf,
                    pareto_front=p_front,
                    pareto_front_label=p_info[1] if p_info else None,
                    pareto_tradeoff_note=p_info[2] if p_info else None,
                    evaluated_objective_count=6 - len(ne),
                    total_pareto_objectives=6,
                    aqsoldb_logS=ov.get("aqsoldb_logS"),
                    caco2_logPapp=ov.get("caco2_logPapp"),
                    herg_risk_probability=ov.get("herg_risk_probability"),
                    ames_risk_probability=ov.get("ames_risk_probability"),
                    qed=ov.get("qed"),
                    not_evaluated_objectives=ne,
                    generated_provenance=prov_map.get(c.structure_hash) if origin == "GENERATED" else None,
                )
            )
            selected_objs.append(c.model_copy(update={"provisional_rank": rank_num}))

    # Existing library ALWAYS first, then qualifying generated candidates
    _consume_pool(ex_ord, ex_pmap, ex_ovals, ex_ne, existing_assess_by_hash, "EXISTING_LIBRARY")
    _consume_pool(ge_ord, ge_pmap, ge_ovals, ge_ne, gen_assess_by_hash, "GENERATED")

    ordering_label = (
        "existing_library_first_then_generated_pareto_potency"
        if cfg.ranking_mode == "pareto_then_potency"
        else "existing_library_first_then_generated_potency_desc"
    )
    req_count = cfg.top_k if (cfg.top_k is not None and cfg.top_k > 0) else None
    shortfall = max(0, req_count - len(selected_entries)) if req_count is not None else 0
    ex_qual = existing_qualified_count_override if existing_qualified_count_override is not None else len(ex_ord)

    return ShortlistSelectionResult(
        policy=cfg,
        benchmark_spec=bm_spec,
        selection_performed=True,
        selection_ordering_label=ordering_label,
        generation_status=generation_status,
        generation_trigger_reason=generation_trigger_reason,
        generation_not_required_reason=generation_not_required_reason,
        requested_candidate_count=req_count,
        existing_qualified_count=ex_qual,
        candidate_shortfall_before_generation=candidate_shortfall_before_generation,
        generated_proposed_count=generated_proposed_count,
        generated_valid_count=generated_valid_count or generated_validated_count,
        generated_unique_count=len(gen_dedup),
        generated_benchmark_pass_count=len(ge_ord),
        generated_rejected_count=generated_rejected_count + len(ge_excl) + (len(gen_list_raw) - len(gen_dedup)),
        final_selected_count=len(selected_entries),
        final_shortfall_count=shortfall,
        requested_count=req_count,
        total_eligible_candidates=len(existing_candidates) + len(gen_dedup),
        passed_threshold_count=len(ex_ord) + len(ge_ord),
        selected_count=len(selected_entries),
        existing_selected_count=existing_selected,
        generated_selected_count=generated_selected,
        shortfall_count=shortfall,
        excluded_count=len(exclusions),
        exclusion_reason_counts=excl_counts,
        unique_scaffolds_in_eligible=unique_eligible_scaffolds,
        unique_scaffolds_in_shortlist=len(shortlist_scaffolds),
        pareto_front_counts_in_eligible=combined_front_counts,
        shortlist_candidates=selected_entries,
        selected_candidate_objects=selected_objs,
        not_qualified_exploratory=[
            e
            for e in exclusions
            if e.exclusion_reason in ("OUT_OF_DOMAIN_EXCLUDED", "MISSING_MANDATORY_SAFETY_ENDPOINT", "INCOMPLETE_EVIDENCE")
        ],
        exclusions=exclusions,
    )


def run_conditional_screening_selection(
    existing_candidates: List[ProvisionalCandidate],
    existing_assessments: List[MultiDimensionalAssessmentResult],
    *,
    policy: Optional[SelectionPolicyConfig] = None,
    generator_fn: Optional[
        Callable[
            [int, set[str]],
            Tuple[
                List[ProvisionalCandidate],
                List[MultiDimensionalAssessmentResult],
                Dict[str, GeneratedProvenanceMetadata],
                int,
                int,
                int,
            ],
        ]
    ] = None,
) -> ShortlistSelectionResult:
    """
    Two-stage conditional screening orchestrator:
      Stage 1: Evaluate EXISTING_LIBRARY against target-specific benchmark.
      Stage 2: Invoke generator_fn(shortfall, existing_hashes) ONLY if
               existing_qualified_count < requested_candidate_count.
    """
    cfg = policy or SelectionPolicyConfig()
    prelim = select_and_rank_with_source_priority(
        existing_candidates=existing_candidates,
        existing_assessments=existing_assessments,
        policy=cfg,
    )

    if not prelim.selection_performed or cfg.top_k is None or cfg.top_k <= 0:
        return prelim.model_copy(
            update={
                "generation_status": "GENERATION_NOT_REQUIRED",
                "generation_not_required_reason": "No bounded Top-K shortfall requested; existing library evaluated.",
            }
        )

    existing_qual = prelim.selected_count
    shortfall_before = max(0, cfg.top_k - existing_qual)

    if shortfall_before == 0:
        return prelim.model_copy(
            update={
                "generation_status": "GENERATION_NOT_REQUIRED",
                "generation_not_required_reason": (
                    f"Existing library provided {existing_qual} qualifying candidates >= requested {cfg.top_k}."
                ),
                "existing_qualified_count": existing_qual,
                "candidate_shortfall_before_generation": 0,
            }
        )

    trigger_reason = (
        f"Existing library provided {existing_qual} qualifying candidates < requested {cfg.top_k} "
        f"(shortfall={shortfall_before})."
    )
    if generator_fn is None:
        return prelim.model_copy(
            update={
                "generation_status": "GENERATION_UNAVAILABLE",
                "generation_trigger_reason": trigger_reason,
                "existing_qualified_count": existing_qual,
                "candidate_shortfall_before_generation": shortfall_before,
            }
        )

    existing_hashes = {c.structure_hash for c in existing_candidates}
    try:
        g_cands, g_assesses, g_prov, g_prop, g_val, g_rej = generator_fn(shortfall_before, existing_hashes)
    except FileNotFoundError:
        return prelim.model_copy(
            update={
                "generation_status": "GENERATION_UNAVAILABLE",
                "generation_trigger_reason": trigger_reason,
                "existing_qualified_count": existing_qual,
                "candidate_shortfall_before_generation": shortfall_before,
            }
        )
    except Exception as exc:
        return prelim.model_copy(
            update={
                "generation_status": "GENERATION_FAILED",
                "generation_trigger_reason": f"{trigger_reason} (Generator error: {type(exc).__name__})",
                "existing_qualified_count": existing_qual,
                "candidate_shortfall_before_generation": shortfall_before,
            }
        )

    final_res = select_and_rank_with_source_priority(
        existing_candidates=existing_candidates,
        existing_assessments=existing_assessments,
        generated_candidates=g_cands,
        generated_assessments=g_assesses,
        generated_provenance_by_hash=g_prov,
        generated_proposed_count=g_prop,
        generated_valid_count=g_val,
        generated_validated_count=g_val,
        generated_rejected_count=g_rej,
        generation_trigger_reason=trigger_reason,
        existing_qualified_count_override=existing_qual,
        candidate_shortfall_before_generation=shortfall_before,
        policy=cfg,
    )
    gen_status: GenerationStatus = (
        "GENERATION_COMPLETED_WITH_QUALIFYING_CANDIDATES"
        if final_res.generated_selected_count > 0
        else "GENERATION_COMPLETED_NO_QUALIFYING_CANDIDATES"
    )
    return final_res.model_copy(update={"generation_status": gen_status})


def select_and_rank_candidates(
    candidates: List[ProvisionalCandidate],
    assessments: List[MultiDimensionalAssessmentResult],
    policy: Optional[SelectionPolicyConfig] = None,
) -> ShortlistSelectionResult:
    """Backward-compatible wrapper ranking EXISTING_LIBRARY candidates."""
    return select_and_rank_with_source_priority(
        existing_candidates=candidates,
        existing_assessments=assessments,
        policy=policy,
    )
