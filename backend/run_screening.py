"""Unified v3.0.0 CLI Runner for DrugAffinity (PowerShell & Kaggle, no FastAPI required).

User-facing inputs:
  - Biological target (`--target`, default `egfr`)
  - Requested candidate count (`--top-k`, default `20`; no hardcoded Top-500 cap)

Internal Source-Priority & Automatic Generative AI Policy:
  1. Screen, validate, predict, and assess EXISTING_LIBRARY compounds first.
  2. Existing qualifying compounds occupy priority positions ahead of GENERATED
     compounds and are never displaced by generated potency alone.
  3. When existing qualifying candidates do not fill `--top-k` (or when slots
     remain), DrugAffinity automatically invokes its internal Generative AI
     (`GenerativeDesignService`), evaluates generated molecules with the EXACT
     SAME prediction, AD, ADMET/toxicity, and eligibility criteria, and appends
     qualifying GENERATED candidates with full provenance.
  4. Never weakens scientific eligibility to fill `--top-k`; reports any
     shortfall honestly.

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe -m backend.run_screening --target egfr --top-k 20

Usage (Kaggle):
    !python -m backend.run_screening --target egfr --top-k 20 --no-open
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.assessment.models import MultiDimensionalAssessmentResult  # noqa: E402
from backend.assessment.safety_gate import MultiDimensionalAssessmentService  # noqa: E402
from backend.cheminformatics.ablation import RepresentationAnalysisService  # noqa: E402
from backend.generative.service import GenerativeDesignService  # noqa: E402
from backend.ml.inference import BioactivityInferenceService, UnsupportedTargetError  # noqa: E402
from backend.physics.docking import PhysicsDockingService, TargetAgnosticDockingRunner, VinaAdapter  # noqa: E402
from backend.physics.protein_preparation import prepare_protein_structure  # noqa: E402
from backend.physics.qualification_docking import (  # noqa: E402
    DockingQualificationRecord,
    detect_available_docking_engine,
)
from backend.screening.target_specific_policies import (  # noqa: E402
    build_qualification_policy_for_target,
)
from backend.targets.target_registry import TargetRegistry  # noqa: E402
from backend.reports import CandidateReportService, ReportConfig  # noqa: E402
from backend.reports.dossier import build_candidate_evidence_dossier  # noqa: E402
from backend.screening.dataset_loader import EgfrDatasetLoader  # noqa: E402
from backend.screening.models import (  # noqa: E402
    DEFAULT_SAFETY_NOTICE,
    ProvisionalCandidate,
    ScreeningRequest,
    ScreeningResult,
)
from backend.screening.qualification import (  # noqa: E402
    CandidateQualificationRecord,
    QualificationPolicyConfig,
    evaluate_candidate_8_gates,
    rank_qualified_candidates_evidence_based,
)
from backend.screening.selection import (  # noqa: E402
    GeneratedProvenanceMetadata,
    SelectionPolicyConfig,
    ShortlistSelectionResult,
    get_target_benchmark_spec,
    run_conditional_screening_selection,
)
from backend.screening.service import (  # noqa: E402
    DEFAULT_REFERENCE_COMPOUND_ID,
    DEFAULT_REFERENCE_NAME,
    DEFAULT_REFERENCE_SMILES,
    TargetScreeningService,
)
from backend.targets.egfr_biology import EgfrBiologyProfiler  # noqa: E402
from backend.visualization import VisualizationConfig, VisualizationDashboardService  # noqa: E402

DEFAULT_PROSPECTIVE_PANEL: List[Dict[str, str]] = [
    {"compound_id": "Cand_Trifluoromethyl", "smiles": "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1"},
    {"compound_id": "Cand_Iso_R", "smiles": "C[C@@H](O)c1ccccc1"},
    {"compound_id": "Cand_Iso_S", "smiles": "C[C@H](O)c1ccccc1"},
    {"compound_id": "Cand_Quinazoline_Analog", "smiles": "COc1cc2ncnc(Nc3ccc(F)cc3)c2cc1OC"},
]


def _parse_candidate_input(raw: str) -> List[Dict[str, Optional[str]]]:
    items: List[Dict[str, Optional[str]]] = []
    for idx, token in enumerate(raw.split(","), start=1):
        part = token.strip()
        if not part:
            continue
        if "=" in part:
            cid, smi = part.split("=", 1)
            items.append({"compound_id": cid.strip() or f"Cand_{idx}", "smiles": smi.strip()})
        else:
            items.append({"compound_id": f"Cand_{idx}", "smiles": part})
    return items


def _collect_candidates(screening_res: ScreeningResult, limit: Optional[int] = None) -> list:
    seen: set[str] = set()
    ordered = []
    pool = (
        list(screening_res.prospective_shortlist)
        + list(screening_res.borderline_review)
        + list(screening_res.retrospective_outer_test)
    )
    for cand in pool:
        if cand.structure_hash not in seen:
            seen.add(cand.structure_hash)
            ordered.append(cand)
    if limit is not None and limit > 0:
        return ordered[:limit]
    return ordered


def _load_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _auto_generate_candidates_if_needed(
    *,
    target_name: str,
    needed_slots: int,
    existing_hashes: set[str],
    inference_svc: BioactivityInferenceService,
    assess_svc: MultiDimensionalAssessmentService,
    model_sha: str,
) -> Tuple[
    List[ProvisionalCandidate],
    List[MultiDimensionalAssessmentResult],
    Dict[str, GeneratedProvenanceMetadata],
    int,
    int,
    int,
    str,
]:
    """
    Automatically invoke GenerativeDesignService when existing library leaves
    unfilled slots, evaluating generated molecules under the exact same pipeline.
    Returns (cands, assessments, provenance_map, proposed, validated, rejected, status_note).
    """
    if needed_slots <= 0:
        return [], [], {}, 0, 0, 0, "NOT_NEEDED (existing library filled requested count)"

    gen_svc = GenerativeDesignService(workspace_root=REPO_ROOT)
    gen_run_id = f"gen-{uuid.uuid4().hex[:12]}"
    gen_ts = datetime.now(timezone.utc).isoformat()
    n_request = max(needed_slots * 2, 20)
    gen_res = gen_svc.design_candidates(
        target_name=target_name,
        n_candidates=n_request,
        mode="auto",
        novel_only=True,
        seed=42,
    )
    proposed = gen_res.n_sampled_raw
    validated = gen_res.n_valid_unique
    rejected = max(0, proposed - validated)

    loader = EgfrDatasetLoader()
    historical_hashes = loader.all_historical_hashes

    gen_cands: List[ProvisionalCandidate] = []
    gen_assesses: List[MultiDimensionalAssessmentResult] = []
    prov_map: Dict[str, GeneratedProvenanceMetadata] = {}

    for idx, g in enumerate(gen_res.candidates, start=1):
        sh = g.structure_hash
        smi = g.standardized_smiles
        pred = inference_svc.predict_smiles(smi, target_id=target_name)
        assess = assess_svc.assess_compound(standardized_smiles=smi, structure_hash=sh)
        known_ref = (sh in historical_hashes) or (sh in existing_hashes)

        gen_cands.append(
            ProvisionalCandidate(
                provisional_rank=None,
                cohort="PROSPECTIVE",
                structure_hash=sh,
                standardized_smiles=smi,
                primary_compound_id=f"GEN_{idx:03d}_{sh[:8]}",
                associated_compound_ids=[f"GEN_{idx:03d}_{sh[:8]}"],
                replicate_count=1,
                overlaps_t001_training=False,
                overlaps_t001_test=False,
                overlaps_t001_neither=False,
                predicted_pIC50=pred.predicted_pIC50,
                estimated_ic50_nM=pred.estimated_ic50_nM,
                model_artifact_sha256=model_sha,
                prediction_context="PROSPECTIVE_UNSEEN",
                is_in_sample_prediction=False,
                ensemble_disagreement=pred.ensemble_disagreement,
                reference_compound_id=DEFAULT_REFERENCE_COMPOUND_ID,
                reference_name=DEFAULT_REFERENCE_NAME,
                reference_original_smiles=DEFAULT_REFERENCE_SMILES,
                reference_standardized_smiles=DEFAULT_REFERENCE_SMILES,
                reference_structure_hash="gefitinib_ref",
                tanimoto_similarity_to_reference=None,
                ad_distance=pred.ad_distance,
                ad_status=pred.ad_status,  # type: ignore[arg-type]
                toxicity_gate_status=assess.toxicity_gate_status,
                admet_status=(
                    "NOT_EVALUATED"
                    if assess.admet_developability.developability_state == "NOT_EVALUATED"
                    else "ASSESSED"
                ),
                preclinical_suitability_status="NOT_ESTIMABLE",
                safety_notice=DEFAULT_SAFETY_NOTICE,
            )
        )
        gen_assesses.append(assess)
        prov_map[sh] = GeneratedProvenanceMetadata(
            generator_model=g.source_generator,
            generator_version="v3.0.0",
            generation_run_id=gen_run_id,
            structure_hash=sh,
            novel_vs_t001=g.novel_vs_t001,
            novel_vs_existing_library=(sh not in existing_hashes),
            known_in_reference_collections=known_ref,
            generation_timestamp_utc=gen_ts,
        )

    status_note = (
        f"AUTO_INVOKED (generator={gen_res.generator_used}, run_id={gen_run_id}, "
        f"proposed={proposed}, valid_unique={validated}, rejected={rejected})"
    )
    return gen_cands, gen_assesses, prov_map, proposed, validated, rejected, status_note


def _run_v3_modules_for_shortlist(
    shortlist_candidates: list,
    gen_status_note: str,
    docking_records_by_hash: Optional[Dict[str, DockingQualificationRecord]] = None,
) -> Dict[str, Any]:
    """Run available v3.0.0 analytical modules on shortlisted candidates without fabricating missing data."""
    out: Dict[str, Any] = {}

    # 1. EGFR Mutant & Covalent Profiling (structural motif profiling, not mutant pIC50 regression)
    try:
        bio_profiler = EgfrBiologyProfiler()
        cov_count = 0
        t790m_compat = 0
        c797s_risk = 0
        for c in shortlist_candidates:
            prof = bio_profiler.profile_smiles(c.standardized_smiles)
            if getattr(prof, "covalent_warhead_detected", False):
                cov_count += 1
            if getattr(prof, "t790m_compatibility_flag", "") in ("FAVORABLE", "COMPATIBLE", "POTENTIAL"):
                t790m_compat += 1
            if getattr(prof, "c797s_liability_flag", False):
                c797s_risk += 1
        out["egfr_biology"] = {
            "status": "RAN" if shortlist_candidates else "SKIPPED_EMPTY_SHORTLIST",
            "n": len(shortlist_candidates),
            "method": "EgfrBiologyProfiler (structural warhead & mutant motif rules; NOT mutant pIC50 model)",
            "summary": f"covalent_warhead={cov_count}/{len(shortlist_candidates)}, t790m_motif={t790m_compat}, c797s_flag={c797s_risk}",
        }
    except Exception as exc:
        out["egfr_biology"] = {"status": f"UNAVAILABLE ({type(exc).__name__})", "n": 0, "method": "EgfrBiologyProfiler", "summary": "N/A"}

    # 2. GNN / Representation Attribution
    try:
        repr_svc = RepresentationAnalysisService(workspace_root=REPO_ROOT)
        gnn_ran = 0
        sample_atoms: List[str] = []
        for c in shortlist_candidates[:5]:
            info = repr_svc.analyze_molecule(c.standardized_smiles)
            if info.top_positive_atoms:
                gnn_ran += 1
                sample_atoms.append(f"{(c.primary_compound_id or c.structure_hash)[:10]}:{len(info.top_positive_atoms)} atoms")
        out["gnn_attribution"] = {
            "status": "RAN" if gnn_ran > 0 else "UNAVAILABLE (no active GNN attribution output)",
            "n": min(5, len(shortlist_candidates)),
            "method": "RepresentationAnalysisService (Morgan ECFP4 vs GNN substructure attribution)",
            "summary": "; ".join(sample_atoms) if sample_atoms else "No GNN atom weights available",
        }
    except Exception as exc:
        out["gnn_attribution"] = {"status": f"UNAVAILABLE ({type(exc).__name__})", "n": 0, "method": "RepresentationAnalysisService", "summary": "N/A"}

    # 3. Generative AI Integration Status
    out["generative"] = {
        "status": gen_status_note,
        "n": 0,
        "method": "GenerativeDesignService (automatic fill under identical scientific eligibility)",
        "summary": gen_status_note,
    }

    # 4. Physics / Real AutoDock Vina Docking (v3.3/v3.4 TargetAgnosticDockingRunner)
    if docking_records_by_hash:
        recs = list(docking_records_by_hash.values())
        status_counts: Dict[str, int] = {}
        for dr in recs:
            status_counts[dr.docking_status] = status_counts.get(dr.docking_status, 0) + 1
        engine_label = next((f"{dr.docking_software} ({dr.docking_version})" for dr in recs if dr.docking_software), "unavailable")
        out["physics"] = {
            "status": f"RAN ({', '.join(f'{k}={v}' for k, v in sorted(status_counts.items()))})",
            "n": len(recs),
            "method": f"TargetAgnosticDockingRunner + {engine_label} (Gemmi/Meeko PDBQT + donor/acceptor H-bonds)",
            "summary": f"Docked {len(recs)} shortlisted candidate(s); statuses={status_counts}",
        }
    else:
        try:
            phys_svc = PhysicsDockingService()
            ok_count = 0
            for c in shortlist_candidates[:5]:
                dres = phys_svc.prepare_and_dock(c.standardized_smiles, target_pdb_id="4WKQ")
                if dres is not None:
                    ok_count += 1
            out["physics"] = {
                "status": "RAN (BINARY_UNAVAILABLE_FALLBACK)" if ok_count > 0 else "UNAVAILABLE",
                "n": min(5, len(shortlist_candidates)),
                "method": "PhysicsDockingService (ETKDGv3 3D conformer + SA_Score; no vina/smina/gnina kcal/mol)",
                "summary": f"3D conformer & SA_Score computed for {ok_count}/{min(5, len(shortlist_candidates))} top shortlisted compounds",
            }
        except Exception as exc:
            out["physics"] = {"status": f"UNAVAILABLE ({type(exc).__name__})", "n": 0, "method": "PhysicsDockingService", "summary": "N/A"}

    return out


def _build_v3_summary_pages(
    screening_res: ScreeningResult,
    selection_res: ShortlistSelectionResult,
    eval_report: Optional[Dict[str, Any]],
    ranking_report: Optional[Dict[str, Any]],
    rel_bins_raw: Optional[Dict[str, Any]],
    v3_modules: Dict[str, Any],
    qualification_records: Optional[List[CandidateQualificationRecord]] = None,
    qualified_ranked: Optional[List[CandidateQualificationRecord]] = None,
) -> List[Tuple[str, List[str]]]:
    """Build structured v3.0.0 PDF summary pages with full provenance, origin & reliability."""
    pages: List[Tuple[str, List[str]]] = []

    # Page 1: Dataset Provenance, Exclusions & Plan 6.7 Retrospective Benchmark Metrics
    p1: List[str] = [
        "1. DATASET PROVENANCE & EXCLUSION RECONCILIATION",
        f"  - Mode: {screening_res.summary.mode} | Target: {screening_res.summary.target_metadata.target_name} ({screening_res.summary.target_metadata.target_id})",
        f"  - T001 Records Loaded: {screening_res.summary.total_submitted_or_loaded} | Eligible Unique Benchmark Structures: {selection_res.total_eligible_candidates}",
        f"  - T001 Dataset NEITHER / Discordant Exclusions: {screening_res.summary.failed} records",
        f"  - Shortlist Selection Exclusions: {selection_res.excluded_count} ({selection_res.exclusion_reason_counts})",
        "",
        "2. RETROSPECTIVE HELD-OUT OUTER TEST BENCHMARK (UNFILTERED COHORT)",
    ]
    if eval_report:
        om = eval_report.get("overall_metrics", {})
        cis = eval_report.get("scaffold_bootstrap_95_ci", {})
        mae_ci = cis.get("mae_w", {})
        p1.extend([
            f"  - Sample Size: {om.get('n_records', '?')} records / {om.get('n_unique_structures', '?')} unique structures",
            f"  - MAE_w = {om.get('mae_w', 0):.4f} [95% CI: {mae_ci.get('ci_lower', 0):.4f}, {mae_ci.get('ci_upper', 0):.4f}] (lower is better)",
            f"  - RMSE_w = {om.get('rmse_w', 0):.4f} | R2_w = {om.get('r2_w', 0):.4f} | Spearman rho_s = {om.get('spearman_rho_s', 0):.4f}",
            "  - Weighted R2 Formula: R2_w = 1 - [sum wi(yi - y_hat_i)^2 / sum wi(yi - y_bar_w)^2]",
        ])
    if ranking_report:
        strata = ranking_report.get("strata", {})
        ov = strata.get("overall", {}).get("structure_aware_bootstrap", {})
        p1.extend([
            "",
            "3. PLAN 6.7 RANKING & ENRICHMENT METRICS (pIC50 >= 6.0 & >= 8.0; B=2000 structure bootstrap)",
            f"  - Overall (n={strata.get('overall', {}).get('n_unique_structures', '?')}): "
            f"Spearman={ov.get('spearman_rho', {}).get('point_estimate', 0):.4f}, "
            f"Kendall={ov.get('kendall_tau_b', {}).get('point_estimate', 0):.4f}, "
            f"NDCG@10={ov.get('ndcg_at_10', {}).get('point_estimate', 0):.4f}, "
            f"Prec>=6@10={ov.get('precision_ge6_at_10', {}).get('point_estimate', 0):.4f}",
        ])
        for ad_key in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
            st = strata.get(ad_key, {})
            n_u = st.get("n_unique_structures", 0)
            st_b = st.get("structure_aware_bootstrap", {})
            if n_u < 10:
                p1.append(f"  - {ad_key} (n={n_u} < 10): INSUFFICIENT_SAMPLE — stats suppressed.")
            else:
                p1.append(
                    f"  - {ad_key} (n={n_u}): Spearman={st_b.get('spearman_rho', {}).get('point_estimate', 0):.4f}, "
                    f"Kendall={st_b.get('kendall_tau_b', {}).get('point_estimate', 0):.4f}"
                )
    if rel_bins_raw:
        p1.append(f"\n4. RELIABILITY ARTIFACT: LOADED ({rel_bins_raw.get('endpoints_count', 0)} endpoints; v4_blocker_resolved={rel_bins_raw.get('v4_blocker_resolved')})")
    pages.append(("DrugAffinity v3.0.0 — Benchmark Evaluation, Provenance & Plan 6.7 Metrics", p1))

    # Page 2: Target-Specific Benchmark, Conditional Generative AI & Source-Priority Shortlist
    bm = selection_res.benchmark_spec
    p2: List[str] = [
        "1. TARGET-SPECIFIC BENCHMARK & CONDITIONAL GENERATIVE AI STATUS",
        f"  - Target: {bm.target_id.upper()} | Endpoint: {bm.endpoint_name} ({bm.measurement_type})",
        f"  - Benchmark Threshold: {bm.direction} >= {bm.threshold_value} {bm.units}",
        f"  - Justification: {bm.threshold_justification}",
        f"  - Requested Candidate Count: {selection_res.requested_candidate_count or 'ALL'} | "
        f"Existing Qualified: {selection_res.existing_qualified_count} | "
        f"Shortfall Before Generation: {selection_res.candidate_shortfall_before_generation}",
        (
            "  - GENERATIVE AI: NOT REQUIRED — EXISTING COMPOUNDS SATISFIED THE REQUESTED SELECTION CRITERIA."
            if selection_res.generation_status == "GENERATION_NOT_REQUIRED"
            else f"  - Generation Status: {selection_res.generation_status} | Reason: {selection_res.generation_trigger_reason}"
        ),
        f"  - Generated Accounting: proposed={selection_res.generated_proposed_count}, valid={selection_res.generated_valid_count}, "
        f"unique={selection_res.generated_unique_count}, benchmark_pass={selection_res.generated_benchmark_pass_count}, rejected={selection_res.generated_rejected_count}",
        f"  - Final Selection: selected={selection_res.final_selected_count} "
        f"(EXISTING_LIBRARY={selection_res.existing_selected_count}, GENERATED={selection_res.generated_selected_count}, "
        f"final_shortfall={selection_res.final_shortfall_count})",
        f"  - Policy: {selection_res.policy.source_priority_policy} | Ordering: {selection_res.selection_ordering_label}",
        f"  - Scaffold Diversity: {selection_res.unique_scaffolds_in_shortlist} unique scaffolds in shortlist "
        f"(max_per_scaffold={selection_res.policy.max_per_scaffold})",
        f"  - Governance: {selection_res.source_priority_governance_note}",
        "",
        "2. RANKED CANDIDATES (ORIGIN, POTENCY, CALIBRATED PROBABILITY, RELIABILITY & PARETO):",
        "Rk | Origin           | ID           | pIC50 | P(act)  | AD          | Reliability                    | Pareto",
        "-" * 108,
    ]
    for sc in selection_res.shortlist_candidates[:25]:
        cid = (sc.primary_compound_id or sc.structure_hash)[:12]
        pact = f"{sc.calibrated_activity_probability:.3f}" if sc.calibrated_activity_probability is not None else "NOT_CAL"
        pf = sc.pareto_front_label or "N/A"
        p2.append(
            f"{sc.shortlist_rank:<2} | {sc.candidate_origin:<16} | {cid:<12} | {sc.predicted_pIC50:5.2f} | {pact:<7} | "
            f"{sc.ad_status:<11} | {sc.model_reliability_category[:30]:<30} | {pf} ({sc.evaluated_objective_count}/6)"
        )
    if len(selection_res.shortlist_candidates) > 25:
        p2.append(f"... ({len(selection_res.shortlist_candidates) - 25} more candidates saved in CSV/JSON/audit)")
    if selection_res.not_qualified_exploratory:
        p2.append("")
        p2.append(
            f"3. NOT_QUALIFIED / INCOMPLETE_EVIDENCE EXPLORATORY SECTION "
            f"(EXCLUDED FROM QUALIFIED SHORTLIST: n={len(selection_res.not_qualified_exploratory)}):"
        )
        for nq in selection_res.not_qualified_exploratory[:10]:
            cid = (nq.primary_compound_id or nq.structure_hash)[:12]
            p2.append(
                f"  - {cid} ({nq.candidate_origin}) | pIC50={nq.predicted_pIC50 or 0:.2f} | "
                f"reason={nq.exclusion_reason} [NOT_QUALIFIED]"
            )
    pages.append(("DrugAffinity v3.0.0 — Source-Priority Shortlist, Origin & Reliability", p2))

    # Page 3: v3.0.0 Analytical Modules Status & Scientific Limitations
    p3: List[str] = ["V3.0.0 ANALYTICAL MODULES EXECUTION STATUS (NO FABRICATED RESULTS):", ""]
    for key, label in [
        ("egfr_biology", "EGFR Mutant & Covalent Profiling"),
        ("gnn_attribution", "GNN Substructure Attribution"),
        ("generative", "Automatic Generative AI Integration"),
        ("physics", "3D ETKDGv3 Conformer & SA_Score Prep"),
    ]:
        mod = v3_modules.get(key, {})
        p3.extend([
            f"* {label}:",
            f"    Status:  {mod.get('status', 'UNAVAILABLE')} (evaluated n={mod.get('n', 0)})",
            f"    Method:  {mod.get('method', 'N/A')}",
            f"    Output:  {mod.get('summary', 'N/A')}",
            "",
        ])
    p3.extend([
        "REMAINING SCIENTIFIC LIMITATIONS:",
        "- preclinical_suitability_status = NOT_ESTIMABLE; prediction_uncertainty = UNCERTAINTY_NOT_ESTIMATED unless validated.",
        "- RF ensemble disagreement and AD Tanimoto similarity are NEVER reported as probability of accuracy.",
        "- Retrospective T001 evaluation is in-silico only; wet-lab potency/ADMET confirmation is required.",
    ])
    pages.append(("DrugAffinity v3.0.0 — Analytical Modules Status & Scientific Limitations", p3))

    # Page 4: v3.4 8-Gate Scientific Qualification & Real AutoDock Vina Docking Details
    if qualification_records is not None:
        q_ranked = qualified_ranked or []
        engine_det = detect_available_docking_engine() or "NONE_INSTALLED (DOCKING_NOT_EVALUATED)"
        p4: List[str] = [
            "1. V3.4 8-GATE SCIENTIFIC QUALIFICATION & SOURCE-NEUTRAL RANKING",
            f"  - Docking Engine Detected: {engine_det}",
            f"  - Evaluated Candidates: {len(qualification_records)} | Qualified (8/8 Gates PASS): {len(q_ranked)} | "
            f"Not Qualified (Exploratory): {len(qualification_records) - len(q_ranked)}",
            "  - Policy: Origin (EXISTING_LIBRARY vs GENERATED) NEVER determines final rank after 8-gate qualification.",
            "  - Gates: (1) Identity (2) Potency (3) AD (4) Validated Docking (5) Mandatory Safety (6) Stability/Alerts (7) Synthesis (8) BioAccess",
            "",
            "2. CANDIDATE-BY-CANDIDATE QUALIFICATION STATUS:",
            "ID           | Origin           | DockStatus        | Score(kcal) | FP       | Gates | Final",
            "-" * 104,
        ]
        for qr in qualification_records:
            p_cnt = sum(1 for g in qr.gates if g.status == "PASS")
            sc_txt = (
                f"{qr.docking.docking_score_kcal_mol:7.3f}"
                if qr.docking.docking_score_kcal_mol is not None
                else "  N/A  "
            )
            fp_txt = (qr.docking.protocol_fingerprint or "N/A")[:8]
            p4.append(
                f"{qr.candidate_id[:12]:<12} | {qr.candidate_origin:<16} | {qr.docking.docking_status:<17} | "
                f"{sc_txt:<11} | {fp_txt:<8} | {p_cnt}/8   | {qr.final_qualification_status}"
            )
        p4.extend([
            "",
            "3. REAL AUTODOCK VINA DOCKING DETAILS (H-Bonds, Pocket Contacts, Clashes):",
            "-" * 104,
        ])
        for qr in qualification_records:
            dr = qr.docking
            if dr.docking_score_kcal_mol is None:
                p4.append(f"  {qr.candidate_id[:14]}: {dr.docking_status} ({dr.pose_confidence_or_validation})")
                continue
            hb = ", ".join(dr.hydrogen_bonds[:2]) if dr.hydrogen_bonds else "None"
            ct = ", ".join(dr.contact_residues[:6]) if dr.contact_residues else "None"
            cl = str(len(dr.steric_clashes))
            p4.append(
                f"  {qr.candidate_id[:12]} | {dr.docking_software or 'vina'} {dr.docking_score_kcal_mol:.3f} kcal/mol "
                f"| valid={dr.protocol_validated} | clashes={cl} | H-bonds: {hb} | Contacts: {ct}"
            )
        p4.append(
            "Note: Vina kcal/mol scores are static scoring-function estimates, NOT experimental Kd/IC50 or clinical efficacy."
        )
        pages.append(("DrugAffinity v3.4 — 8-Gate Qualification & Real Docking Details", p4))

    return pages


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified DrugAffinity v3.0.0 CLI runner (target + requested candidate count)."
    )
    parser.add_argument("--target", type=str, default=None, help="Target name (prompted if omitted; default: egfr)")
    parser.add_argument("--top-k", type=int, default=None, help="Requested ranked candidate count (prompted if omitted; 0 = all qualifying, default: 20)")
    parser.add_argument("--mode", choices=["retrospective", "prospective"], default="retrospective")
    parser.add_argument("--smiles", type=str, default=None, help="Comma-separated SMILES or id=SMILES (prospective mode)")
    parser.add_argument("--ranking-mode", choices=["pareto_then_potency", "potency_only", "none"], default="pareto_then_potency")
    parser.add_argument("--min-pic50", type=float, default=6.0, help="Benchmark activity threshold (default: 6.0)")
    parser.add_argument("--max-per-scaffold", type=int, default=2, help="Bemis-Murcko scaffold quota (0 = no cap, default: 2)")
    parser.add_argument("--max-benchmark", type=int, default=0, help="Optional cap on benchmark cohort for quick tests (0 = ALL 1105)")
    parser.add_argument("--docking-exhaustiveness", type=int, default=4, help="AutoDock Vina exhaustiveness (default: 4)")
    parser.add_argument("--docking-limit", type=int, default=0, help="Optional cap on shortlisted candidates docked (0 = ALL shortlisted)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "egfr" / "retrospective_run",
        help="Output directory for visualizations and reports",
    )
    parser.add_argument("--no-open", action="store_true", help="Do not open PDF/folder automatically")
    args = parser.parse_args(argv)

    if args.target is None:
        raw_target = input("Enter target name [egfr]: ").strip() if sys.stdin.isatty() else ""
        args.target = raw_target or "egfr"
    if args.top_k is None:
        raw_top_k = input("Enter number of top candidates [20]: ").strip() if sys.stdin.isatty() else ""
        args.top_k = int(raw_top_k) if raw_top_k else 20

    screening_svc = TargetScreeningService()
    inference_svc = BioactivityInferenceService(workspace_root=REPO_ROOT)
    assess_svc = MultiDimensionalAssessmentService(models_dir=REPO_ROOT / "models" / "assessment")

    try:
        if args.mode == "prospective":
            candidates = _parse_candidate_input(args.smiles) if args.smiles else [dict(x) for x in DEFAULT_PROSPECTIVE_PANEL]
            screening_res = screening_svc.screen_prospective(
                ScreeningRequest(
                    target_name=args.target,
                    candidates=candidates,
                    top_n=max(1, len(candidates)),
                    min_predicted_pic50=args.min_pic50,
                    include_borderline=True,
                )
            )
        else:
            max_recs = None if (not args.max_benchmark or args.max_benchmark <= 0 or args.max_benchmark > 200) else max(150, args.max_benchmark * 8)
            print("Running retrospective audit across T001 EGFR dataset...")
            screening_res = screening_svc.audit_retrospective_t001(
                ScreeningRequest(
                    target_name=args.target,
                    top_n=max(1, args.max_benchmark if args.max_benchmark > 0 else 5000),
                    min_predicted_pic50=args.min_pic50,
                    include_borderline=True,
                ),
                max_records=max_recs,
            )
    except UnsupportedTargetError as exc:
        print(f"Error: {exc}")
        return 1

    bench_limit = args.max_benchmark if args.max_benchmark and args.max_benchmark > 0 else None
    benchmark_candidates = _collect_candidates(screening_res, limit=bench_limit)
    total_cands = len(benchmark_candidates)
    print(f"Assessing {total_cands} unique EXISTING_LIBRARY structures across toxicity & ADMET endpoints...")
    assessments: List[MultiDimensionalAssessmentResult] = []
    for idx, c in enumerate(benchmark_candidates, start=1):
        assessments.append(
            assess_svc.assess_compound(
                standardized_smiles=c.standardized_smiles,
                structure_hash=c.structure_hash,
            )
        )
        if idx % 50 == 0 or idx == total_cands:
            print(f"  Assessed {idx}/{total_cands} candidates...", flush=True)

    bm_spec = get_target_benchmark_spec(args.target, threshold_override=args.min_pic50)
    policy = SelectionPolicyConfig(
        target_id=args.target,
        ranking_mode=args.ranking_mode,
        min_pic50_threshold=bm_spec.threshold_value,
        top_k=args.top_k,
        max_per_scaffold=args.max_per_scaffold,
        benchmark_spec=bm_spec,
    )

    model_sha = screening_res.summary.target_metadata.model_artifact_sha256
    gen_cands_holder: List[ProvisionalCandidate] = []
    gen_assesses_holder: List[MultiDimensionalAssessmentResult] = []

    def _conditional_gen_callback(shortfall_needed: int, existing_hashes: set[str]):
        gc, ga, gprov, gprop, gval, grej, _ = _auto_generate_candidates_if_needed(
            target_name=args.target,
            needed_slots=shortfall_needed,
            existing_hashes=existing_hashes,
            inference_svc=inference_svc,
            assess_svc=assess_svc,
            model_sha=model_sha,
        )
        gen_cands_holder.extend(gc)
        gen_assesses_holder.extend(ga)
        return gc, ga, gprov, gprop, gval, grej

    selection_res = run_conditional_screening_selection(
        existing_candidates=benchmark_candidates,
        existing_assessments=assessments,
        policy=policy,
        generator_fn=_conditional_gen_callback,
    )
    gen_assesses = gen_assesses_holder
    gen_status_note = (
        "GENERATIVE AI: NOT REQUIRED — EXISTING COMPOUNDS SATISFIED THE REQUESTED SELECTION CRITERIA."
        if selection_res.generation_status == "GENERATION_NOT_REQUIRED"
        else f"{selection_res.generation_status} (proposed={selection_res.generated_proposed_count}, pass={selection_res.generated_benchmark_pass_count})"
    )
    print(
        f"Conditional Selection ({selection_res.generation_status}): "
        f"requested={selection_res.requested_candidate_count or 'ALL'} | "
        f"existing_qualified={selection_res.existing_qualified_count} | "
        f"selected={selection_res.final_selected_count} "
        f"(EXISTING_LIBRARY={selection_res.existing_selected_count}, "
        f"GENERATED={selection_res.generated_selected_count}, shortfall={selection_res.final_shortfall_count})"
    )

    vis_dir = args.output_dir / "visualizations"
    rep_dir = args.output_dir / "reports"
    rel_bins_path = REPO_ROOT / "data" / "predictions" / "egfr" / "reliability_bins.json"

    report_candidates = (
        selection_res.selected_candidate_objects
        if selection_res.selection_performed
        else benchmark_candidates
    )
    all_assess_by_hash = {a.structure_hash: a for a in assessments + gen_assesses}
    report_assessments = [
        all_assess_by_hash[c.structure_hash]
        for c in report_candidates
        if c.structure_hash in all_assess_by_hash
    ]

    # v3.3/v3.4 Multi-Target Profile + Real AutoDock Vina Docking + 8-Gate Qualification
    cand_by_hash = {c.structure_hash: c for c in report_candidates}
    try:
        target_profile = TargetRegistry().get_target(args.target)
        qual_policy = build_qualification_policy_for_target(target_profile)
    except KeyError:
        target_profile = None
        qual_policy = QualificationPolicyConfig(
            target_id=args.target,
            min_pic50_threshold=bm_spec.threshold_value or 6.0,
        )

    docking_records_by_hash: Dict[str, DockingQualificationRecord] = {}
    docking_dir = args.output_dir / "docking"
    if target_profile is not None and selection_res.shortlist_candidates:
        default_struct = target_profile.get_structure()
        default_site = target_profile.get_binding_site()
        pdb_path = REPO_ROOT / "data" / "structures" / target_profile.target_id / f"{default_struct.pdb_id}.pdb"
        vina_adapter = VinaAdapter()
        if pdb_path.exists() and vina_adapter.is_available():
            print(
                f"Running real AutoDock Vina docking on target={target_profile.target_id} "
                f"({default_struct.pdb_id}, exhaustiveness={args.docking_exhaustiveness})..."
            )
            receptor_pdbqt = docking_dir / f"{default_struct.structure_id}_prepared.pdbqt"
            prep_rec = prepare_protein_structure(
                target_id=target_profile.target_id,
                structure=default_struct,
                binding_site=default_site,
                pdb_path=pdb_path,
                output_pdbqt_path=receptor_pdbqt,
            )
            if prep_rec.prep_status == "RECEPTOR_READY" and prep_rec.receptor_file_path:
                runner = TargetAgnosticDockingRunner(adapter=vina_adapter)
                dock_entries = (
                    selection_res.shortlist_candidates[: args.docking_limit]
                    if args.docking_limit > 0
                    else selection_res.shortlist_candidates
                )
                for idx, entry in enumerate(dock_entries, start=1):
                    c_obj = cand_by_hash.get(entry.structure_hash)
                    if c_obj is None:
                        continue
                    d_prov = runner.run_for_target(
                        target_profile=target_profile,
                        ligand_smiles=c_obj.standardized_smiles,
                        evaluation_run_id=f"run_{args.target}_{idx:03d}_{entry.structure_hash[:8]}",
                        receptor_pdbqt_path=Path(prep_rec.receptor_file_path),
                        output_dir=docking_dir,
                        exhaustiveness=args.docking_exhaustiveness,
                        num_modes=9,
                        seed=42,
                    )
                    docking_records_by_hash[entry.structure_hash] = d_prov.docking_record
                    print(
                        f"  [{idx}/{len(dock_entries)}] {c_obj.primary_compound_id or entry.structure_hash[:8]}: "
                        f"status={d_prov.docking_record.docking_status} | "
                        f"score={d_prov.docking_record.docking_score_kcal_mol} kcal/mol | "
                        f"fp={d_prov.docking_record.protocol_fingerprint}"
                    )
            else:
                print(f"  Receptor preparation failed ({prep_rec.prep_status}); docking marked DOCKING_NOT_EVALUATED.")

    qual_records: List[CandidateQualificationRecord] = []
    for entry in selection_res.shortlist_candidates:
        c_obj = cand_by_hash.get(entry.structure_hash)
        if c_obj is None:
            continue
        qual_records.append(
            evaluate_candidate_8_gates(
                candidate=c_obj,
                origin=entry.candidate_origin,
                assessment=all_assess_by_hash.get(entry.structure_hash),
                docking=docking_records_by_hash.get(entry.structure_hash),
                policy=qual_policy,
            )
        )
    qualified_ranked = rank_qualified_candidates_evidence_based(
        qual_records, cand_by_hash, all_assess_by_hash
    )
    qual_by_hash = {q.structure_hash: q for q in qualified_ranked}
    for qr in qual_records:
        if qr.structure_hash not in qual_by_hash:
            qual_by_hash[qr.structure_hash] = qr

    eval_report = _load_json_safe(REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_evaluation_report.json")
    ranking_report = _load_json_safe(REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_ranking_report.json")
    rel_bins_raw = _load_json_safe(rel_bins_path)
    v3_modules = _run_v3_modules_for_shortlist(
        report_candidates,
        gen_status_note,
        docking_records_by_hash=docking_records_by_hash,
    )

    # Build dynamic top-K screening view so candidate-level plots (V1b, V2, V3, V6, V7, V8, V9)
    # reflect the exact selected top-K cohort AFTER docking & qualification complete.
    dashboard_screening_res = (
        screening_res.model_copy(
            update={
                "prospective_shortlist": [],
                "retrospective_outer_test": list(report_candidates),
                "borderline_review": [],
            }
        )
        if selection_res.selection_performed
        else screening_res
    )
    print(f"Generating 11-figure dynamic diagnostic dashboard (N = {len(report_candidates)} selected candidates)...")
    vis_manifest = VisualizationDashboardService(
        config=VisualizationConfig(
            output_dir=vis_dir,
            dpi=200,
            top_k_comparison=max(1, len(report_candidates)),
            models_dir=REPO_ROOT / "models" / "assessment",
            outer_test_predictions_path=REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_predictions.csv",
            outer_test_report_path=REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_evaluation_report.json",
        )
    ).generate_dashboard(
        screening_result=dashboard_screening_res,
        assessments=report_assessments,
        reliability_bins_path=rel_bins_path if rel_bins_path.exists() else None,
    )

    summary_pages = _build_v3_summary_pages(
        screening_res,
        selection_res,
        eval_report,
        ranking_report,
        rel_bins_raw,
        v3_modules,
        qualification_records=qual_records,
        qualified_ranked=qualified_ranked,
    )

    print("Generating v3.0.0 CSV, JSON, molecular gallery, and PDF report...")
    rep_manifest = CandidateReportService(
        config=ReportConfig(
            output_dir=rep_dir,
            visualization_manifest_path=vis_dir / "visualization_manifest.json",
            dpi=200,
        )
    ).generate_reports(
        screening_result=screening_res,
        candidates=report_candidates,
        assessments=report_assessments,
        selection_ordering_override=selection_res.selection_ordering_label,
        v3_report_context={"summary_pages": summary_pages},
    )

    (rep_dir / "shortlist_selection_audit.json").write_text(
        selection_res.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # Enrich candidates_report.csv with real docking results & write standalone docking_summary.csv
    if docking_records_by_hash:
        import csv

        dock_csv_path = rep_dir / "docking_summary.csv"
        dock_fields = [
            "candidate_id",
            "structure_hash",
            "predicted_pIC50",
            "docking_status",
            "docking_score_kcal_mol",
            "protocol_validated",
            "protocol_fingerprint",
            "hydrogen_bonds",
            "contact_residues",
            "steric_clashes",
            "best_pose_coordinates_path",
        ]
        with dock_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=dock_fields)
            writer.writeheader()
            for entry in selection_res.shortlist_candidates:
                dr = docking_records_by_hash.get(entry.structure_hash)
                c_obj = cand_by_hash.get(entry.structure_hash)
                if dr is None:
                    continue
                writer.writerow(
                    {
                        "candidate_id": (c_obj.primary_compound_id if c_obj else None) or entry.structure_hash[:8],
                        "structure_hash": entry.structure_hash,
                        "predicted_pIC50": f"{c_obj.predicted_pIC50:.3f}" if c_obj and c_obj.predicted_pIC50 is not None else "",
                        "docking_status": dr.docking_status,
                        "docking_score_kcal_mol": dr.docking_score_kcal_mol if dr.docking_score_kcal_mol is not None else "",
                        "protocol_validated": dr.protocol_validated,
                        "protocol_fingerprint": dr.protocol_fingerprint or "",
                        "hydrogen_bonds": "; ".join(dr.hydrogen_bonds),
                        "contact_residues": "; ".join(dr.contact_residues),
                        "steric_clashes": "; ".join(dr.steric_clashes),
                        "best_pose_coordinates_path": dr.best_pose_coordinates_path or "",
                    }
                )

        cands_csv_path = rep_dir / "candidates_report.csv"
        if cands_csv_path.exists():
            with cands_csv_path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                orig_fields = list(reader.fieldnames or [])
                orig_rows = list(reader)
            extra_cols = [
                "docking_status",
                "docking_score_kcal_mol",
                "docking_protocol_validated",
                "docking_protocol_fingerprint",
                "docking_hbonds",
                "docking_contacts",
            ]
            new_fields = orig_fields + [col for col in extra_cols if col not in orig_fields]
            for row in orig_rows:
                dr = docking_records_by_hash.get(row.get("structure_hash", ""))
                row["docking_status"] = dr.docking_status if dr else "DOCKING_NOT_EVALUATED"
                row["docking_score_kcal_mol"] = (
                    dr.docking_score_kcal_mol if dr and dr.docking_score_kcal_mol is not None else ""
                )
                row["docking_protocol_validated"] = dr.protocol_validated if dr else False
                row["docking_protocol_fingerprint"] = (dr.protocol_fingerprint or "") if dr else ""
                row["docking_hbonds"] = "; ".join(dr.hydrogen_bonds) if dr else ""
                row["docking_contacts"] = "; ".join(dr.contact_residues) if dr else ""
            with cands_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=new_fields)
                writer.writeheader()
                writer.writerows(orig_rows)

    # Build mandatory A-F scientific evidence dossier for every ranked candidate
    struct_by_hash = {s.structure_hash: s for s in rep_manifest.individual_structures}
    cand_by_hash = {c.structure_hash: c for c in report_candidates}
    existing_smiles = [c.standardized_smiles for c in benchmark_candidates]
    dossiers = []
    for entry in selection_res.shortlist_candidates:
        cand_obj = cand_by_hash.get(entry.structure_hash)
        if cand_obj is None:
            continue
        st_rec = struct_by_hash.get(entry.structure_hash)
        dossiers.append(
            build_candidate_evidence_dossier(
                entry=entry,
                candidate=cand_obj,
                assessment=all_assess_by_hash.get(entry.structure_hash),
                existing_library_smiles=existing_smiles,
                png_path=st_rec.png_path if st_rec else None,
                svg_path=st_rec.svg_path if st_rec else None,
                depiction_status=st_rec.depiction_status if st_rec else "UNAVAILABLE",
                qualification=qual_by_hash.get(entry.structure_hash),
            ).model_dump()
        )
    (rep_dir / "candidate_dossiers.json").write_text(
        json.dumps(
            {
                "plan_version": "DrugAffinity v3.1",
                "dossier_count": len(dossiers),
                "preclinical_suitability_status": "NOT_ESTIMABLE",
                "dossiers": dossiers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / "qualification_audit.json").write_text(
        json.dumps(
            {
                "plan_version": "DrugAffinity v3.4",
                "target_id": args.target,
                "is_target_scientifically_validated": (
                    target_profile.is_scientifically_validated if target_profile is not None else False
                ),
                "target_validation_record": (
                    target_profile.validation_record.model_dump()
                    if target_profile is not None and target_profile.validation_record is not None
                    else None
                ),
                "docking_engine_detected": detect_available_docking_engine(),
                "docked_count": len(docking_records_by_hash),
                "docking_protocol_fingerprints": sorted(
                    {dr.protocol_fingerprint for dr in docking_records_by_hash.values() if dr.protocol_fingerprint}
                ),
                "evaluated_count": len(qual_records),
                "qualified_count": len(qualified_ranked),
                "not_qualified_exploratory_count": len(qual_records) - len(qualified_ranked),
                "qualified_candidates": [q.model_dump() for q in qualified_ranked],
                "all_evaluated_candidates": [qual_by_hash[q.structure_hash].model_dump() for q in qual_records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print(
        f"DrugAffinity v3.4 Complete | Benchmark={total_cands} | "
        f"Selected={selection_res.selected_count} (Existing={selection_res.existing_selected_count}, "
        f"Generated={selection_res.generated_selected_count}, Shortfall={selection_res.shortfall_count}) | "
        f"Docked={len(docking_records_by_hash)}"
    )
    print(f"PDF Report: {rep_dir / 'screening_report.pdf'}")
    print(f"Shortlist Audit JSON: {rep_dir / 'shortlist_selection_audit.json'}")
    print(f"Qualification Audit JSON: {rep_dir / 'qualification_audit.json'}")
    print(f"Visualizations ({len(vis_manifest.figures)} figures): {vis_dir}")
    print("=" * 96)

    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(str(rep_dir / "screening_report.pdf"))
        os.startfile(str(vis_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
