"""
Phase 11 — Unified DrugAffinity v3.0.0 End-to-End Pipeline Orchestrator.

Connects Phases 1-10 (Generative Design -> 3D/GNN Attribution -> EGFR Biology ->
Multi-Task & Split-Conformal -> Extended ADMET/Tox -> SA_Score & Docking Prep ->
UX Clarity & Pareto Frontier) while preserving all scientific governance rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from backend.assessment.admet_extended import ExtendedAdmetProfile, ExtendedAdmetProfiler
from backend.assessment.safety_gate import MultiDimensionalAssessmentService
from backend.cheminformatics.ablation import RepresentationAnalysisService
from backend.generative.pareto import ParetoObjectiveVector, assign_pareto_fronts
from backend.generative.service import GenerativeDesignService
from backend.ml.multitask import MultiTaskInferenceService, MultiTaskPredictionResponse
from backend.physics.docking import DockingResult, PhysicsDockingService
from backend.reports.ux_clarity import UxClaritySummary, evaluate_preliminary_decision_rule
from backend.targets.egfr_biology import EgfrBiologyProfile, EgfrBiologyProfiler


class V3CandidatePackage(BaseModel):
    smiles: str
    structure_hash: str
    pareto_front: int
    pareto_front_label: str
    novel_vs_t001: bool
    egfr_rf_pIC50: float
    egfr_ad_status: str
    multitask_prediction: Optional[MultiTaskPredictionResponse] = None
    egfr_biology: EgfrBiologyProfile
    extended_admet: ExtendedAdmetProfile
    physics_docking: DockingResult
    top_positive_atoms: List[Dict[str, Any]] = Field(default_factory=list)
    ux_clarity: UxClaritySummary
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class V3PipelineResult(BaseModel):
    target_id: str = "egfr"
    n_candidates: int
    pareto_front_counts: Dict[str, int]
    candidates: List[V3CandidatePackage]
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"


class DrugAffinityV3Pipeline:
    """End-to-end Phase 1-11 orchestrator."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._gen = GenerativeDesignService(workspace_root=self._root)
        self._repr = RepresentationAnalysisService(workspace_root=self._root)
        self._bio = EgfrBiologyProfiler()
        self._mt = MultiTaskInferenceService(workspace_root=self._root)
        self._assess = MultiDimensionalAssessmentService(models_dir=self._root / "models" / "assessment")
        self._ext_admet = ExtendedAdmetProfiler()
        self._physics = PhysicsDockingService()

    def run(
        self,
        *,
        n_candidates: int = 3,
        mode: Literal["auto", "neural_gru", "rdkit_evolutionary"] = "auto",
        seed: int = 42,
    ) -> V3PipelineResult:
        gen_res = self._gen.design_candidates(
            target_name="egfr",
            n_candidates=n_candidates,
            mode=mode,
            novel_only=True,
            seed=seed,
        )

        packages: List[V3CandidatePackage] = []
        front_counts: Dict[str, int] = {}

        for cand in gen_res.candidates:
            smi = cand.standardized_smiles
            rep_info = self._repr.analyze_molecule(smi)
            bio_prof = self._bio.profile_smiles(smi)
            mt_pred = self._mt.predict_smiles(smi) if self._mt.is_available() else None
            assess = self._assess.assess_compound(standardized_smiles=smi, structure_hash=cand.structure_hash)
            ext_admet = self._ext_admet.profile(smi, tox21_records=assess.tox21_pathway_alerts)
            target_pdb = bio_prof.recommended_reference_pdbs[0] if bio_prof.recommended_reference_pdbs else "4WKQ"
            dock_res = self._physics.prepare_and_dock(smi, target_pdb_id=target_pdb)

            missing_eps = [
                ep.endpoint_id
                for ep in list(assess.mandatory_toxicity) + list(assess.admet_developability.endpoints)
                if ep.status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY")
            ]
            ux = evaluate_preliminary_decision_rule(
                predicted_pIC50=cand.predicted_pIC50,
                ad_status=cand.ad_status,
                toxicity_gate_status=assess.toxicity_gate_status,
                missing_endpoints=missing_eps,
            )

            front_counts[cand.pareto_front_label] = front_counts.get(cand.pareto_front_label, 0) + 1
            packages.append(
                V3CandidatePackage(
                    smiles=smi,
                    structure_hash=cand.structure_hash,
                    pareto_front=cand.pareto_front,
                    pareto_front_label=cand.pareto_front_label,
                    novel_vs_t001=cand.novel_vs_t001,
                    egfr_rf_pIC50=cand.predicted_pIC50,
                    egfr_ad_status=cand.ad_status,
                    multitask_prediction=mt_pred,
                    egfr_biology=bio_prof,
                    extended_admet=ext_admet,
                    physics_docking=dock_res,
                    top_positive_atoms=rep_info.get("top_positive_atoms", []),
                    ux_clarity=ux,
                )
            )

        return V3PipelineResult(
            n_candidates=len(packages),
            pareto_front_counts=front_counts,
            candidates=packages,
        )

    def load_benchmarks_comparison(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "v2_frozen_egfr_rf": {"outer_test_mae_w": 0.6793, "outer_test_spearman_rho": 0.6972}
        }
        gnn_p = self._root / "models" / "representations" / "ablation_summary.json"
        if gnn_p.exists():
            out["phase3_gnn_ablation"] = json.loads(gnn_p.read_text(encoding="utf-8"))
        mt_p = self._root / "models" / "multitask" / "multitask_benchmark.json"
        if mt_p.exists():
            out["phase5_multitask_and_conformal"] = json.loads(mt_p.read_text(encoding="utf-8"))
        rel_p = self._root / "data" / "predictions" / "egfr" / "reliability_bins.json"
        if rel_p.exists():
            rel_data = json.loads(rel_p.read_text(encoding="utf-8"))
            out["phase6_v4_reliability_blocker_resolved"] = rel_data.get("v4_blocker_resolved", False)
        return out
