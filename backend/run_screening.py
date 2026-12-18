"""Unified CLI runner for DrugAffinity (PowerShell & Kaggle, no FastAPI server required).

Defaults to `retrospective` mode evaluating ALL held-out T001 EGFR compounds
(`1,105` unique structures from `5,568` records). Prospective mode remains available
via `--mode prospective`.

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe -m backend.run_screening

Usage (Kaggle):
    !python -m backend.run_screening --no-open
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.assessment.models import MultiDimensionalAssessmentResult  # noqa: E402
from backend.assessment.ranking import build_levels_2_3_4_for_candidates  # noqa: E402
from backend.assessment.safety_gate import MultiDimensionalAssessmentService  # noqa: E402
from backend.ml.inference import UnsupportedTargetError  # noqa: E402
from backend.reports import CandidateReportService, ReportConfig  # noqa: E402
from backend.screening.models import ScreeningRequest, ScreeningResult  # noqa: E402
from backend.screening.service import TargetScreeningService  # noqa: E402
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


def _collect_candidates(screening_res: ScreeningResult, top_n: Optional[int] = None) -> list:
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
    if top_n is not None and top_n > 0:
        return ordered[:top_n]
    return ordered


def _print_summary(
    screening_res: ScreeningResult,
    candidates: list,
    assessments: List[MultiDimensionalAssessmentResult],
    vis_dir: Path,
    rep_dir: Path,
    figure_paths: List[str],
    preview_limit: int = 20,
) -> None:
    assess_by_hash = {a.structure_hash: a for a in assessments}
    l234_by_hash = build_levels_2_3_4_for_candidates(candidates, assessments)

    print("\n" + "=" * 96)
    print("DrugAffinity — Multi-Dimensional Screening & Assessment Summary")
    print("=" * 96)
    print(
        f"Target: {screening_res.summary.target_metadata.target_name} "
        f"({screening_res.summary.target_metadata.target_id}) | "
        f"Mode: {screening_res.summary.mode} | "
        f"Loaded/Submitted: {screening_res.summary.total_submitted_or_loaded} | "
        f"Evaluated Unique Candidates: {len(candidates)} | "
        f"Historical Overlap: {len(screening_res.historical_overlap_review)} | "
        f"Excluded/Neither: {screening_res.summary.failed}"
    )
    print(f"Notice: {screening_res.summary.safety_notice}")

    shown = candidates[:preview_limit]
    if len(candidates) > preview_limit:
        print(f"\nShowing top {preview_limit} of {len(candidates)} candidates in console (all {len(candidates)} saved to CSV/JSON/PDF):")

    for idx, c in enumerate(shown, start=1):
        a = assess_by_hash.get(c.structure_hash)
        rank_label = f"#{c.provisional_rank}" if c.provisional_rank is not None else f"#{idx} (Retrospective)"
        print("\n" + "-" * 96)
        print(f"Rank {rank_label} | ID: {c.primary_compound_id or c.structure_hash[:12]} | Cohort: {c.cohort} | Context: {c.prediction_context}")
        print(f"  SMILES (std):    {c.standardized_smiles}")
        print(
            f"  EGFR Bioact:     pIC50={c.predicted_pIC50:.3f} | IC50={c.estimated_ic50_nM:.2f} nM | "
            f"AD={c.ad_status} | Tanimoto={c.tanimoto_similarity_to_reference:.4f}"
        )
        if a is not None:
            l234 = l234_by_hash.get(c.structure_hash, {})
            l2_ranks = l234.get("level2_ranks")
            l3_sum = l234.get("level3_summary")
            props = a.molecular_properties
            print(
                f"  Safety Gate:     {a.toxicity_gate_status} | "
                f"ADMET Status: {a.admet_developability.developability_state} | "
                f"Suitability: {a.preclinical_suitability_status}"
            )
            if l2_ranks is not None and l3_sum is not None:
                print(
                    f"  Level 2/3 View:  AqSolDB_rank={l2_ranks.aqsoldb_solubility_rank or '-'} | "
                    f"Caco2_rank={l2_ranks.caco2_permeability_rank or '-'} | "
                    f"NotEval={l3_sum.not_evaluated_endpoint_count} | OOD={l3_sum.out_of_domain_endpoint_count} | "
                    f"ExpMatches={l3_sum.experimental_match_count} | Conflicts={l3_sum.has_conflicting_experimental_evidence} "
                    f"[{l3_sum.prioritization_type}]"
                )
            print(
                f"  PhysChem/Alerts: MW={props.mw_da:.1f} | "
                f"LogP={props.clogp:.2f} | TPSA={props.tpsa_angstrom2:.1f} | "
                f"HBD={props.hbd} | HBA={props.hba} | QED={props.qed:.3f} | "
                f"Ro5_viol={props.lipinski_ro5_violations} | "
                f"PAINS={len(props.pains_alerts)} | Brenk={len(props.brenk_alerts)}"
            )

    print("\n" + "=" * 96)
    print(f"Generated {len(figure_paths)} Matplotlib Figures in: {vis_dir}")
    for fp in figure_paths:
        print(f"  - {fp}")
    print(f"\nGenerated Multi-Dimensional Reports in: {rep_dir}")
    print(f"  - PDF Report:  {rep_dir / 'screening_report.pdf'}")
    print(f"  - CSV Report:  {rep_dir / 'candidates_report.csv'}")
    print(f"  - JSON Report: {rep_dir / 'candidates_report.json'}")
    print("=" * 96)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified DrugAffinity CLI runner (defaults to full retrospective T001 audit)."
    )
    parser.add_argument("--target", type=str, default="egfr", help="Target name (default: egfr)")
    parser.add_argument(
        "--mode",
        choices=["retrospective", "prospective"],
        default="retrospective",
        help="Screening mode (default: retrospective)",
    )
    parser.add_argument(
        "--smiles",
        type=str,
        default=None,
        help="Comma-separated SMILES or id=SMILES (used only when --mode prospective)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=0,
        help="Limit number of evaluated candidates (0 = ALL candidates, default: 0)",
    )
    parser.add_argument("--min-pic50", type=float, default=4.0, help="Minimum predicted pIC50 filter (default: 4.0)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "egfr" / "retrospective_run",
        help="Output directory for visualizations and reports",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the generated PDF/folder (recommended on Kaggle/headless)",
    )
    args = parser.parse_args(argv)

    screening_svc = TargetScreeningService()
    assess_svc = MultiDimensionalAssessmentService(models_dir=REPO_ROOT / "models" / "assessment")

    try:
        if args.mode == "prospective":
            candidates = (
                _parse_candidate_input(args.smiles)
                if args.smiles
                else [dict(item) for item in DEFAULT_PROSPECTIVE_PANEL]
            )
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
            top_n_req = args.top_n if args.top_n and args.top_n > 0 else 5000
            max_recs = None if (not args.top_n or args.top_n <= 0 or args.top_n > 200) else max(150, args.top_n * 8)
            print("Running retrospective audit across T001 EGFR dataset...")
            screening_res = screening_svc.audit_retrospective_t001(
                ScreeningRequest(
                    target_name=args.target,
                    top_n=top_n_req,
                    min_predicted_pic50=args.min_pic50,
                    include_borderline=True,
                ),
                max_records=max_recs,
            )
    except UnsupportedTargetError as exc:
        print(f"Error: {exc}")
        return 1

    limit = args.top_n if args.top_n and args.top_n > 0 else None
    dedup_candidates = _collect_candidates(screening_res, top_n=limit)
    # Sort retrospective candidates by predicted_pIC50 descending for clear ranking display
    dedup_candidates.sort(key=lambda c: c.predicted_pIC50, reverse=True)

    total_cands = len(dedup_candidates)
    print(f"Assessing {total_cands} unique candidates across toxicity & ADMET endpoints...")
    assessments: List[MultiDimensionalAssessmentResult] = []
    for idx, c in enumerate(dedup_candidates, start=1):
        assessments.append(
            assess_svc.assess_compound(
                standardized_smiles=c.standardized_smiles,
                structure_hash=c.structure_hash,
            )
        )
        if idx % 50 == 0 or idx == total_cands:
            print(f"  Assessed {idx}/{total_cands} candidates...", flush=True)

    vis_dir = args.output_dir / "visualizations"
    rep_dir = args.output_dir / "reports"

    print("Generating 11-figure diagnostic dashboard...")
    vis_manifest = VisualizationDashboardService(
        config=VisualizationConfig(
            output_dir=vis_dir,
            dpi=150,
            models_dir=REPO_ROOT / "models" / "assessment",
            outer_test_predictions_path=REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_predictions.csv",
            outer_test_report_path=REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_evaluation_report.json",
        )
    ).generate_dashboard(screening_result=screening_res, assessments=assessments)

    print("Generating CSV, JSON, molecular gallery, and PDF report...")
    CandidateReportService(
        config=ReportConfig(
            output_dir=rep_dir,
            visualization_manifest_path=vis_dir / "visualization_manifest.json",
            dpi=150,
        )
    ).generate_reports(
        screening_result=screening_res,
        candidates=dedup_candidates,
        assessments=assessments,
    )

    figure_paths = [fig.file_path for fig in vis_manifest.figures]
    _print_summary(screening_res, dedup_candidates, assessments, vis_dir, rep_dir, figure_paths)

    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(str(rep_dir / "screening_report.pdf"))
        os.startfile(str(vis_dir))
        print("Opened screening_report.pdf and the visualizations folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
