"""CSV, JSON & Multi-Page PDF Candidate Report Generators (Plan 6.5 v2.1.2)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from backend.assessment.models import EndpointAssessmentRecord
from backend.assessment.registry import ENDPOINT_REGISTRY
from backend.reports.models import (
    CandidateAccounting,
    CandidateReportRecord,
    GalleryPageArtifact,
    ReportArtifact,
)
from backend.screening.models import ReferenceLigandMetadata, ResolvedTargetMetadata

PLAN_6_4_FIGURE_ORDER: Tuple[str, ...] = (
    "V1a",
    "V1b",
    "V2",
    "V3",
    "V4",
    "V5_binary",
    "V5_regression",
    "V6",
    "V7",
    "V8",
    "V9",
)

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_text(value: Optional[str]) -> str:
    """Export-only CSV formula-injection neutralization for untrusted text cells."""
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in _FORMULA_PREFIXES:
        return "'" + s
    return s


def _file_sha256_and_size(path: Path) -> Tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest().lower(), len(data)


def _find_ep(records: List[EndpointAssessmentRecord], ep_id: str) -> Optional[EndpointAssessmentRecord]:
    for r in records:
        if r.endpoint_id == ep_id:
            return r
    return None


def _fmt_exp_records(ep: Optional[EndpointAssessmentRecord]) -> str:
    if ep is None or not ep.experimental_records:
        return "UNAVAILABLE"
    return "; ".join(f"{x.experimental_value:.3g} {x.units} ({x.dataset_name})" for x in ep.experimental_records)


def clean_obsolete_report_files(output_dir: Path) -> None:
    """Remove obsolete generated report outputs without touching unrelated files."""
    for name in ("candidates_report.csv", "candidates_report.json", "screening_report.pdf", "report_manifest.json"):
        (output_dir / name).unlink(missing_ok=True)


class CandidateReportExporter:
    """Exports untruncated CSV, structured JSON, and multi-page PDF screening reports."""

    def export_json(
        self,
        records: List[CandidateReportRecord],
        accounting: CandidateAccounting,
        op_counts: Dict[str, int],
        blockers: List[str],
        output_path: Path,
        *,
        target_metadata: Optional[ResolvedTargetMetadata] = None,
        reference_metadata: Optional[ReferenceLigandMetadata] = None,
    ) -> ReportArtifact:
        payload = {
            "plan_version": "DrugAffinity v3.0.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "preclinical_suitability_status": "NOT_ESTIMABLE",
            "endpoint_operational_counts": op_counts,
            "candidate_accounting": accounting.model_dump(mode="json"),
            "target_metadata": target_metadata.model_dump(mode="json") if target_metadata else None,
            "reference_metadata": reference_metadata.model_dump(mode="json") if reference_metadata else None,
            "blockers": blockers,
            "candidates": [r.model_dump(mode="json") for r in records],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sha, sz = _file_sha256_and_size(output_path)
        return ReportArtifact(
            artifact_id="candidates_report_json",
            format="json",
            file_path=str(output_path),
            sha256=sha,
            size_bytes=sz,
        )

    def export_csv(
        self,
        records: List[CandidateReportRecord],
        output_path: Path,
    ) -> ReportArtifact:
        mand_ids = [s.endpoint_id for s in ENDPOINT_REGISTRY.values() if s.category == "TOXICITY_MANDATORY"]
        tox21_ids = [s.endpoint_id for s in ENDPOINT_REGISTRY.values() if s.category == "TOXICITY_TOX21"]
        admet_ids = [s.endpoint_id for s in ENDPOINT_REGISTRY.values() if s.category == "ADMET_DEVELOPABILITY"]

        headers = [
            "candidate_index",
            "provisional_rank",
            "primary_compound_id",
            "associated_compound_ids",
            "structure_hash",
            "standardized_smiles",
            "prediction_context",
            "is_in_sample_prediction",
            "predicted_pIC50",
            "estimated_ic50_nM",
            "ad_distance",
            "ad_status",
            "ensemble_disagreement",
            "tanimoto_similarity_to_reference",
            "reference_compound_id",
            "reference_name",
            "experimental_egfr_pic50",
            "has_conflicting_experimental_assays",
            "mw_da",
            "clogp",
            "tpsa_angstrom2",
            "hbd",
            "hba",
            "rotatable_bonds",
            "qed",
            "lipinski_ro5_violations",
            "veber_violations",
            "pains_alerts",
            "brenk_alerts",
            "physicochemical_evidence_tier",
            "admet_developability_state",
        ]
        for ep_id in mand_ids + tox21_ids:
            headers.extend([f"{ep_id}_status", f"{ep_id}_evidence_tier", f"{ep_id}_predicted_prob", f"{ep_id}_experimental"])
        for ep_id in admet_ids:
            headers.extend([f"{ep_id}_status", f"{ep_id}_evidence_tier", f"{ep_id}_predicted_value", f"{ep_id}_units", f"{ep_id}_experimental"])
        headers.extend(["preclinical_suitability_status", "preclinical_suitability_probability"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for rec in records:
                exp_egfr = (
                    "; ".join(
                        f"{x.experimental_pic50:.3f}"
                        for x in rec.experimental_egfr_records
                        if x.experimental_pic50 is not None
                    )
                    or "UNAVAILABLE"
                )
                mp = rec.molecular_properties
                row: List[Any] = [
                    rec.candidate_index,
                    rec.provisional_rank if rec.provisional_rank is not None else "UNAVAILABLE",
                    _sanitize_csv_text(rec.primary_compound_id),
                    _sanitize_csv_text("; ".join(rec.associated_compound_ids)),
                    rec.structure_hash,
                    rec.standardized_smiles,
                    rec.prediction_context,
                    rec.is_in_sample_prediction,
                    rec.predicted_pIC50 if rec.predicted_pIC50 is not None else "UNAVAILABLE",
                    rec.estimated_ic50_nM if rec.estimated_ic50_nM is not None else "UNAVAILABLE",
                    rec.ad_distance if rec.ad_distance is not None else "UNAVAILABLE",
                    rec.ad_status or "UNAVAILABLE",
                    rec.ensemble_disagreement if rec.ensemble_disagreement is not None else "UNAVAILABLE",
                    rec.tanimoto_similarity_to_reference if rec.tanimoto_similarity_to_reference is not None else "UNAVAILABLE",
                    _sanitize_csv_text(rec.reference_compound_id) or "UNAVAILABLE",
                    _sanitize_csv_text(rec.reference_name) or "UNAVAILABLE",
                    exp_egfr,
                    rec.has_conflicting_experimental_assays,
                    mp.mw_da if mp else "UNAVAILABLE",
                    mp.clogp if mp else "UNAVAILABLE",
                    mp.tpsa_angstrom2 if mp else "UNAVAILABLE",
                    mp.hbd if mp else "UNAVAILABLE",
                    mp.hba if mp else "UNAVAILABLE",
                    mp.rotatable_bonds if mp else "UNAVAILABLE",
                    mp.qed if mp else "UNAVAILABLE",
                    mp.lipinski_ro5_violations if mp else "UNAVAILABLE",
                    mp.veber_violations if mp else "UNAVAILABLE",
                    _sanitize_csv_text("; ".join(mp.pains_alerts)) if mp and mp.pains_alerts else "NONE",
                    _sanitize_csv_text("; ".join(mp.brenk_alerts)) if mp and mp.brenk_alerts else "NONE",
                    mp.evidence_tier if mp else "UNAVAILABLE",
                    rec.admet_developability_state or "NOT_EVALUATED",
                ]
                for ep_id in mand_ids:
                    ep = _find_ep(rec.mandatory_toxicity, ep_id)
                    row.extend([
                        ep.status if ep else "NOT_EVALUATED",
                        ep.evidence_tier if ep else "UNAVAILABLE",
                        ep.predicted_probability if ep and ep.predicted_probability is not None else "NOT_EVALUATED",
                        _sanitize_csv_text(_fmt_exp_records(ep)),
                    ])
                for ep_id in tox21_ids:
                    ep = _find_ep(rec.tox21_pathway_alerts, ep_id)
                    row.extend([
                        ep.status if ep else "NOT_EVALUATED",
                        ep.evidence_tier if ep else "UNAVAILABLE",
                        ep.predicted_probability if ep and ep.predicted_probability is not None else "NOT_EVALUATED",
                        _sanitize_csv_text(_fmt_exp_records(ep)),
                    ])
                for ep_id in admet_ids:
                    ep = _find_ep(rec.admet_endpoints, ep_id)
                    row.extend([
                        ep.status if ep else "NOT_EVALUATED",
                        ep.evidence_tier if ep else "UNAVAILABLE",
                        ep.predicted_value if ep and ep.predicted_value is not None else "NOT_EVALUATED",
                        ep.units if ep else ENDPOINT_REGISTRY[ep_id].units,
                        _sanitize_csv_text(_fmt_exp_records(ep)),
                    ])
                row.extend([rec.preclinical_suitability_status, "NONE"])
                writer.writerow(row)

        sha, sz = _file_sha256_and_size(output_path)
        return ReportArtifact(
            artifact_id="candidates_report_csv",
            format="csv",
            file_path=str(output_path),
            sha256=sha,
            size_bytes=sz,
        )

    def _discover_plan_6_4_figures(
        self,
        vis_manifest_path: Optional[Path],
    ) -> Tuple[Dict[str, Optional[Path]], List[str]]:
        """Manifest-driven discovery and SHA-256 verification of all 11 Plan 6.4 figures."""
        discovered: Dict[str, Optional[Path]] = {fid: None for fid in PLAN_6_4_FIGURE_ORDER}
        blockers: List[str] = []

        if vis_manifest_path is None or not vis_manifest_path.exists():
            blockers.append(
                f"Plan 6.4 visualization manifest unavailable at {vis_manifest_path}; all 11 figures marked UNAVAILABLE."
            )
            return discovered, blockers

        manifest = json.loads(vis_manifest_path.read_text(encoding="utf-8"))
        for b in manifest.get("blockers", []):
            blockers.append(str(b))

        fig_by_id = {f["figure_id"]: f for f in manifest.get("figures", []) if "figure_id" in f}
        for fid in PLAN_6_4_FIGURE_ORDER:
            entry = fig_by_id.get(fid)
            if entry is None:
                blockers.append(f"Plan 6.4 figure '{fid}' missing from visualization_manifest.json.")
                continue
            fpath = Path(entry["file_path"])
            if not fpath.exists():
                blockers.append(f"Plan 6.4 figure '{fid}' file missing on disk: {fpath}.")
                continue
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest().lower()
            if actual_sha != str(entry.get("sha256", "")).lower():
                blockers.append(f"Plan 6.4 figure '{fid}' SHA-256 mismatch; stale figure excluded.")
                continue
            discovered[fid] = fpath

        return discovered, blockers

    def export_pdf(
        self,
        records: List[CandidateReportRecord],
        accounting: CandidateAccounting,
        op_counts: Dict[str, int],
        gallery_pages: List[GalleryPageArtifact],
        png_bytes_map: Dict[int, bytes],
        vis_manifest_path: Optional[Path],
        output_path: Path,
        *,
        target_metadata: Optional[ResolvedTargetMetadata] = None,
        reference_metadata: Optional[ReferenceLigandMetadata] = None,
        v3_report_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ReportArtifact, List[str], List[str]]:
        """Compile multi-page screening_report.pdf and return (artifact, embedded_figs, blockers)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        discovered_figs, vis_blockers = self._discover_plan_6_4_figures(vis_manifest_path)
        embedded_figs: List[str] = []
        page_count = 0

        with PdfPages(output_path) as pdf:
            # 1. Cover & Provenance Page
            fig = plt.figure(figsize=(11.0, 8.5))
            ax = fig.add_axes([0.06, 0.06, 0.88, 0.88])
            ax.set_axis_off()
            t_label = f"{target_metadata.target_name} ({target_metadata.chembl_id})" if target_metadata else "Human EGFR (CHEMBL203)"
            r_label = f"{reference_metadata.reference_name or 'Gefitinib'} ({reference_metadata.reference_compound_id or 'CHEMBL939'})" if reference_metadata else "Gefitinib (CHEMBL939)"
            cover_lines = [
                "DrugAffinity v3.0.0 — Multi-Dimensional Candidate Screening & Benchmark Report",
                "",
                f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
                f"Target: {t_label}",
                f"Authoritative Reference: {r_label} | Morgan ECFP4 (radius=2, 2048 bits, chirality=True)",
                f"Approved Operational Matrix: {op_counts.get('RETAIN_PROMOTED', 0)} RETAIN_PROMOTED / "
                f"{op_counts.get('INFORMATIONAL_REVIEW_ONLY', 0)} INFORMATIONAL_REVIEW_ONLY / "
                f"{op_counts.get('EXPERIMENTAL_LOOKUP_ONLY', 0)} EXPERIMENTAL_LOOKUP_ONLY",
                f"Report Candidate Accounting: supplied={accounting.total_supplied}, included={accounting.included}, "
                f"excluded={accounting.excluded} (ordering={accounting.selection_ordering})",
                f"Report Exclusion Reason: {accounting.exclusion_reason or 'None (all supplied/shortlisted candidates included)'}",
                "",
                "Governance & Scientific Limitations:",
                "- preclinical_suitability_status = NOT_ESTIMABLE (no arbitrary composite candidate score).",
                "- Missing toxicity/ADMET evidence (NOT_EVALUATED) is NEVER evidence of safety.",
                "- PAINS/Brenk alerts are PHYSICOCHEMICAL_HEURISTIC only, never confirmed toxicity.",
                "- Tox21 endpoints are in-vitro pathway alerts only, never aggregated or clinical toxicity.",
                "- In-silico retrospective metrics are NOT wet-lab or clinical validation.",
            ]
            if vis_blockers:
                cover_lines.append("")
                cover_lines.append("Recorded Blockers & Limitations:")
                for b in vis_blockers[:6]:
                    cover_lines.extend(textwrap.wrap(f"  * {b}", width=105))

            ax.text(0.02, 0.96, "\n".join(cover_lines), va="top", ha="left", fontsize=9.5, family="monospace")
            pdf.savefig(fig)
            plt.close(fig)
            page_count += 1

            # 1b. v3.0.0 Benchmark, Shortlist Selection & Analytical Modules Summary Pages
            if v3_report_context:
                for page_title, lines in v3_report_context.get("summary_pages", []):
                    fig = plt.figure(figsize=(11.0, 8.5))
                    ax = fig.add_axes([0.05, 0.05, 0.90, 0.90])
                    ax.set_axis_off()
                    ax.text(
                        0.01,
                        0.98,
                        page_title,
                        va="top",
                        ha="left",
                        fontsize=12.5,
                        fontweight="bold",
                        color="#1A1A1A",
                    )
                    ax.text(
                        0.01,
                        0.92,
                        "\n".join(lines),
                        va="top",
                        ha="left",
                        fontsize=8.8,
                        family="monospace",
                        color="#222222",
                    )
                    pdf.savefig(fig, dpi=200)
                    plt.close(fig)
                    page_count += 1

            # 2. Diagnostic Dashboard Figures (V1a–V9)
            for fid in PLAN_6_4_FIGURE_ORDER:
                fig_path = discovered_figs.get(fid)
                fig = plt.figure(figsize=(11.5, 8.5))
                ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
                ax.set_axis_off()
                if fig_path is not None:
                    with Image.open(fig_path) as im:
                        ax.imshow(im)
                    embedded_figs.append(fid)
                else:
                    ax.text(
                        0.5,
                        0.5,
                        f"[UNAVAILABLE / MISSING FIGURE: {fid}]\nNo stale figure substitution performed.",
                        ha="center",
                        va="center",
                        fontsize=12,
                        color="#B00020",
                        transform=ax.transAxes,
                    )
                pdf.savefig(fig, dpi=200)
                plt.close(fig)
                page_count += 1

            # 3. Paginated 2D Structure Gallery Pages
            for gpage in gallery_pages:
                gp_path = Path(gpage.file_path)
                if gp_path.exists():
                    fig = plt.figure(figsize=(8.5, 11.0))
                    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
                    ax.set_axis_off()
                    with Image.open(gp_path) as im:
                        ax.imshow(im)
                    pdf.savefig(fig)
                    plt.close(fig)
                    page_count += 1

            # 4. Standardized 8-Section Per-Candidate Detail Pages
            for rec in records:
                fig = plt.figure(figsize=(11.0, 8.5))
                ax_img = fig.add_axes([0.03, 0.60, 0.28, 0.32])
                ax_img.set_axis_off()
                if rec.candidate_index in png_bytes_map:
                    with Image.open(io.BytesIO(png_bytes_map[rec.candidate_index])) as im:
                        ax_img.imshow(im)
                else:
                    ax_img.text(0.5, 0.5, "[2D RENDER\nUNAVAILABLE]", ha="center", va="center", color="#B00020", transform=ax_img.transAxes)

                ax_txt = fig.add_axes([0.33, 0.04, 0.64, 0.91])
                ax_txt.set_axis_off()

                cid = rec.primary_compound_id or rec.structure_hash[:12]
                mp = rec.molecular_properties
                pains_txt = ", ".join(mp.pains_alerts) if (mp and mp.pains_alerts) else "None"
                brenk_txt = ", ".join(mp.brenk_alerts) if (mp and mp.brenk_alerts) else "None"
                tan_txt = f"{rec.tanimoto_similarity_to_reference:.3f}" if rec.tanimoto_similarity_to_reference is not None else "UNAVAILABLE"
                pic50_txt = f"{rec.predicted_pIC50:.3f}" if rec.predicted_pIC50 is not None else "UNAVAILABLE"
                ic50_txt = f"{rec.estimated_ic50_nM:.2f} nM" if rec.estimated_ic50_nM is not None else "UNAVAILABLE"
                dis_txt = f"{rec.ensemble_disagreement:.3f}" if rec.ensemble_disagreement is not None else "UNAVAILABLE"

                detail_lines = [
                    f"1. MOLECULAR IDENTITY & STRUCTURE: #{rec.provisional_rank or rec.candidate_index} {cid} ({rec.prediction_context})",
                    f"   hash={rec.structure_hash[:24]}... | SMILES: {rec.standardized_smiles[:78]}",
                    "2. PHYSICOCHEMICAL PROPERTIES (PHYSICOCHEMICAL_HEURISTIC):",
                    f"   MW={mp.mw_da:.1f} Da | cLogP={mp.clogp:.2f} | TPSA={mp.tpsa_angstrom2:.1f} A^2 | QED={mp.qed:.2f} | Ro5={mp.lipinski_ro5_violations} | Veber={mp.veber_violations}" if mp else "   UNAVAILABLE",
                    "3. PAINS / BRENK STRUCTURAL ALERTS (PHYSICOCHEMICAL_HEURISTIC — NOT Toxicity):",
                    f"   PAINS: {pains_txt} | Brenk: {brenk_txt}",
                    "4. EGFR BIOLOGICAL ACTIVITY:",
                    f"   Pred pIC50={pic50_txt} | Est. IC50={ic50_txt} | AD={rec.ad_status or 'N/A'} (d={rec.ad_distance:.3f})" if rec.ad_distance is not None else f"   Pred pIC50={pic50_txt} | Est. IC50={ic50_txt} | AD=N/A",
                    f"   Ensemble spread (NOT calibrated uncertainty)={dis_txt} | Tanimoto ({rec.reference_name or 'Gefitinib'})={tan_txt} | Exp assays={len(rec.experimental_egfr_records)}",
                    "5. INDIVIDUAL MANDATORY TOXICITY ENDPOINTS:",
                ]
                for ep in rec.mandatory_toxicity:
                    val_s = f"prob={ep.predicted_probability:.3f}" if ep.predicted_probability is not None else f"exp={_fmt_exp_records(ep)}"
                    detail_lines.append(f"   - {ep.endpoint_id}: {ep.status} [{ep.evidence_tier}] | {val_s}")
                detail_lines.append("6. INDIVIDUAL TOX21 IN-VITRO PATHWAY ALERTS (Never Aggregated):")
                for ep in rec.tox21_pathway_alerts:
                    val_s = f"prob={ep.predicted_probability:.3f}" if ep.predicted_probability is not None else "NOT_EVALUATED"
                    detail_lines.append(f"   - {ep.endpoint_id}: {ep.status} | {val_s}")
                detail_lines.append(f"7. INDIVIDUAL ADMET ENDPOINTS (State={rec.admet_developability_state or 'NOT_EVALUATED'}):")
                for ep in rec.admet_endpoints:
                    val_s = f"{ep.predicted_value:.3f} {ep.units}" if ep.predicted_value is not None else f"{ep.status} ({ep.units})"
                    detail_lines.append(f"   - {ep.endpoint_id}: {val_s}")
                detail_lines.extend([
                    "8. EVIDENCE COMPLETENESS & SCIENTIFIC LIMITATIONS:",
                    "   9/7/6 matrix preserved | NOT_EVALUATED != safe | preclinical_suitability_status = NOT_ESTIMABLE | No composite score.",
                ])

                ax_txt.text(0.0, 0.99, "\n".join(detail_lines), va="top", ha="left", fontsize=6.9, family="monospace")
                pdf.savefig(fig)
                plt.close(fig)
                page_count += 1

        sha, sz = _file_sha256_and_size(output_path)
        return (
            ReportArtifact(
                artifact_id="screening_report_pdf",
                format="pdf",
                file_path=str(output_path),
                sha256=sha,
                size_bytes=sz,
                page_count=page_count,
            ),
            embedded_figs,
            vis_blockers,
        )
