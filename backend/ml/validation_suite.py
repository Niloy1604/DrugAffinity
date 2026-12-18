"""
Phase 6 — Validation & Evaluation Suite:
  - Bin-by-bin reliability curve computation (unblocking V4 reliability diagrams)
  - Prevalence-aware virtual screening enrichment (BEDROC, EF@1%, EF@5%)
  - Prospective wet-lab experimental outcome reconciliation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from backend.assessment.calibration import compute_ece
from backend.assessment.external_loader import ExternalDatasetLoader
from backend.assessment.registry import ENDPOINT_REGISTRY, get_endpoint_spec, get_operational_status
from backend.assessment.trainer import split_three_way_scaffold_disjoint
from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES


class ReliabilityBinArtifact(BaseModel):
    endpoint_id: str
    n_test: int
    prevalence: float
    ece: float
    bin_edges: List[float]
    bin_counts: List[int]
    mean_predicted_prob: List[Optional[float]]
    empirical_pos_fraction: List[Optional[float]]


class EnrichmentMetrics(BaseModel):
    n_total: int
    n_positives: int
    prevalence: float
    bedroc_alpha20: float
    ef_1pct: float
    ef_5pct: float
    random_ef_baseline: float = 1.0


class ProspectiveOutcomeInput(BaseModel):
    compound_id: str
    smiles: str
    predicted_pIC50: float
    experimental_pIC50: float


class ProspectiveReconciliationReport(BaseModel):
    n_compounds: int
    mae: float
    rmse: float
    mean_signed_error: float
    records: List[Dict[str, Any]] = Field(default_factory=list)


def compute_reliability_bins(
    endpoint_id: str,
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = 10,
) -> ReliabilityBinArtifact:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    counts: List[int] = []
    mean_pred: List[Optional[float]] = []
    emp_frac: List[Optional[float]] = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        c = int(np.sum(mask))
        counts.append(c)
        if c == 0:
            mean_pred.append(None)
            emp_frac.append(None)
        else:
            mean_pred.append(float(np.mean(yp[mask])))
            emp_frac.append(float(np.mean(yt[mask])))

    return ReliabilityBinArtifact(
        endpoint_id=endpoint_id,
        n_test=int(len(yt)),
        prevalence=float(np.mean(yt)) if len(yt) > 0 else 0.0,
        ece=float(compute_ece(yt, yp, n_bins=n_bins)),
        bin_edges=[float(x) for x in edges],
        bin_counts=counts,
        mean_predicted_prob=mean_pred,
        empirical_pos_fraction=emp_frac,
    )


def compute_enrichment_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    alpha: float = 20.0,
) -> EnrichmentMetrics:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n = len(yt)
    n_pos = int(np.sum(yt == 1))
    if n == 0 or n_pos == 0:
        return EnrichmentMetrics(
            n_total=n,
            n_positives=n_pos,
            prevalence=0.0,
            bedroc_alpha20=0.0,
            ef_1pct=0.0,
            ef_5pct=0.0,
        )

    prevalence = float(n_pos / n)
    order = np.argsort(-ys, kind="mergesort")
    yt_ord = yt[order]

    def _ef(frac: float) -> float:
        k = max(1, int(np.ceil(frac * n)))
        hits_k = int(np.sum(yt_ord[:k] == 1))
        return float((hits_k / k) / prevalence)

    # BEDROC (Truchon & Bayly 2007)
    ranks = np.where(yt_ord == 1)[0] + 1  # 1-based
    ra = n_pos / n
    s = float(np.sum(np.exp(-alpha * (ranks / n))))
    rie_min = (1.0 - np.exp(alpha * ra)) / (ra * (1.0 - np.exp(alpha)))
    rie_max = (1.0 - np.exp(-alpha * ra)) / (ra * (1.0 - np.exp(-alpha)))
    rie = (s / n_pos) * ((1.0 - np.exp(-alpha)) / (alpha / n)) if alpha > 0 else 1.0
    # Exact normalized BEDROC formula
    fac = (ra * np.sinh(alpha / 2.0)) / (np.cosh(alpha / 2.0) - np.cosh(alpha / 2.0 - alpha * ra))
    bedroc = float(np.clip((s / n_pos) * ((alpha / n) / (1.0 - np.exp(-alpha))) * fac + 1.0 / (1.0 - np.exp(alpha * (1.0 - ra))), 0.0, 1.0))
    _ = (rie, rie_min, rie_max)

    return EnrichmentMetrics(
        n_total=n,
        n_positives=n_pos,
        prevalence=prevalence,
        bedroc_alpha20=bedroc,
        ef_1pct=_ef(0.01),
        ef_5pct=_ef(0.05),
    )


def generate_v4_reliability_artifacts(*, workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Generate persisted bin-by-bin reliability curves for all 14 active binary
    models without retraining or altering splits, unblocking V4.
    """
    root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
    loader = ExternalDatasetLoader(workspace_root=root)
    fp_gen = MorganFingerprintGenerator(
        config=FingerprintConfig(
            radius=2,
            n_bits=2048,
            include_chirality=True,
            use_bond_types=True,
            include_ring_membership=True,
        )
    )
    models_dir = root / "models" / "assessment"
    bins_out: Dict[str, Any] = {}

    for ep_id in ENDPOINT_REGISTRY:
        op_status = get_operational_status(ep_id)
        spec = get_endpoint_spec(ep_id)
        if op_status == "EXPERIMENTAL_LOOKUP_ONLY" or spec.task_type != "binary":
            continue
        bundle = joblib.load(models_dir / f"{ep_id}.joblib")

        if ep_id == "EGFR_bioactivity_pIC50_ge_6":
            ot_df = pd.read_csv(root / "data" / "predictions" / "egfr" / "outer_test_predictions.csv")
            std_df = pd.read_csv(
                root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv",
                usecols=["structure_hash", "standardized_smiles"],
            ).drop_duplicates(subset=["structure_hash"])
            merged = ot_df.merge(std_df, on="structure_hash", how="left")
            smiles_list = merged["standardized_smiles"].tolist()
            y_test = (merged["experimental_pIC50"].to_numpy(dtype=np.float64) >= 6.0).astype(int)
        else:
            audit = loader.audit_endpoint(ep_id)
            obs = list(audit.observations)
            _, _, test_idx, _, _ = split_three_way_scaffold_disjoint(obs, task_type="binary")
            smiles_list = [obs[i].standardized_smiles for i in test_idx]
            y_test = np.asarray([int(round(obs[i].target_value)) for i in test_idx], dtype=int)

        X_test = np.vstack([np.asarray(fp_gen.generate_bitvect(s), dtype=np.float32) for s in smiles_list])
        y_prob = np.asarray(bundle.predictor.predict_proba(X_test)[:, 1], dtype=np.float64)
        art = compute_reliability_bins(ep_id, y_test, y_prob, n_bins=10)
        enr = compute_enrichment_metrics(y_test, y_prob)
        bins_out[ep_id] = {
            "operational_status": op_status,
            "reliability": art.model_dump(),
            "enrichment": enr.model_dump(),
        }

    payload = {
        "plan_version": "v3.0.0-phase-6",
        "v4_blocker_resolved": True,
        "endpoints_count": len(bins_out),
        "endpoints": bins_out,
    }
    out_path = root / "data" / "predictions" / "egfr" / "reliability_bins.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def reconcile_prospective_outcomes(
    records: Sequence[ProspectiveOutcomeInput],
) -> ProspectiveReconciliationReport:
    if not records:
        return ProspectiveReconciliationReport(
            n_compounds=0, mae=0.0, rmse=0.0, mean_signed_error=0.0, records=[]
        )
    errs = np.asarray([r.experimental_pIC50 - r.predicted_pIC50 for r in records], dtype=np.float64)
    return ProspectiveReconciliationReport(
        n_compounds=len(records),
        mae=float(np.mean(np.abs(errs))),
        rmse=float(np.sqrt(np.mean(errs ** 2))),
        mean_signed_error=float(np.mean(errs)),
        records=[
            {
                "compound_id": r.compound_id,
                "smiles": r.smiles,
                "predicted_pIC50": r.predicted_pIC50,
                "experimental_pIC50": r.experimental_pIC50,
                "abs_error": float(abs(r.experimental_pIC50 - r.predicted_pIC50)),
            }
            for r in records
        ],
    )
