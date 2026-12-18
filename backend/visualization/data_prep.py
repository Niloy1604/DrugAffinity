"""Read-Only Data Preparation for Plan 6.4 Visualization Dashboard (v2.1.3).

Strictly read-only:
  - Reads persisted Phase 4.4 evaluation files and Plan 6.3 *.report.json sidecars.
  - NEVER calls `split_scaffold_disjoint` to regenerate or approximate held_out_test.
  - Explicitly reports the missing persisted Plan 6.3 split-membership blocker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.assessment.registry import ENDPOINT_REGISTRY, get_operational_status
from backend.visualization.models import (
    CalibrationSummaryRecord,
    RegressionSummaryRecord,
    ReliabilityBinPoint,
)

SPLIT_MEMBERSHIP_BLOCKER = (
    "V4 bin-by-bin reliability curves BLOCKED: no persisted per-sample "
    "train/calibration/held_out_test split-membership or reliability-bin artifact "
    "exists on disk for Plan 6.3 endpoints; split_scaffold_disjoint is prohibited."
)


def load_outer_test_data(
    predictions_path: Path,
    report_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load frozen Phase 4.4 outer_test predictions CSV and evaluation report JSON."""
    df = pd.read_csv(predictions_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cis = report.get("scaffold_bootstrap_95_ci") or {}
    for entry in cis.values():
        if isinstance(entry, dict):
            if "ci_low" not in entry and "ci_lower" in entry:
                entry["ci_low"] = entry["ci_lower"]
            if "ci_high" not in entry and "ci_upper" in entry:
                entry["ci_high"] = entry["ci_upper"]
    return df, report


def load_persisted_endpoint_reports(
    models_dir: Path,
) -> Tuple[
    List[CalibrationSummaryRecord],
    List[RegressionSummaryRecord],
    List[str],
    Dict[str, int],
]:
    """
    Load persisted Plan 6.3 *.report.json sidecars without touching .joblib weights
    or regenerating splits.

    Returns:
        (binary_summaries, regression_summaries, missing_bundle_endpoints, op_counts)
    """
    binary_summaries: List[CalibrationSummaryRecord] = []
    regression_summaries: List[RegressionSummaryRecord] = []
    missing_bundle_endpoints: List[str] = []

    op_counts: Dict[str, int] = {
        "RETAIN_PROMOTED": 0,
        "INFORMATIONAL_REVIEW_ONLY": 0,
        "EXPERIMENTAL_LOOKUP_ONLY": 0,
    }

    for spec in ENDPOINT_REGISTRY.values():
        op_status = get_operational_status(spec.endpoint_id)
        op_counts[op_status] = op_counts.get(op_status, 0) + 1

        report_path = models_dir / f"{spec.endpoint_id}.report.json"
        if not report_path.exists():
            missing_bundle_endpoints.append(spec.endpoint_id)
            continue

        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = report.get("held_out_metrics", {}) or {}
        baselines = report.get("trivial_baseline_metrics", {}) or {}
        split_counts = report.get("split_counts", {}) or {}
        n_test = (split_counts.get("held_out_test") or {}).get("n_total")

        if spec.task_type == "binary":
            roc = metrics.get("roc_auc") or {}
            pr = metrics.get("pr_auc") or {}
            brier = metrics.get("brier_score") or {}
            ece = metrics.get("ece") or {}
            ll = metrics.get("log_loss") or {}

            binary_summaries.append(
                CalibrationSummaryRecord(
                    endpoint_id=spec.endpoint_id,
                    operational_status=op_status,
                    is_blocked_audit_only=(op_status == "EXPERIMENTAL_LOOKUP_ONLY"),
                    calibration_method=report.get("calibration_method"),
                    ece=ece.get("value"),
                    ece_ci_low=ece.get("ci_low"),
                    ece_ci_high=ece.get("ci_high"),
                    brier_score=brier.get("value"),
                    brier_ci_low=brier.get("ci_low"),
                    brier_ci_high=brier.get("ci_high"),
                    dummy_brier_score=baselines.get("dummy_brier_score"),
                    log_loss=ll.get("value"),
                    log_loss_ci_low=ll.get("ci_low"),
                    log_loss_ci_high=ll.get("ci_high"),
                    roc_auc=roc.get("value"),
                    roc_auc_ci_low=roc.get("ci_low"),
                    roc_auc_ci_high=roc.get("ci_high"),
                    roc_auc_n_valid=roc.get("n_valid"),
                    pr_auc=pr.get("value"),
                    pr_auc_ci_low=pr.get("ci_low"),
                    pr_auc_ci_high=pr.get("ci_high"),
                    dummy_pr_auc=baselines.get("dummy_pr_auc"),
                    pr_auc_n_valid=pr.get("n_valid"),
                    n_test=n_test,
                )
            )
        else:
            mae = metrics.get("mae") or {}
            r2 = metrics.get("r2") or {}
            rho = metrics.get("spearman_rho") or {}

            regression_summaries.append(
                RegressionSummaryRecord(
                    endpoint_id=spec.endpoint_id,
                    operational_status=op_status,
                    units=spec.units,
                    mae=mae.get("value"),
                    mae_ci_low=mae.get("ci_low"),
                    mae_ci_high=mae.get("ci_high"),
                    dummy_mae=baselines.get("dummy_mae"),
                    r2=r2.get("value"),
                    r2_ci_low=r2.get("ci_low"),
                    r2_ci_high=r2.get("ci_high"),
                    spearman_rho=rho.get("value"),
                    spearman_ci_low=rho.get("ci_low"),
                    spearman_ci_high=rho.get("ci_high"),
                    n_valid=r2.get("n_valid"),
                    n_test=n_test,
                )
            )

    return binary_summaries, regression_summaries, missing_bundle_endpoints, op_counts


def load_persisted_reliability_bins(
    models_dir: Path,
    reliability_bins_path: Optional[Path] = None,
) -> Optional[Dict[str, List[ReliabilityBinPoint]]]:
    """
    Load explicitly persisted bin-by-bin reliability curves if supplied.
    Returns None when no authoritative persisted reliability-bin artifact exists.
    Never regenerates splits via split_scaffold_disjoint.
    """
    target = reliability_bins_path or (models_dir / "reliability_bins.json")
    if not target.exists():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    parsed: Dict[str, List[ReliabilityBinPoint]] = {}

    # Support v3.0.0 nested schema: {"endpoints": {endpoint_id: {"reliability": {...}}}}
    if isinstance(raw, dict) and "endpoints" in raw and isinstance(raw["endpoints"], dict):
        for endpoint_id, ep_obj in raw["endpoints"].items():
            rel = ep_obj.get("reliability") if isinstance(ep_obj, dict) else None
            if not isinstance(rel, dict):
                continue
            counts = rel.get("bin_counts") or []
            mean_p = rel.get("mean_predicted_prob") or []
            emp_f = rel.get("empirical_pos_fraction") or []
            pts: List[ReliabilityBinPoint] = []
            for b_idx, (cnt, mp, ef) in enumerate(zip(counts, mean_p, emp_f)):
                if mp is None or ef is None:
                    continue
                pts.append(
                    ReliabilityBinPoint(
                        bin_index=b_idx,
                        mean_predicted=float(mp),
                        fraction_positive=float(ef),
                        count=int(cnt),
                    )
                )
            if pts:
                parsed[endpoint_id] = pts
        return parsed or None

    for endpoint_id, bins in raw.items():
        if isinstance(bins, list):
            parsed[endpoint_id] = [ReliabilityBinPoint(**b) for b in bins]
    return parsed or None
