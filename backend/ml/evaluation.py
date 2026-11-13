"""
Structure-Weighted Evaluation Protocol for Bioactivity Prediction.

Implements the approved primary metrics suite in pIC50 log units:
1. Weighted Mean Absolute Error (MAE_w)
2. Weighted Root Mean Squared Error (RMSE_w)
3. Weighted Coefficient of Determination (R2_w)
4. Structure-Level Median Absolute Error (MedAE_s)
5. Weighted Pearson Correlation (r_w)
6. Structure-Level Spearman Rank Correlation (rho_s) via scipy.stats.spearmanr

Also provides:
- Pre-test frozen Operational Potency Tiers (Weak, Intermediate, High)
- Scaffold-Grouped Bootstrap Resampling with Valid-Replicate Acceptance Rule (P_min = 0.95)
- Residual Diagnostics by Potency Tier and Applicability Domain Distance
- Supplementary unweighted metrics for comparison.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


class OperationalPotencyTier(str, Enum):
    """Predefined study-specific operational potency tiers."""
    WEAK = "Weak Measured Activity"
    INTERMEDIATE = "Intermediate Potency"
    HIGH = "High Potency"


def assign_potency_tier(pic50: float) -> str:
    """
    Assign a pIC50 value to a predefined operational potency tier.

    Boundaries:
    - Weak Measured Activity: pIC50 < 6.0 (half-open interval (-inf, 6.0))
    - Intermediate Potency: 6.0 <= pIC50 < 8.0 (half-open interval [6.0, 8.0))
    - High Potency: pIC50 >= 8.0 (half-open interval [8.0, inf))

    Exact boundary points map deterministically to the higher potency tier:
    6.000 -> Intermediate, 8.000 -> High.
    """
    val = float(pic50)
    if val < 6.0:
        return OperationalPotencyTier.WEAK.value
    elif val < 8.0:
        return OperationalPotencyTier.INTERMEDIATE.value
    else:
        return OperationalPotencyTier.HIGH.value


@dataclass
class EvaluationMetrics:
    """Container for structure-weighted and unweighted evaluation metrics."""
    # Primary Structure-Weighted Metrics
    mae_w: float
    rmse_w: float
    r2_w: float
    medae_s: float
    pearson_r_w: float
    spearman_rho_s: float

    # Supplementary Unweighted Metrics
    mae_unweighted: float
    rmse_unweighted: float
    r2_unweighted: float
    pearson_r_unweighted: float

    # Accounting
    n_records: int
    n_unique_structures: int
    total_weight: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mae_w": float(self.mae_w),
            "rmse_w": float(self.rmse_w),
            "r2_w": float(self.r2_w),
            "medae_s": float(self.medae_s),
            "pearson_r_w": float(self.pearson_r_w),
            "spearman_rho_s": float(self.spearman_rho_s),
            "mae_unweighted": float(self.mae_unweighted),
            "rmse_unweighted": float(self.rmse_unweighted),
            "r2_unweighted": float(self.r2_unweighted),
            "pearson_r_unweighted": float(self.pearson_r_unweighted),
            "n_records": int(self.n_records),
            "n_unique_structures": int(self.n_unique_structures),
            "total_weight": float(self.total_weight),
        }


def compute_weighted_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    structure_hashes: Optional[np.ndarray] = None,
) -> EvaluationMetrics:
    """
    Compute the approved suite of primary structure-weighted metrics and
    supplementary unweighted metrics in pIC50 log units.

    Args:
        y_true: Ground truth experimental pIC50 values (N,)
        y_pred: Model predicted pIC50 values (N,)
        sample_weight: Structure-aware sample weights w_i (N,). Default: uniform 1.0.
        structure_hashes: Standardized structure hashes for structure-level metrics (N,).

    Returns:
        EvaluationMetrics dataclass instance.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    n = len(y_t)
    if len(y_p) != n:
        raise ValueError(f"Length mismatch: y_true ({n}) vs y_pred ({len(y_p)})")

    if sample_weight is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)

    w_sum = float(np.sum(w))
    if w_sum <= 0:
        raise ValueError("Sum of sample weights must be positive")

    # Residuals
    diff = y_t - y_p

    # 1. Weighted MAE
    mae_w = float(np.sum(w * np.abs(diff)) / w_sum)

    # 2. Weighted RMSE
    rmse_w = float(np.sqrt(np.sum(w * (diff ** 2)) / w_sum))

    # 3. Weighted R2
    y_bar_w = float(np.sum(w * y_t) / w_sum)
    ss_tot_w = float(np.sum(w * ((y_t - y_bar_w) ** 2)))
    ss_res_w = float(np.sum(w * (diff ** 2)))
    r2_w = float(1.0 - (ss_res_w / ss_tot_w)) if ss_tot_w > 1e-12 else 0.0

    # 4. Weighted Pearson correlation
    y_p_bar_w = float(np.sum(w * y_p) / w_sum)
    cov_w = float(np.sum(w * (y_t - y_bar_w) * (y_p - y_p_bar_w)))
    var_t_w = float(np.sum(w * ((y_t - y_bar_w) ** 2)))
    var_p_w = float(np.sum(w * ((y_p - y_p_bar_w) ** 2)))
    if var_t_w > 1e-12 and var_p_w > 1e-12:
        pearson_r_w = float(cov_w / np.sqrt(var_t_w * var_p_w))
    else:
        pearson_r_w = 0.0

    # 5. Structure-Level Metrics (MedAE_s and rho_s)
    if structure_hashes is not None:
        df_struct = pd.DataFrame({
            "hash": structure_hashes,
            "y_true": y_t,
            "y_pred": y_p,
            "abs_error": np.abs(diff),
        })
        # Structure-level mean absolute error per structure, then median across unique structures
        struct_agg = df_struct.groupby("hash").agg({
            "y_true": "mean",
            "y_pred": "mean",
            "abs_error": "mean",
        })
        n_unique_structs = len(struct_agg)
        medae_s = float(struct_agg["abs_error"].median())

        # Structure-level Spearman rank correlation via scipy.stats.spearmanr (ties handled)
        if struct_agg["y_pred"].std() > 1e-12 and struct_agg["y_true"].std() > 1e-12:
            res_spearman = spearmanr(struct_agg["y_true"], struct_agg["y_pred"])
            spearman_rho_s = float(res_spearman.statistic)
        else:
            spearman_rho_s = 0.0
    else:
        n_unique_structs = n
        medae_s = float(np.median(np.abs(diff)))
        if np.std(y_p) > 1e-12 and np.std(y_t) > 1e-12:
            spearman_rho_s = float(spearmanr(y_t, y_p).statistic)
        else:
            spearman_rho_s = 0.0

    # Supplementary Unweighted Metrics
    mae_unw = float(np.mean(np.abs(diff)))
    rmse_unw = float(np.sqrt(np.mean(diff ** 2)))
    ss_tot_unw = float(np.sum((y_t - np.mean(y_t)) ** 2))
    ss_res_unw = float(np.sum(diff ** 2))
    r2_unw = float(1.0 - (ss_res_unw / ss_tot_unw)) if ss_tot_unw > 1e-12 else 0.0

    if np.std(y_p) > 1e-12 and np.std(y_t) > 1e-12:
        pearson_r_unw = float(np.corrcoef(y_t, y_p)[0, 1])
    else:
        pearson_r_unw = 0.0

    return EvaluationMetrics(
        mae_w=mae_w,
        rmse_w=rmse_w,
        r2_w=r2_w,
        medae_s=medae_s,
        pearson_r_w=pearson_r_w,
        spearman_rho_s=spearman_rho_s,
        mae_unweighted=mae_unw,
        rmse_unweighted=rmse_unw,
        r2_unweighted=r2_unw,
        pearson_r_unweighted=pearson_r_unw,
        n_records=n,
        n_unique_structures=n_unique_structs,
        total_weight=w_sum,
    )


@dataclass
class MetricBootstrapSummary:
    """Summary of bootstrap confidence interval calculation for a single metric."""
    metric_name: str
    point_estimate: float
    ci_lower: Optional[float]
    ci_upper: Optional[float]
    n_requested: int
    n_valid: int
    n_invalid: int
    is_available: bool
    status_message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "point_estimate": float(self.point_estimate),
            "ci_lower": float(self.ci_lower) if self.ci_lower is not None else None,
            "ci_upper": float(self.ci_upper) if self.ci_upper is not None else None,
            "n_requested": int(self.n_requested),
            "n_valid": int(self.n_valid),
            "n_invalid": int(self.n_invalid),
            "is_available": bool(self.is_available),
            "status_message": self.status_message,
        }


@dataclass
class ScaffoldBootstrapReport:
    """Comprehensive container for scaffold-grouped bootstrap confidence intervals."""
    mae_w: MetricBootstrapSummary
    rmse_w: MetricBootstrapSummary
    r2_w: MetricBootstrapSummary
    spearman_rho_s: MetricBootstrapSummary
    n_scaffold_clusters: int
    n_replicates_requested: int
    minimum_valid_proportion: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mae_w": self.mae_w.to_dict(),
            "rmse_w": self.rmse_w.to_dict(),
            "r2_w": self.r2_w.to_dict(),
            "spearman_rho_s": self.spearman_rho_s.to_dict(),
            "n_scaffold_clusters": int(self.n_scaffold_clusters),
            "n_replicates_requested": int(self.n_replicates_requested),
            "minimum_valid_proportion": float(self.minimum_valid_proportion),
        }


def compute_scaffold_bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scaffolds: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    structure_hashes: Optional[np.ndarray] = None,
    n_replicates: int = 1000,
    random_state: int = 42,
    min_valid_proportion: float = 0.95,
) -> ScaffoldBootstrapReport:
    """
    Compute 95% percentile confidence intervals via Scaffold-Grouped Bootstrap Resampling.

    Guarantees:
    1. Resampling is performed over intact Bemis-Murcko scaffold clusters with replacement.
    2. Member record structure weights and multiplicities are preserved.
    3. Handles tied ranks via scipy.stats.spearmanr on average ranks.
    4. Enforces the Valid-Bootstrap-Replicate Acceptance Rule (min_valid_proportion=0.95).
    5. Invalid/degenerate replicates are recorded and reported explicitly, never silently dropped.

    Args:
        y_true: Ground truth target vector (N,)
        y_pred: Predicted values (N,)
        scaffolds: Bemis-Murcko scaffold strings for clustering (N,)
        sample_weight: Structure-aware sample weights w_i (N,)
        structure_hashes: Standardized structure hashes (N,)
        n_replicates: Number of bootstrap iterations (default 1000)
        random_state: Random seed for deterministic cluster sampling
        min_valid_proportion: Minimum proportion of valid replicates required (default 0.95)

    Returns:
        ScaffoldBootstrapReport dataclass.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    scafs = np.asarray(scaffolds)
    n = len(y_t)

    w = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else np.ones(n, dtype=np.float64)
    hashes = np.asarray(structure_hashes) if structure_hashes is not None else np.array([f"S_{i}" for i in range(n)])

    # Compute baseline canonical point estimates
    base_metrics = compute_weighted_metrics(y_t, y_p, sample_weight=w, structure_hashes=hashes)

    # Build scaffold cluster mapping
    df = pd.DataFrame({
        "scaffold": scafs,
        "index": np.arange(n),
    })
    unique_scaffolds = df["scaffold"].unique()
    n_scaffold_clusters = len(unique_scaffolds)

    scaffold_to_indices = {scaf: df.loc[df["scaffold"] == scaf, "index"].values for scaf in unique_scaffolds}

    rng = np.random.default_rng(random_state)

    # Containers for bootstrap replicate metrics
    boot_mae: List[float] = []
    boot_rmse: List[float] = []
    boot_r2: List[float] = []
    boot_rho: List[float] = []

    for _ in range(n_replicates):
        # Sample scaffold clusters with replacement
        sampled_scaffolds = rng.choice(unique_scaffolds, size=n_scaffold_clusters, replace=True)

        # Assemble resampled record indices preserving multiplicities
        resampled_idx_list = [scaffold_to_indices[scaf] for scaf in sampled_scaffolds]
        resampled_indices = np.concatenate(resampled_idx_list)

        y_t_boot = y_t[resampled_indices]
        y_p_boot = y_p[resampled_indices]
        w_boot = w[resampled_indices]
        h_boot = hashes[resampled_indices]

        # Evaluate metrics on resampled partition
        try:
            m = compute_weighted_metrics(y_t_boot, y_p_boot, sample_weight=w_boot, structure_hashes=h_boot)

            # Check validity of each metric
            if np.isfinite(m.mae_w):
                boot_mae.append(m.mae_w)
            if np.isfinite(m.rmse_w):
                boot_rmse.append(m.rmse_w)
            # R2 requires finite and non-zero target variance
            if np.isfinite(m.r2_w) and np.std(y_t_boot) > 1e-12:
                boot_r2.append(m.r2_w)
            # Spearman requires non-zero prediction variance and non-zero target variance
            if np.isfinite(m.spearman_rho_s) and np.std(y_p_boot) > 1e-12 and np.std(y_t_boot) > 1e-12:
                boot_rho.append(m.spearman_rho_s)
        except Exception:
            # Replicate failed / invalid
            pass

    def _summarize_metric(
        name: str,
        point_est: float,
        values: List[float],
    ) -> MetricBootstrapSummary:
        n_valid = len(values)
        n_invalid = n_replicates - n_valid
        valid_prop = n_valid / n_replicates

        if valid_prop >= min_valid_proportion and n_valid >= 10:
            ci_low = float(np.percentile(values, 2.5))
            ci_high = float(np.percentile(values, 97.5))
            is_avail = True
            msg = f"95% CI computed from {n_valid}/{n_replicates} valid replicates ({valid_prop*100:.1f}%)."
        else:
            ci_low = None
            ci_high = None
            is_avail = False
            msg = (
                f"UNAVAILABLE: Valid replicate proportion ({valid_prop*100:.1f}%) "
                f"fell below required threshold ({min_valid_proportion*100:.1f}%)."
            )

        return MetricBootstrapSummary(
            metric_name=name,
            point_estimate=point_est,
            ci_lower=ci_low,
            ci_upper=ci_high,
            n_requested=n_replicates,
            n_valid=n_valid,
            n_invalid=n_invalid,
            is_available=is_avail,
            status_message=msg,
        )

    summary_mae = _summarize_metric("mae_w", base_metrics.mae_w, boot_mae)
    summary_rmse = _summarize_metric("rmse_w", base_metrics.rmse_w, boot_rmse)
    summary_r2 = _summarize_metric("r2_w", base_metrics.r2_w, boot_r2)
    summary_rho = _summarize_metric("spearman_rho_s", base_metrics.spearman_rho_s, boot_rho)

    return ScaffoldBootstrapReport(
        mae_w=summary_mae,
        rmse_w=summary_rmse,
        r2_w=summary_r2,
        spearman_rho_s=summary_rho,
        n_scaffold_clusters=n_scaffold_clusters,
        n_replicates_requested=n_replicates,
        minimum_valid_proportion=min_valid_proportion,
    )


def compute_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    ad_distances: Optional[np.ndarray] = None,
    ad_statuses: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute residual diagnostics:
    - Error distribution summary (mean residual, standard deviation, skewness).
    - Error breakdown by Operational Potency Tier.
    - Error breakdown by Applicability Domain category (if provided).
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    n = len(y_t)
    w = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else np.ones(n, dtype=np.float64)

    residuals = y_t - y_p
    abs_errors = np.abs(residuals)

    # 1. Overall Residual Distribution
    w_sum = float(np.sum(w))
    mean_res_w = float(np.sum(w * residuals) / w_sum)
    var_res_w = float(np.sum(w * ((residuals - mean_res_w) ** 2)) / w_sum)
    std_res_w = float(np.sqrt(var_res_w))

    # 2. Breakdown by Operational Potency Tier
    potency_tiers = [assign_potency_tier(val) for val in y_t]
    tier_breakdown: Dict[str, Dict[str, Any]] = {}

    df_diag = pd.DataFrame({
        "y_true": y_t,
        "y_pred": y_p,
        "weight": w,
        "residual": residuals,
        "abs_error": abs_errors,
        "tier": potency_tiers,
    })

    for tier_val in [t.value for t in OperationalPotencyTier]:
        sub = df_diag[df_diag["tier"] == tier_val]
        if len(sub) > 0:
            sub_w = sub["weight"].values
            sub_w_sum = float(np.sum(sub_w))
            tier_mae_w = float(np.sum(sub_w * sub["abs_error"].values) / sub_w_sum)
            tier_rmse_w = float(np.sqrt(np.sum(sub_w * (sub["residual"].values ** 2)) / sub_w_sum))
            tier_breakdown[tier_val] = {
                "n_records": len(sub),
                "total_weight": sub_w_sum,
                "mae_w": tier_mae_w,
                "rmse_w": tier_rmse_w,
                "mean_residual": float(np.sum(sub_w * sub["residual"].values) / sub_w_sum),
            }
        else:
            tier_breakdown[tier_val] = {
                "n_records": 0,
                "total_weight": 0.0,
                "mae_w": 0.0,
                "rmse_w": 0.0,
                "mean_residual": 0.0,
            }

    # 3. Breakdown by Applicability Domain Status (if provided)
    ad_breakdown: Dict[str, Dict[str, Any]] = {}
    if ad_statuses is not None and len(ad_statuses) == n:
        df_diag["ad_status"] = ad_statuses
        for status_val in ["INSIDE_DOMAIN", "BORDERLINE", "OUTSIDE_DOMAIN"]:
            sub_ad = df_diag[df_diag["ad_status"] == status_val]
            if len(sub_ad) > 0:
                sub_w = sub_ad["weight"].values
                sub_w_sum = float(np.sum(sub_w))
                ad_mae_w = float(np.sum(sub_w * sub_ad["abs_error"].values) / sub_w_sum)
                ad_rmse_w = float(np.sqrt(np.sum(sub_w * (sub_ad["residual"].values ** 2)) / sub_w_sum))
                ad_breakdown[status_val] = {
                    "n_records": len(sub_ad),
                    "total_weight": sub_w_sum,
                    "mae_w": ad_mae_w,
                    "rmse_w": ad_rmse_w,
                }
            else:
                ad_breakdown[status_val] = {
                    "n_records": 0,
                    "total_weight": 0.0,
                    "mae_w": 0.0,
                    "rmse_w": 0.0,
                }

    return {
        "overall": {
            "mean_residual_w": mean_res_w,
            "std_residual_w": std_res_w,
            "n_records": n,
            "total_weight": w_sum,
        },
        "operational_potency_tiers": tier_breakdown,
        "applicability_domain": ad_breakdown,
    }
