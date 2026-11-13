"""
Structure-Weighted Evaluation Protocol for Bioactivity Prediction.

Implements the approved primary metrics suite in pIC50 log units:
1. Weighted Mean Absolute Error (MAE_w)
2. Weighted Root Mean Squared Error (RMSE_w)
3. Weighted Coefficient of Determination (R2_w)
4. Structure-Level Median Absolute Error (MedAE_s)
5. Weighted Pearson Correlation (r_w)
6. Structure-Level Spearman Rank Correlation (rho_s)

Also provides unweighted record-level metrics for supplementary reporting.
"""

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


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

        # Structure-level Spearman rank correlation
        if struct_agg["y_pred"].std() > 1e-12:
            res_spearman = spearmanr(struct_agg["y_true"], struct_agg["y_pred"])
            spearman_rho_s = float(res_spearman.statistic)
        else:
            spearman_rho_s = 0.0
    else:
        n_unique_structs = n
        medae_s = float(np.median(np.abs(diff)))
        if np.std(y_p) > 1e-12:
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
