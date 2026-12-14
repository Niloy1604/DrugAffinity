"""Probability Calibration & Empirical Residual Intervals (Stage 6.3.3, Plan 6.3 v2.0.8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

ECE_N_BINS: int = 10
CalibrationMethod = Literal["sigmoid", "isotonic"]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = ECE_N_BINS) -> float:
    """
    Compute Expected Calibration Error (ECE) using fixed uniform-width bins over [0.0, 1.0].
    Pre-registered at n_bins=10 prior to held_out_test evaluation.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p > lo) & (y_p <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(y_p[mask]))
        avg_acc = float(np.mean(y_t[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


@dataclass(frozen=True)
class FrozenCalibrationResult:
    """Result of fitting a calibrator on a FrozenEstimator using the calibration split."""

    calibrator: CalibratedClassifierCV
    method: CalibrationMethod
    base_estimator_unmodified_verified: bool


def fit_frozen_calibrator(
    base_estimator: object,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    method: CalibrationMethod = "sigmoid",
) -> FrozenCalibrationResult:
    """
    5-step freeze-then-calibrate sequence (Plan 6.3 v2.0.8):
      - Assumes base_estimator was already fitted exclusively on train.
      - Wraps in sklearn.frozen.FrozenEstimator.
      - Fits CalibratedClassifierCV on scaffold-disjoint calibration split only.
      - Programmatically verifies base_estimator predictions are bit-for-bit unchanged.
    """
    raw_before = base_estimator.predict_proba(X_cal)  # type: ignore[attr-defined]
    frozen = FrozenEstimator(base_estimator)
    calibrator = CalibratedClassifierCV(estimator=frozen, method=method)
    calibrator.fit(X_cal, y_cal)
    raw_after = base_estimator.predict_proba(X_cal)  # type: ignore[attr-defined]

    unmodified = bool(np.array_equal(raw_before, raw_after))
    if not unmodified:
        raise RuntimeError("Calibration mutated base_estimator predictions; aborting.")

    return FrozenCalibrationResult(
        calibrator=calibrator,
        method=method,
        base_estimator_unmodified_verified=unmodified,
    )


@dataclass(frozen=True)
class EmpiricalResidualIntervals:
    """
    Empirical validation residual quantiles (|y - y_hat| on calibration split).
    Explicitly NOT labeled as conformal prediction intervals.
    """

    q80_abs_residual: float
    q95_abs_residual: float
    n_calibration: int
    uncertainty_method: str = "EMPIRICAL_VALIDATION_RESIDUAL_INTERVAL"


def fit_empirical_residual_intervals(
    y_cal: np.ndarray,
    y_pred_cal: np.ndarray,
) -> EmpiricalResidualIntervals:
    """Fit empirical |y - y_hat| quantiles on the scaffold-disjoint calibration split."""
    abs_res = np.abs(np.asarray(y_cal, dtype=np.float64) - np.asarray(y_pred_cal, dtype=np.float64))
    if len(abs_res) == 0:
        raise ValueError("Calibration split is empty.")
    return EmpiricalResidualIntervals(
        q80_abs_residual=float(np.quantile(abs_res, 0.80)),
        q95_abs_residual=float(np.quantile(abs_res, 0.95)),
        n_calibration=int(len(abs_res)),
    )
