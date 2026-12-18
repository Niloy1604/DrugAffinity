"""
Phase 5 — Mondrian / AD-Stratified Split-Conformal Prediction Intervals.

Computes finite-sample-corrected conformal quantiles on an independent calibration
split (stratified by Applicability Domain when n_cal >= min_stratum_size, with
global fallback) and evaluates empirical coverage on untouched held-out test data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel


class ConformalEndpointCalibrator(BaseModel):
    """Persisted split-conformal half-widths (|y - y_hat|) per AD stratum."""

    endpoint_id: str
    alpha_80: float = 0.20
    alpha_95: float = 0.05
    global_q80: float
    global_q95: float
    stratum_q80: Dict[str, float]
    stratum_q95: Dict[str, float]
    stratum_cal_counts: Dict[str, int]
    min_stratum_size: int = 20

    def interval_for(
        self, y_pred: float, ad_status: str, *, level: float = 0.95
    ) -> Tuple[float, float]:
        if level == 0.80:
            half = self.stratum_q80.get(ad_status, self.global_q80)
        else:
            half = self.stratum_q95.get(ad_status, self.global_q95)
        return (float(y_pred - half), float(y_pred + half))


def _conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    n = len(abs_residuals)
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(abs_residuals, level, method="higher"))


def fit_ad_stratified_conformal(
    *,
    endpoint_id: str,
    y_cal: Sequence[float],
    y_pred_cal: Sequence[float],
    ad_cal: Sequence[str],
    min_stratum_size: int = 20,
) -> ConformalEndpointCalibrator:
    """Fit Mondrian split-conformal quantiles on independent calibration residuals."""
    yt = np.asarray(y_cal, dtype=np.float64)
    yp = np.asarray(y_pred_cal, dtype=np.float64)
    ads = np.asarray(list(ad_cal), dtype=object)
    abs_res = np.abs(yt - yp)

    global_q80 = _conformal_quantile(abs_res, 0.20)
    global_q95 = _conformal_quantile(abs_res, 0.05)

    stratum_q80: Dict[str, float] = {}
    stratum_q95: Dict[str, float] = {}
    stratum_counts: Dict[str, int] = {}

    for stratum in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
        mask = ads == stratum
        cnt = int(np.sum(mask))
        stratum_counts[stratum] = cnt
        if cnt >= min_stratum_size:
            stratum_q80[stratum] = _conformal_quantile(abs_res[mask], 0.20)
            stratum_q95[stratum] = _conformal_quantile(abs_res[mask], 0.05)
        else:
            stratum_q80[stratum] = global_q80
            stratum_q95[stratum] = global_q95

    return ConformalEndpointCalibrator(
        endpoint_id=endpoint_id,
        global_q80=global_q80,
        global_q95=global_q95,
        stratum_q80=stratum_q80,
        stratum_q95=stratum_q95,
        stratum_cal_counts=stratum_counts,
        min_stratum_size=min_stratum_size,
    )


def evaluate_conformal_coverage(
    calibrator: ConformalEndpointCalibrator,
    *,
    y_test: Sequence[float],
    y_pred_test: Sequence[float],
    ad_test: Sequence[str],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Evaluate untouched held-out empirical coverage overall and per AD stratum."""
    yt = np.asarray(y_test, dtype=np.float64)
    yp = np.asarray(y_pred_test, dtype=np.float64)
    ads = np.asarray(list(ad_test), dtype=object)

    out: Dict[str, Dict[str, Optional[float]]] = {}
    for name, mask in [
        ("overall", np.ones(len(yt), dtype=bool)),
        ("IN_DOMAIN", ads == "IN_DOMAIN"),
        ("BORDERLINE", ads == "BORDERLINE"),
        ("OUT_OF_DOMAIN", ads == "OUT_OF_DOMAIN"),
    ]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            out[name] = {"n": 0, "coverage_80": None, "coverage_95": None}
            continue
        cov80 = []
        cov95 = []
        for i in idx:
            lo80, hi80 = calibrator.interval_for(float(yp[i]), str(ads[i]), level=0.80)
            lo95, hi95 = calibrator.interval_for(float(yp[i]), str(ads[i]), level=0.95)
            cov80.append(lo80 <= float(yt[i]) <= hi80)
            cov95.append(lo95 <= float(yt[i]) <= hi95)
        out[name] = {
            "n": float(len(idx)),
            "coverage_80": float(np.mean(cov80)),
            "coverage_95": float(np.mean(cov95)),
        }
    return out


def save_conformal_bundle(calibrators: Dict[str, ConformalEndpointCalibrator], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.model_dump() for k, v in calibrators.items()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_conformal_bundle(path: Path) -> Dict[str, ConformalEndpointCalibrator]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: ConformalEndpointCalibrator(**v) for k, v in raw.items()}
