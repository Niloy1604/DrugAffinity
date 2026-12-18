"""
Phase 5 — Multi-Task Neural Architecture (Pure-NumPy Local Inference).

Jointly predicts correlated target bioactivity and ADMET/toxicity endpoints
(egfr_pIC50, aqsoldb_logS, caco2_logPapp, herg_blockade) from 2048-bit ECFP4
fingerprints via a shared encoder trained on Kaggle GPU/TPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from pydantic import BaseModel

from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.ml.conformal import ConformalEndpointCalibrator, load_conformal_bundle
from backend.ml.inference import BioactivityInferenceService


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


class MultiTaskPredictionResponse(BaseModel):
    smiles: str
    ad_status: str
    egfr_pIC50: float
    egfr_ci80: Optional[tuple[float, float]] = None
    egfr_ci95: Optional[tuple[float, float]] = None
    aqsoldb_logS: float
    aqsoldb_ci80: Optional[tuple[float, float]] = None
    aqsoldb_ci95: Optional[tuple[float, float]] = None
    caco2_logPapp: float
    caco2_ci80: Optional[tuple[float, float]] = None
    caco2_ci95: Optional[tuple[float, float]] = None
    herg_risk_probability: float
    conformal_intervals_validated: bool


class NumpyMultiTaskModel:
    """Pure-NumPy multi-task MLP compatible with kaggle/train_phase5_multitask_tpu.py (.npz)."""

    def __init__(self, weights_path: Path) -> None:
        npz = np.load(weights_path)
        self.w1 = npz["w1"]
        self.b1 = npz["b1"]
        self.w2 = npz["w2"]
        self.b2 = npz["b2"]
        self.head_egfr_w = npz["head_egfr_w"]
        self.head_egfr_b = npz["head_egfr_b"]
        self.head_aq_w = npz["head_aq_w"]
        self.head_aq_b = npz["head_aq_b"]
        self.head_caco_w = npz["head_caco_w"]
        self.head_caco_b = npz["head_caco_b"]
        self.head_herg_w = npz["head_herg_w"]
        self.head_herg_b = npz["head_herg_b"]

    def predict_fp(self, fp: np.ndarray) -> Dict[str, float]:
        x = np.asarray(fp, dtype=np.float32)
        h1 = _relu(x @ self.w1 + self.b1)
        h2 = _relu(h1 @ self.w2 + self.b2)
        return {
            "egfr_pIC50": float((h2 @ self.head_egfr_w + self.head_egfr_b)[0]),
            "aqsoldb_logS": float((h2 @ self.head_aq_w + self.head_aq_b)[0]),
            "caco2_logPapp": float((h2 @ self.head_caco_w + self.head_caco_b)[0]),
            "herg_risk_probability": _sigmoid(float((h2 @ self.head_herg_w + self.head_herg_b)[0])),
        }


class MultiTaskInferenceService:
    """Loads Kaggle-trained multi-task weights + conformal calibrators for local inference."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._weights_path = self._root / "models" / "multitask" / "egfr_admet_multitask.npz"
        self._conformal_path = self._root / "models" / "multitask" / "conformal_quantiles.json"
        self._fp_gen = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )
        self._egfr_inf: Optional[BioactivityInferenceService] = None

    def is_available(self) -> bool:
        return self._weights_path.exists()

    def predict_smiles(self, smiles: str) -> MultiTaskPredictionResponse:
        if not self.is_available():
            raise FileNotFoundError(
                "Multi-task model not found at models/multitask/egfr_admet_multitask.npz"
            )
        if self._egfr_inf is None:
            self._egfr_inf = BioactivityInferenceService(workspace_root=self._root)
        egfr_res = self._egfr_inf.predict_smiles(smiles, target_id="egfr")
        ad_status = egfr_res.ad_status

        bv = self._fp_gen.generate_bitvect(smiles)
        fp = np.asarray(bv, dtype=np.float32)
        preds = NumpyMultiTaskModel(self._weights_path).predict_fp(fp)

        calibrators: Dict[str, ConformalEndpointCalibrator] = (
            load_conformal_bundle(self._conformal_path) if self._conformal_path.exists() else {}
        )
        has_conf = bool(calibrators)

        return MultiTaskPredictionResponse(
            smiles=egfr_res.standardized_smiles,
            ad_status=ad_status,
            egfr_pIC50=preds["egfr_pIC50"],
            egfr_ci80=(
                calibrators["egfr"].interval_for(preds["egfr_pIC50"], ad_status, level=0.80)
                if "egfr" in calibrators
                else None
            ),
            egfr_ci95=(
                calibrators["egfr"].interval_for(preds["egfr_pIC50"], ad_status, level=0.95)
                if "egfr" in calibrators
                else None
            ),
            aqsoldb_logS=preds["aqsoldb_logS"],
            aqsoldb_ci80=(
                calibrators["aqsoldb"].interval_for(preds["aqsoldb_logS"], ad_status, level=0.80)
                if "aqsoldb" in calibrators
                else None
            ),
            aqsoldb_ci95=(
                calibrators["aqsoldb"].interval_for(preds["aqsoldb_logS"], ad_status, level=0.95)
                if "aqsoldb" in calibrators
                else None
            ),
            caco2_logPapp=preds["caco2_logPapp"],
            caco2_ci80=(
                calibrators["caco2"].interval_for(preds["caco2_logPapp"], ad_status, level=0.80)
                if "caco2" in calibrators
                else None
            ),
            caco2_ci95=(
                calibrators["caco2"].interval_for(preds["caco2_logPapp"], ad_status, level=0.95)
                if "caco2" in calibrators
                else None
            ),
            herg_risk_probability=preds["herg_risk_probability"],
            conformal_intervals_validated=has_conf,
        )
