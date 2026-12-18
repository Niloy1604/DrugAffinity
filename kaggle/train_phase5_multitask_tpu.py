"""
Kaggle GPU / TPU v5e-8 Training Script for Phase 5 Multi-Task Model &
AD-Stratified Split-Conformal Prediction Intervals.

Jointly trains on EGFR (OUTER_TRAIN), AqSolDB (train), Caco-2 (train), and
hERG (train) with zero test leakage, fits Mondrian split-conformal quantiles on
independent calibration splits, and evaluates held-out test accuracy & coverage.

Usage on Kaggle:
    !pip install -q rdkit
    !python kaggle/train_phase5_multitask_tpu.py --epochs 30 --batch-size 128 --output-dir /kaggle/working/multitask
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.assessment.external_loader import ExternalDatasetLoader  # noqa: E402
from backend.assessment.trainer import split_three_way_scaffold_disjoint  # noqa: E402
from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator  # noqa: E402
from backend.ml.conformal import (  # noqa: E402
    evaluate_conformal_coverage,
    fit_ad_stratified_conformal,
    save_conformal_bundle,
)
from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES  # noqa: E402
from backend.ml.device import detect_accelerator  # noqa: E402
from backend.ml.inference import BioactivityInferenceService  # noqa: E402


class TorchMultiTaskModel(nn.Module):
    def __init__(self, in_dim: int = 2048) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, 512)
        self.lin2 = nn.Linear(512, 256)
        self.head_egfr = nn.Linear(256, 1)
        self.head_aq = nn.Linear(256, 1)
        self.head_caco = nn.Linear(256, 1)
        self.head_herg = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = torch.relu(self.lin1(x))
        h2 = torch.relu(self.lin2(h1))
        return (
            self.head_egfr(h2).squeeze(-1),
            self.head_aq(h2).squeeze(-1),
            self.head_caco(h2).squeeze(-1),
            self.head_herg(h2).squeeze(-1),
        )


def export_numpy_multitask(model: TorchMultiTaskModel, out_npz: Path) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    st = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(
        out_npz,
        w1=st["lin1.weight"].T,
        b1=st["lin1.bias"],
        w2=st["lin2.weight"].T,
        b2=st["lin2.bias"],
        head_egfr_w=st["head_egfr.weight"].T,
        head_egfr_b=st["head_egfr.bias"],
        head_aq_w=st["head_aq.weight"].T,
        head_aq_b=st["head_aq.bias"],
        head_caco_w=st["head_caco.weight"].T,
        head_caco_b=st["head_caco.bias"],
        head_herg_w=st["head_herg.weight"].T,
        head_herg_b=st["head_herg.bias"],
    )


def _featurize(smiles_list: List[str], fp_gen: MorganFingerprintGenerator) -> np.ndarray:
    return np.vstack(
        [np.asarray(fp_gen.generate_bitvect(s), dtype=np.float32) for s in smiles_list]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 5 Multi-Task Model on Kaggle GPU/TPU.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "models" / "multitask"))
    args = parser.parse_args()

    acc = detect_accelerator()
    is_tpu = acc.backend == "tpu_xla"
    if is_tpu:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        device = xm.xla_device()
    else:
        device = torch.device("cuda" if acc.backend == "cuda" else "cpu")
    print(f"Accelerator: {acc.backend} ({device})", flush=True)

    fp_gen = MorganFingerprintGenerator(
        config=FingerprintConfig(
            radius=2,
            n_bits=2048,
            include_chirality=True,
            use_bond_types=True,
            include_ring_membership=True,
        )
    )
    egfr_inf = BioactivityInferenceService(workspace_root=REPO_ROOT)

    # 1. EGFR data (split OUTER_TRAIN into 80% train / 20% cal; OUTER_TEST untouched)
    std_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv")
    ot_df = pd.read_csv(REPO_ROOT / "data" / "predictions" / "egfr" / "outer_test_predictions.csv")
    test_hashes = set(ot_df["structure_hash"].astype(str))
    std_df = std_df.dropna(subset=["standardized_smiles", "structure_hash", "pIC50"])
    std_df = std_df[~std_df["structure_hash"].isin(set(EXCLUDED_STRUCTURE_HASHES))]
    agg = std_df.groupby("structure_hash", as_index=False).agg(
        {"standardized_smiles": "first", "pIC50": "mean"}
    )
    egfr_tr_all = agg[~agg["structure_hash"].isin(test_hashes)].reset_index(drop=True)
    egfr_te = agg[agg["structure_hash"].isin(test_hashes)].reset_index(drop=True)

    rng = np.random.default_rng(42)
    perm_e = rng.permutation(len(egfr_tr_all))
    n_cal_e = int(0.2 * len(egfr_tr_all))
    egfr_cal = egfr_tr_all.iloc[perm_e[:n_cal_e]].reset_index(drop=True)
    egfr_tr = egfr_tr_all.iloc[perm_e[n_cal_e:]].reset_index(drop=True)

    # 2. External endpoints (AqSolDB, Caco2, hERG)
    loader = ExternalDatasetLoader(workspace_root=REPO_ROOT)
    ext_splits: Dict[str, dict] = {}
    for ep_id, task_type in [
        ("AqSolDB_aqueous_solubility", "regression"),
        ("Caco2_permeability", "regression"),
        ("hERG_channel_blockade", "binary"),
    ]:
        audit = loader.audit_endpoint(ep_id)
        obs = list(audit.observations)
        tr_i, ca_i, te_i, _, _ = split_three_way_scaffold_disjoint(obs, task_type=task_type)  # type: ignore[arg-type]
        ext_splits[ep_id] = {
            "tr_smi": [obs[i].standardized_smiles for i in tr_i],
            "tr_y": np.asarray([float(obs[i].target_value) for i in tr_i], dtype=np.float32),
            "ca_smi": [obs[i].standardized_smiles for i in ca_i],
            "ca_y": np.asarray([float(obs[i].target_value) for i in ca_i], dtype=np.float32),
            "te_smi": [obs[i].standardized_smiles for i in te_i],
            "te_y": np.asarray([float(obs[i].target_value) for i in te_i], dtype=np.float32),
        }

    # Build unified training pool with task masks (task_id: 0=egfr, 1=aq, 2=caco, 3=herg)
    X_parts = [
        _featurize(egfr_tr["standardized_smiles"].tolist(), fp_gen),
        _featurize(ext_splits["AqSolDB_aqueous_solubility"]["tr_smi"], fp_gen),
        _featurize(ext_splits["Caco2_permeability"]["tr_smi"], fp_gen),
        _featurize(ext_splits["hERG_channel_blockade"]["tr_smi"], fp_gen),
    ]
    Y_parts = [
        egfr_tr["pIC50"].to_numpy(dtype=np.float32),
        ext_splits["AqSolDB_aqueous_solubility"]["tr_y"],
        ext_splits["Caco2_permeability"]["tr_y"],
        ext_splits["hERG_channel_blockade"]["tr_y"],
    ]
    T_parts = [
        np.full(len(Y_parts[0]), 0, dtype=np.int64),
        np.full(len(Y_parts[1]), 1, dtype=np.int64),
        np.full(len(Y_parts[2]), 2, dtype=np.int64),
        np.full(len(Y_parts[3]), 3, dtype=np.int64),
    ]
    X_all = np.vstack(X_parts)
    Y_all = np.concatenate(Y_parts)
    T_all = np.concatenate(T_parts)
    print(f"Combined multi-task train samples: {len(X_all)}", flush=True)

    torch.manual_seed(42)
    model = TorchMultiTaskModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    mse = nn.MSELoss(reduction="none")
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(X_all))
        tot_loss = 0.0
        steps = 0
        for s in range(0, len(X_all), args.batch_size):
            idx = perm[s : s + args.batch_size]
            xb = torch.from_numpy(X_all[idx]).to(device)
            yb = torch.from_numpy(Y_all[idx]).to(device)
            tb = torch.from_numpy(T_all[idx]).to(device)

            optimizer.zero_grad()
            p0, p1, p2, p3 = model(xb)
            l0 = mse(p0, yb) * (tb == 0).float()
            l1 = mse(p1, yb) * (tb == 1).float()
            l2 = mse(p2, yb) * (tb == 2).float()
            l3 = bce(p3, yb) * (tb == 3).float()
            loss = (l0.sum() + l1.sum() + l2.sum() + l3.sum()) / max(1, len(idx))
            loss.backward()
            if is_tpu:
                xm.optimizer_step(optimizer)
                xm.mark_step()
            else:
                optimizer.step()
            tot_loss += float(loss.detach().cpu())
            steps += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"[Epoch {epoch:02d}/{args.epochs}] multitask_loss={tot_loss/max(1,steps):.4f}", flush=True)

    model.eval()

    def _predict_batch(smiles_list: List[str], head_idx: int) -> Tuple[np.ndarray, List[str]]:
        X_fp = _featurize(smiles_list, fp_gen)
        with torch.no_grad():
            outs = model(torch.from_numpy(X_fp).to(device))
            arr = outs[head_idx].cpu().numpy()
        ads = [egfr_inf.predict_smiles(s, target_id="egfr").ad_status for s in smiles_list]
        return arr, ads

    # Fit AD-stratified Mondrian split-conformal intervals on calibration splits & evaluate held-out test
    calibrators = {}
    coverage_report = {}
    metrics_report = {}

    for key, head_i, cal_smi, cal_y, te_smi, te_y in [
        (
            "egfr",
            0,
            egfr_cal["standardized_smiles"].tolist(),
            egfr_cal["pIC50"].to_numpy(dtype=np.float64),
            egfr_te["standardized_smiles"].tolist(),
            egfr_te["pIC50"].to_numpy(dtype=np.float64),
        ),
        (
            "aqsoldb",
            1,
            ext_splits["AqSolDB_aqueous_solubility"]["ca_smi"],
            ext_splits["AqSolDB_aqueous_solubility"]["ca_y"],
            ext_splits["AqSolDB_aqueous_solubility"]["te_smi"],
            ext_splits["AqSolDB_aqueous_solubility"]["te_y"],
        ),
        (
            "caco2",
            2,
            ext_splits["Caco2_permeability"]["ca_smi"],
            ext_splits["Caco2_permeability"]["ca_y"],
            ext_splits["Caco2_permeability"]["te_smi"],
            ext_splits["Caco2_permeability"]["te_y"],
        ),
    ]:
        p_cal, ad_cal = _predict_batch(cal_smi, head_i)
        p_te, ad_te = _predict_batch(te_smi, head_i)
        cal = fit_ad_stratified_conformal(
            endpoint_id=key, y_cal=cal_y, y_pred_cal=p_cal, ad_cal=ad_cal
        )
        calibrators[key] = cal
        coverage_report[key] = evaluate_conformal_coverage(
            cal, y_test=te_y, y_pred_test=p_te, ad_test=ad_te
        )
        metrics_report[key] = {
            "held_out_mae": float(np.mean(np.abs(te_y - p_te))),
            "held_out_spearman_rho": float(spearmanr(te_y, p_te).statistic),
        }

    # hERG binary held-out evaluation
    p_herg_logits, _ = _predict_batch(ext_splits["hERG_channel_blockade"]["te_smi"], 3)
    p_herg = 1.0 / (1.0 + np.exp(-np.clip(p_herg_logits, -30.0, 30.0)))
    metrics_report["herg"] = {
        "held_out_roc_auc": float(roc_auc_score(ext_splits["hERG_channel_blockade"]["te_y"], p_herg))
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu")
    torch.save(model_cpu.state_dict(), out_dir / "egfr_admet_multitask.pt")
    export_numpy_multitask(model_cpu, out_dir / "egfr_admet_multitask.npz")
    save_conformal_bundle(calibrators, out_dir / "conformal_quantiles.json")

    bench = {
        "backend": acc.backend,
        "epochs": args.epochs,
        "metrics": metrics_report,
        "conformal_held_out_coverage": coverage_report,
    }
    (out_dir / "multitask_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("Benchmark:", json.dumps(bench, indent=2), flush=True)


if __name__ == "__main__":
    main()
