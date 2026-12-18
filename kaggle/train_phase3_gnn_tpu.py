"""
Kaggle TPU v5e-8 / GPU Training Script for Phase 3 Molecular GNN (GCN).

Trains a 2-layer GCN + mean-pooling pIC50 regressor strictly on OUTER_TRAIN
EGFR compounds (zero outer_test leakage), evaluates on OUTER_TEST, and exports
both PyTorch (.pt) and pure-NumPy (.npz) weights for zero-PyTorch local inference.

Usage on Kaggle:
    !pip install -q rdkit
    !python kaggle/train_phase3_gnn_tpu.py --epochs 40 --batch-size 64 --output-dir /kaggle/working/representations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cheminformatics.graph_features import NODE_FEATURE_DIM, smiles_to_graph  # noqa: E402
from backend.ml.device import detect_accelerator  # noqa: E402


class TorchMolecularGNN(nn.Module):
    """2-layer GCN with mean pooling, directly exportable to NumpyMolecularGNN."""

    def __init__(self, in_dim: int = NODE_FEATURE_DIM, hidden_dim: int = 128) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, F), adj: (B, N, N), mask: (B, N, 1)
        h1 = torch.relu(torch.bmm(adj, self.lin1(x))) * mask
        h2 = torch.relu(torch.bmm(adj, self.lin2(h1))) * mask
        counts = torch.clamp(mask.sum(dim=1), min=1.0)
        emb = h2.sum(dim=1) / counts
        return self.head(emb).squeeze(-1)


def _load_split_graphs(repo_root: Path) -> Tuple[List[tuple], List[tuple]]:
    std_df = pd.read_csv(repo_root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv")
    raw_df = pd.read_csv(repo_root / "data" / "raw" / "egfr" / "EGFR_compounds.csv")
    if "pIC50" not in std_df.columns and "pIC50" in raw_df.columns:
        std_df = std_df.merge(
            raw_df[["molecule_chembl_id", "pIC50"]].drop_duplicates(),
            on="molecule_chembl_id",
            how="left",
        )
    std_df = std_df.dropna(subset=["standardized_smiles", "structure_hash", "pIC50"])

    # Aggregate to unique structure_hash (matching Phase 4.4)
    agg = (
        std_df.groupby("structure_hash", as_index=False)
        .agg({"standardized_smiles": "first", "pIC50": "mean"})
    )

    split_path = repo_root / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    train_hashes = set(split_data.get("outer_train_structure_hashes", []))
    test_hashes = set(split_data.get("outer_test_structure_hashes", []))

    train_items: List[tuple] = []
    test_items: List[tuple] = []
    for sh, smi, y in zip(agg["structure_hash"], agg["standardized_smiles"], agg["pIC50"]):
        try:
            g = smiles_to_graph(str(smi))
        except Exception:
            continue
        item = (g.node_features, g.adj_norm, float(y))
        if sh in train_hashes:
            train_items.append(item)
        elif sh in test_hashes:
            test_items.append(item)
    return train_items, test_items


def _collate_graphs(batch: List[tuple], max_nodes: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    x_pad = np.zeros((bsz, max_nodes, NODE_FEATURE_DIM), dtype=np.float32)
    a_pad = np.zeros((bsz, max_nodes, max_nodes), dtype=np.float32)
    m_pad = np.zeros((bsz, max_nodes, 1), dtype=np.float32)
    y_arr = np.zeros(bsz, dtype=np.float32)

    for i, (nf, adj, y) in enumerate(batch):
        n = min(nf.shape[0], max_nodes)
        x_pad[i, :n, :] = nf[:n, :]
        a_pad[i, :n, :n] = adj[:n, :n]
        m_pad[i, :n, 0] = 1.0
        y_arr[i] = y

    return (
        torch.from_numpy(x_pad),
        torch.from_numpy(a_pad),
        torch.from_numpy(m_pad),
        torch.from_numpy(y_arr),
    )


def export_numpy_gnn(model: TorchMolecularGNN, out_npz: Path) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(
        out_npz,
        w1=state["lin1.weight"].T,
        b1=state["lin1.bias"],
        w2=state["lin2.weight"].T,
        b2=state["lin2.bias"],
        head_w=state["head.weight"].T,
        head_b=state["head.bias"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 3 Molecular GNN on Kaggle GPU/TPU.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "models" / "representations"))
    args = parser.parse_args()

    acc = detect_accelerator()
    is_tpu = acc.backend == "tpu_xla"
    if is_tpu:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        device = xm.xla_device()
    else:
        device = torch.device("cuda" if acc.backend == "cuda" else "cpu")

    print(f"Accelerator: {acc.backend} ({device})", flush=True)
    train_items, test_items = _load_split_graphs(REPO_ROOT)
    max_nodes = max(
        max(x[0].shape[0] for x in train_items),
        max(x[0].shape[0] for x in test_items),
    )
    print(f"Loaded OUTER_TRAIN={len(train_items)} | OUTER_TEST={len(test_items)} | max_nodes={max_nodes}", flush=True)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = TorchMolecularGNN(in_dim=NODE_FEATURE_DIM, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(train_items))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(train_items), args.batch_size):
            batch_idx = perm[start : start + args.batch_size]
            xb, ab, mb, yb = _collate_graphs([train_items[i] for i in batch_idx], max_nodes)
            xb, ab, mb, yb = xb.to(device), ab.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb, ab, mb)
            loss = criterion(preds, yb)
            loss.backward()
            if is_tpu:
                xm.optimizer_step(optimizer)
                xm.mark_step()
            else:
                optimizer.step()
            total_loss += float(loss.detach().cpu())
            steps += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"[Epoch {epoch:02d}/{args.epochs}] train_mse={total_loss/max(1,steps):.4f}", flush=True)

    # Evaluate on untouched OUTER_TEST
    model.eval()
    preds_all: List[float] = []
    y_all: List[float] = []
    with torch.no_grad():
        for start in range(0, len(test_items), args.batch_size):
            sub = test_items[start : start + args.batch_size]
            xb, ab, mb, yb = _collate_graphs(sub, max_nodes)
            p = model(xb.to(device), ab.to(device), mb.to(device)).cpu().numpy().tolist()
            preds_all.extend(p)
            y_all.extend(yb.numpy().tolist())

    yt = np.asarray(y_all, dtype=np.float64)
    yp = np.asarray(preds_all, dtype=np.float64)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    rho = float(spearmanr(yt, yp).statistic)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu")
    torch.save(model_cpu.state_dict(), out_dir / "egfr_gnn.pt")
    export_numpy_gnn(model_cpu, out_dir / "egfr_gnn.npz")
    summary = {
        "backend": acc.backend,
        "n_train": len(train_items),
        "n_outer_test": len(test_items),
        "epochs": args.epochs,
        "outer_test_mae": mae,
        "outer_test_rmse": rmse,
        "outer_test_spearman_rho": rho,
        "ecfp4_rf_baseline_mae_unweighted": 0.6809,
        "ecfp4_rf_baseline_spearman_rho": 0.6972,
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"OUTER_TEST GNN: MAE={mae:.4f} | RMSE={rmse:.4f} | Spearman={rho:.4f}", flush=True)
    print(f"Saved Phase 3 GNN artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
