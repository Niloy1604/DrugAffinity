"""
Kaggle TPU v5e-8 Training Script for Phase 1 Generative SMILES GRU Prior.

Trains a 1-layer SMILES GRU on OUTER_TRAIN EGFR compounds (zero outer_test leakage)
using PyTorch/XLA across Kaggle's 8 TPU v5e cores (with automatic CUDA/CPU fallback),
and exports both PyTorch (.pt) and pure-NumPy (.npz + vocab.json) weights for
zero-PyTorch local Windows laptop inference.

Usage on Kaggle TPU v5e-8:
    python kaggle/train_phase1_generative_tpu.py --epochs 25 --batch-size 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.generative.smiles_rnn import SmilesVocabulary  # noqa: E402
from backend.ml.device import detect_accelerator  # noqa: E402


class SmilesDataset(Dataset):
    def __init__(self, sequences: List[List[int]], pad_id: int, max_len: int = 128) -> None:
        self.pad_id = pad_id
        self.max_len = max_len
        self.data = []
        for seq in sequences:
            trimmed = seq[:max_len]
            padded = trimmed + [pad_id] * (max_len - len(trimmed))
            self.data.append(torch.tensor(padded, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


class TorchSmilesGRU(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_size: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        out, _ = self.gru(e)
        return self.fc(out)


def load_outer_train_smiles(repo_root: Path) -> List[str]:
    std_df = pd.read_csv(repo_root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv")
    split_path = repo_root / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
    if split_path.exists():
        split_data = json.loads(split_path.read_text(encoding="utf-8"))
        train_hashes = set(split_data.get("outer_train_structure_hashes", []))
        if train_hashes:
            std_df = std_df[std_df["structure_hash"].isin(train_hashes)]
    smiles = std_df["standardized_smiles"].dropna().astype(str).unique().tolist()
    return smiles


def export_numpy_weights(model: TorchSmilesGRU, out_npz: Path) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(
        out_npz,
        emb=state["emb.weight"],
        gru_weight_ih=state["gru.weight_ih_l0"],
        gru_weight_hh=state["gru.weight_hh_l0"],
        gru_bias_ih=state["gru.bias_ih_l0"],
        gru_bias_hh=state["gru.bias_hh_l0"],
        fc_weight=state["fc.weight"],
        fc_bias=state["fc.bias"],
    )


def _train_worker(index: int, args: argparse.Namespace) -> None:
    acc = detect_accelerator()
    is_tpu = acc.backend == "tpu_xla"

    if is_tpu:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
        import torch_xla.distributed.parallel_loader as pl  # type: ignore[import-not-found]

        device = xm.xla_device()
        is_master = xm.is_master_ordinal()
    else:
        device = torch.device("cuda" if acc.backend == "cuda" else "cpu")
        is_master = index == 0

    smiles_list = load_outer_train_smiles(REPO_ROOT)
    vocab = SmilesVocabulary.from_smiles_list(smiles_list)
    encoded = [vocab.encode(s, max_len=args.max_len) for s in smiles_list]
    dataset = SmilesDataset(encoded, pad_id=vocab.pad_id, max_len=args.max_len)

    if is_tpu and acc.world_size > 1:
        import torch_xla.runtime as xr  # type: ignore[import-not-found]

        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=xr.world_size(), rank=xr.global_ordinal(), shuffle=True
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True)
    else:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    torch.manual_seed(42)
    model = TorchSmilesGRU(len(vocab), emb_dim=128, hidden_size=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)

    final_loss = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        iter_loader = pl.MpDeviceLoader(loader, device) if is_tpu else loader

        for batch in iter_loader:
            if not is_tpu:
                batch = batch.to(device)
            x = batch[:, :-1]
            y = batch[:, 1:]
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
            loss.backward()
            if is_tpu:
                xm.optimizer_step(optimizer)
                xm.mark_step()
            else:
                optimizer.step()
            total_loss += float(loss.detach().cpu())
            steps += 1

        final_loss = total_loss / max(1, steps)
        if is_master and (epoch == 1 or epoch % 5 == 0 or epoch == args.epochs):
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={final_loss:.4f} backend={acc.backend}", flush=True)

    if is_master:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_cpu = model.to("cpu")
        torch.save(model_cpu.state_dict(), out_dir / "egfr_smiles_gru.pt")
        export_numpy_weights(model_cpu, out_dir / "egfr_smiles_gru.npz")
        vocab.save(out_dir / "egfr_smiles_vocab.json")
        summary = {
            "backend": acc.backend,
            "world_size": acc.world_size,
            "n_train_smiles": len(smiles_list),
            "vocab_size": len(vocab),
            "epochs": args.epochs,
            "final_loss": final_loss,
        }
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved Phase 1 generative weights to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 SMILES GRU on Kaggle TPU v5e-8.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "models" / "generative"))
    args = parser.parse_args()

    acc = detect_accelerator()
    print(f"Detected accelerator: {acc}", flush=True)
    if acc.backend == "tpu_xla" and acc.world_size > 1:
        import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]

        xmp.spawn(_train_worker, args=(args,), nprocs=acc.world_size, start_method="fork")
    else:
        _train_worker(0, args)


if __name__ == "__main__":
    main()
