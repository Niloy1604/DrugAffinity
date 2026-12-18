"""
Phase 3 — Learnable Molecular Graph Featurizer, Pure-NumPy GNN Inference,
and Atom-Level Substructure Attribution.

Constructs deterministic atom/bond graphs compatible with both Kaggle PyTorch
GNN training (kaggle/train_phase3_gnn_tpu.py) and zero-PyTorch local NumPy
inference (models/representations/egfr_gnn.npz).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem

ATOM_TYPES = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "OTHER")
HYBRIDIZATIONS = (
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
)
NODE_FEATURE_DIM = 18  # 10 atom + 3 hyb + 5 scalar (degree, charge, aromatic, h_count, in_ring)


@dataclass(frozen=True)
class MolecularGraphData:
    """Deterministic molecular graph representation."""

    smiles: str
    atom_symbols: List[str]
    node_features: np.ndarray  # (N, 18) float32
    adj_norm: np.ndarray       # (N, N) float32 D^-0.5 (A + I) D^-0.5
    edge_index: np.ndarray     # (2, E) int64


def _atom_features(atom: Chem.Atom) -> np.ndarray:
    vec = np.zeros(NODE_FEATURE_DIM, dtype=np.float32)
    sym = atom.GetSymbol()
    idx = ATOM_TYPES.index(sym) if sym in ATOM_TYPES[:-1] else len(ATOM_TYPES) - 1
    vec[idx] = 1.0

    hyb = atom.GetHybridization()
    if hyb in HYBRIDIZATIONS:
        vec[10 + HYBRIDIZATIONS.index(hyb)] = 1.0

    vec[13] = float(atom.GetDegree()) / 4.0
    vec[14] = float(atom.GetFormalCharge())
    vec[15] = 1.0 if atom.GetIsAromatic() else 0.0
    vec[16] = float(atom.GetTotalNumHs()) / 4.0
    vec[17] = 1.0 if atom.IsInRing() else 0.0
    return vec


def smiles_to_graph(smiles: str) -> MolecularGraphData:
    """Convert SMILES to deterministic node features, normalized adjacency, and edge_index."""
    if not smiles or not isinstance(smiles, str):
        raise ValueError("SMILES must be a non-empty string.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: '{smiles}'")

    n = mol.GetNumAtoms()
    feats = np.vstack([_atom_features(mol.GetAtomWithIdx(i)) for i in range(n)]).astype(np.float32)
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(n)]

    adj = np.eye(n, dtype=np.float32)
    edges_u: List[int] = []
    edges_v: List[int] = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        adj[u, v] = 1.0
        adj[v, u] = 1.0
        edges_u.extend([u, v])
        edges_v.extend([v, u])

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.power(deg, -0.5, where=(deg > 0))
    adj_norm = (d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]).astype(np.float32)
    edge_index = (
        np.asarray([edges_u, edges_v], dtype=np.int64)
        if edges_u
        else np.zeros((2, 0), dtype=np.int64)
    )

    return MolecularGraphData(
        smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
        atom_symbols=symbols,
        node_features=feats,
        adj_norm=adj_norm,
        edge_index=edge_index,
    )


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


class NumpyMolecularGNN:
    """
    Pure-NumPy 2-layer GCN + mean-pooling predictor compatible with
    kaggle/train_phase3_gnn_tpu.py exported weights (.npz).
    """

    def __init__(self, weights_path: Path) -> None:
        npz = np.load(weights_path)
        self.w1 = npz["w1"]       # (18, H)
        self.b1 = npz["b1"]       # (H,)
        self.w2 = npz["w2"]       # (H, H)
        self.b2 = npz["b2"]       # (H,)
        self.head_w = npz["head_w"]  # (H, 1)
        self.head_b = npz["head_b"]  # (1,)

    def predict_with_embedding(self, graph: MolecularGraphData) -> Tuple[float, np.ndarray]:
        h1 = _relu(graph.adj_norm @ (graph.node_features @ self.w1 + self.b1))
        h2 = _relu(graph.adj_norm @ (h1 @ self.w2 + self.b2))
        emb = np.mean(h2, axis=0)
        pred = float((emb @ self.head_w + self.head_b)[0])
        return pred, emb

    def atom_masking_attribution(self, graph: MolecularGraphData) -> List[Dict[str, object]]:
        """
        Compute atom-level substructure importance via feature masking:
          importance_i = pred(full) - pred(atom_i_zeroed)
        Positive values indicate substructures increasing predicted potency.
        """
        base_pred, _ = self.predict_with_embedding(graph)
        n = len(graph.atom_symbols)
        attributions: List[Dict[str, object]] = []
        for idx in range(n):
            masked_x = graph.node_features.copy()
            masked_x[idx, :] = 0.0
            masked_graph = MolecularGraphData(
                smiles=graph.smiles,
                atom_symbols=graph.atom_symbols,
                node_features=masked_x,
                adj_norm=graph.adj_norm,
                edge_index=graph.edge_index,
            )
            masked_pred, _ = self.predict_with_embedding(masked_graph)
            attributions.append(
                {
                    "atom_index": idx,
                    "symbol": graph.atom_symbols[idx],
                    "attribution_score": float(base_pred - masked_pred),
                }
            )
        return attributions
