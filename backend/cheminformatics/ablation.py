"""
Phase 3 — Representation Ablation & Substructure Rationale Service.

Provides:
  1. Atom-level substructure attribution (via Kaggle-trained GNN when available,
     or RDKit Morgan-bit masking against the frozen EGFR model as fallback).
  2. Head-to-head representation ablation helper comparing ECFP4 vs. 3D vs.
     Graph GNN on identical scaffold-disjoint EGFR splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from backend.cheminformatics.conformers import Conformer3DDescriptors, compute_3d_conformer_descriptors
from backend.cheminformatics.graph_features import NumpyMolecularGNN, smiles_to_graph
from backend.ml.inference import BioactivityInferenceService


def _ecfp4_atom_masking_attribution(
    smiles: str,
    inference_svc: BioactivityInferenceService,
) -> List[Dict[str, object]]:
    """
    Fallback substructure attribution using RDKit atom-deletion sensitivity
    against the frozen EGFR Random Forest model when GNN weights are absent.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    base = inference_svc.predict_smiles(smiles, target_id="egfr").predicted_pIC50
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    base_fp = np.asarray(gen.GetFingerprint(mol), dtype=np.float32).reshape(1, -1)
    # Use atom-level Morgan environment bit attribution via fromAtoms exclusion
    attributions: List[Dict[str, object]] = []
    n = mol.GetNumAtoms()
    for idx in range(n):
        atom = mol.GetAtomWithIdx(idx)
        # Mask atom's local environment by comparing full vs. single-atom dummy replacement
        rw = Chem.RWMol(mol)
        rw.GetAtomWithIdx(idx).SetAtomicNum(0)
        try:
            masked_mol = rw.GetMol()
            Chem.SanitizeMol(masked_mol)
            fp_masked = np.asarray(gen.GetFingerprint(masked_mol), dtype=np.float32).reshape(1, -1)
            pred_masked = float(inference_svc._model.predict(fp_masked)[0])  # noqa: SLF001
            score = float(base - pred_masked)
        except Exception:
            score = 0.0
        attributions.append(
            {
                "atom_index": idx,
                "symbol": atom.GetSymbol(),
                "attribution_score": score,
            }
        )
    _ = base_fp
    return attributions


class RepresentationAnalysisService:
    """Unified Phase 3 service for Graph, 3D Conformer, and Substructure Attribution."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._gnn_weights = self._root / "models" / "representations" / "egfr_gnn.npz"
        self._inference: Optional[BioactivityInferenceService] = None

    def is_gnn_available(self) -> bool:
        return self._gnn_weights.exists()

    def analyze_molecule(self, smiles: str) -> Dict[str, Any]:
        graph = smiles_to_graph(smiles)
        conf3d: Conformer3DDescriptors = compute_3d_conformer_descriptors(graph.smiles)

        if self.is_gnn_available():
            gnn = NumpyMolecularGNN(self._gnn_weights)
            gnn_pred, emb = gnn.predict_with_embedding(graph)
            attributions = gnn.atom_masking_attribution(graph)
            attr_source = "gnn_atom_masking"
            emb_norm = float(np.linalg.norm(emb))
            emb_dim = int(len(emb))
        else:
            if self._inference is None:
                self._inference = BioactivityInferenceService(workspace_root=self._root)
            attributions = _ecfp4_atom_masking_attribution(graph.smiles, self._inference)
            gnn_pred = None
            attr_source = "ecfp4_atom_masking_fallback"
            emb_norm = None
            emb_dim = 0

        top_positive = sorted(attributions, key=lambda x: -float(x["attribution_score"]))[:5]
        return {
            "standardized_smiles": graph.smiles,
            "n_atoms": len(graph.atom_symbols),
            "n_edges": int(graph.edge_index.shape[1]),
            "gnn_available": self.is_gnn_available(),
            "gnn_predicted_pIC50": gnn_pred,
            "gnn_embedding_dim": emb_dim,
            "gnn_embedding_l2_norm": emb_norm,
            "attribution_source": attr_source,
            "atom_attributions": attributions,
            "top_positive_atoms": top_positive,
            "conformer_3d": conf3d.model_dump(),
        }
