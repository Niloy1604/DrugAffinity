"""
Phase 8 — RDKit Synthetic Accessibility (SA_Score) & Synthesizability Tiering.
"""

from __future__ import annotations

import os
import sys
from typing import Literal

from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem import RDConfig, rdMolDescriptors


class SyntheticAccessibilityResult(BaseModel):
    smiles: str
    sa_score: float  # 1.0 (easy) to 10.0 (hard)
    synthesizability_tier: Literal["EASY", "MODERATE", "HARD"]
    method: Literal["RDKIT_SASCORER", "COMPLEXITY_HEURISTIC_FALLBACK"]


def compute_sa_score(smiles: str) -> SyntheticAccessibilityResult:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: '{smiles}'")
    can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)

    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(sa_dir):
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        try:
            import sascorer  # type: ignore[import-not-found]

            score = float(sascorer.calculateScore(mol))
            method: Literal["RDKIT_SASCORER", "COMPLEXITY_HEURISTIC_FALLBACK"] = "RDKIT_SASCORER"
        except Exception:
            score, method = _heuristic_sa(mol), "COMPLEXITY_HEURISTIC_FALLBACK"
    else:
        score, method = _heuristic_sa(mol), "COMPLEXITY_HEURISTIC_FALLBACK"

    score = float(min(10.0, max(1.0, score)))
    if score <= 3.5:
        tier: Literal["EASY", "MODERATE", "HARD"] = "EASY"
    elif score <= 6.0:
        tier = "MODERATE"
    else:
        tier = "HARD"

    return SyntheticAccessibilityResult(
        smiles=can_smi,
        sa_score=score,
        synthesizability_tier=tier,
        method=method,
    )


def _heuristic_sa(mol: Chem.Mol) -> float:
    n_atoms = mol.GetNumHeavyAtoms()
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    raw = 1.5 + 0.04 * n_atoms + 0.25 * n_rings + 0.6 * n_chiral + 0.8 * (n_spiro + n_bridge)
    return float(min(10.0, max(1.0, raw)))
