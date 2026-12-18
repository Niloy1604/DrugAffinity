"""
RDKit Scaffold-Constrained & Evolutionary Molecular Generator (Phase 1).

Provides deterministic local generation (atom/substituent mutations and
bioisosteric edits) that works offline on CPU without PyTorch, and complements
the Kaggle-TPU-trained neural SMILES GRU sampler.
"""

from __future__ import annotations

from typing import List, Optional, Sequence
import random

from rdkit import Chem
from rdkit.Chem import AllChem

DEFAULT_EGFR_SEED_SMILES: List[str] = [
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1",
    "Nc1ncnc2c1cc(Br)cc2",
    "COc1ccc(Nc2ncnc3ccccc23)cc1",
]

DEFAULT_SUBSTITUENTS: List[str] = [
    "F",
    "Cl",
    "C",
    "OC",
    "C(F)(F)F",
    "N",
    "C#N",
    "O",
    "CC",
]


class RdkitEvolutionaryGenerator:
    """Deterministic RDKit chemical mutator for de novo / scaffold-constrained exploration."""

    def generate(
        self,
        *,
        n_candidates: int = 32,
        seed_smiles: Optional[Sequence[str]] = None,
        scaffold_smiles: Optional[str] = None,
        seed: int = 42,
    ) -> List[str]:
        rng = random.Random(seed)
        seeds = list(seed_smiles) if seed_smiles else []
        if scaffold_smiles:
            seeds.insert(0, scaffold_smiles)
        if not seeds:
            seeds = list(DEFAULT_EGFR_SEED_SMILES)

        valid_mols: List[Chem.Mol] = []
        for smi in seeds:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                valid_mols.append(mol)

        if not valid_mols:
            return []

        generated: List[str] = []
        seen: set[str] = set()
        attempts = 0
        max_attempts = max(200, n_candidates * 25)

        while len(generated) < n_candidates and attempts < max_attempts:
            attempts += 1
            base_mol = rng.choice(valid_mols)
            rw = Chem.RWMol(base_mol)

            # Find aromatic or terminal carbons with available implicit H
            attach_sites = [
                a.GetIdx()
                for a in rw.GetAtoms()
                if a.GetAtomicNum() == 6 and a.GetTotalNumHs() > 0
            ]
            if not attach_sites:
                continue

            site = rng.choice(attach_sites)
            sub_smi = rng.choice(DEFAULT_SUBSTITUENTS)
            sub_mol = Chem.MolFromSmiles(sub_smi)
            if sub_mol is None:
                continue

            combo = Chem.CombineMols(rw.GetMol(), sub_mol)
            ed = Chem.RWMol(combo)
            ed.AddBond(site, rw.GetNumAtoms(), Chem.BondType.SINGLE)
            try:
                cand_mol = ed.GetMol()
                Chem.SanitizeMol(cand_mol)
                can_smi = Chem.MolToSmiles(cand_mol, isomericSmiles=True)
                if can_smi not in seen:
                    seen.add(can_smi)
                    generated.append(can_smi)
            except Exception:
                continue

        return generated
