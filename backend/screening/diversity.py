"""
Phase 9 — Large-Library Virtual Screening & Scaffold-Diverse Hit Expansion.

Screens the EGFR-OUTER_TRAIN-disjoint external library (Phase 2) using the
frozen EGFR model, enforces per-scaffold diversity quotas (max_per_scaffold),
and surfaces novel "scaffold-hopping" chemotypes (Tanimoto < 0.35 to Gefitinib).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.datasets.library_index import DiverseLibraryIndexer
from backend.ml.inference import BioactivityInferenceService
from backend.screening.service import DEFAULT_REFERENCE_SMILES


class DiverseHitCandidate(BaseModel):
    diverse_rank: int
    structure_hash: str
    standardized_smiles: str
    source_dataset: str
    bemis_murcko_scaffold: str
    predicted_pIC50: float
    estimated_ic50_nM: float
    ad_status: str
    tanimoto_to_gefitinib: float
    is_scaffold_hop: bool


class DiverseScreeningResult(BaseModel):
    n_library_screened: int
    n_shortlisted: int
    n_unique_scaffolds: int
    scaffold_hopping_hits_count: int
    internal_mean_pairwise_tanimoto: Optional[float] = None
    max_per_scaffold: int
    candidates: List[DiverseHitCandidate] = Field(default_factory=list)


class DiverseLibraryScreener:
    """Scaffold-diverse virtual screener over the disjoint external library."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._indexer = DiverseLibraryIndexer(workspace_root=self._root)
        self._inference = BioactivityInferenceService(workspace_root=self._root)
        self._fp_gen = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

    def screen_diverse_library(
        self,
        *,
        library_limit: int = 200,
        top_n: int = 20,
        max_per_scaffold: int = 1,
        scaffold_hop_threshold: float = 0.35,
    ) -> DiverseScreeningResult:
        _, entries = self._indexer.build_index(max_entries=library_limit)
        ref_bv = self._fp_gen.generate_bitvect(DEFAULT_REFERENCE_SMILES)

        scored: List[Dict[str, object]] = []
        for entry in entries:
            try:
                pred = self._inference.predict_smiles(entry.standardized_smiles, target_id="egfr")
                bv = self._fp_gen.generate_bitvect(entry.standardized_smiles)
                tan = float(DataStructs.TanimotoSimilarity(bv, ref_bv))
                mol = Chem.MolFromSmiles(entry.standardized_smiles)
                scaf = (
                    MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                    if mol is not None
                    else ""
                ) or f"EMPTY_SCAFFOLD:{entry.structure_hash[:12]}"
                scored.append(
                    {
                        "entry": entry,
                        "pred": pred,
                        "bv": bv,
                        "tan": tan,
                        "scaf": scaf,
                    }
                )
            except Exception:
                continue

        # Sort by predicted_pIC50 descending, then structure_hash
        scored.sort(key=lambda x: (-float(x["pred"].predicted_pIC50), str(x["entry"].structure_hash)))

        selected: List[DiverseHitCandidate] = []
        selected_bvs = []
        scaffold_counts: Dict[str, int] = {}

        for row in scored:
            scaf = str(row["scaf"])
            if scaffold_counts.get(scaf, 0) >= max_per_scaffold:
                continue
            scaffold_counts[scaf] = scaffold_counts.get(scaf, 0) + 1
            entry = row["entry"]
            pred = row["pred"]
            tan = float(row["tan"])
            selected.append(
                DiverseHitCandidate(
                    diverse_rank=len(selected) + 1,
                    structure_hash=entry.structure_hash,
                    standardized_smiles=entry.standardized_smiles,
                    source_dataset=entry.source_dataset,
                    bemis_murcko_scaffold=scaf,
                    predicted_pIC50=float(pred.predicted_pIC50),
                    estimated_ic50_nM=float(pred.estimated_ic50_nM),
                    ad_status=pred.ad_status,
                    tanimoto_to_gefitinib=tan,
                    is_scaffold_hop=(tan < scaffold_hop_threshold),
                )
            )
            selected_bvs.append(row["bv"])
            if len(selected) >= top_n:
                break

        mean_internal_tan: Optional[float] = None
        if len(selected_bvs) >= 2:
            sims = []
            for i in range(len(selected_bvs)):
                for j in range(i + 1, len(selected_bvs)):
                    sims.append(float(DataStructs.TanimotoSimilarity(selected_bvs[i], selected_bvs[j])))
            mean_internal_tan = float(np.mean(sims))

        return DiverseScreeningResult(
            n_library_screened=len(scored),
            n_shortlisted=len(selected),
            n_unique_scaffolds=len({c.bemis_murcko_scaffold for c in selected}),
            scaffold_hopping_hits_count=sum(1 for c in selected if c.is_scaffold_hop),
            internal_mean_pairwise_tanimoto=mean_internal_tan,
            max_per_scaffold=max_per_scaffold,
            candidates=selected,
        )
