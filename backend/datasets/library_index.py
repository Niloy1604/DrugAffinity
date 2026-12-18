"""
Phase 2 — Disjoint External Diverse Screening Library Indexer.

Indexes unique standardized structures from data/external/processed/standardized/
and filters out any structure overlapping EGFR OUTER_TRAIN, providing a clean,
leakage-free diverse candidate pool for virtual screening (Phase 9).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
from pydantic import BaseModel


class IndexedLibraryEntry(BaseModel):
    structure_hash: str
    standardized_smiles: str
    source_dataset: str


class DiverseLibrarySummary(BaseModel):
    total_unique_external_structures: int
    overlap_with_egfr_outer_train: int
    disjoint_screening_ready_structures: int
    source_dataset_counts: Dict[str, int]


class DiverseLibraryIndexer:
    """Builds a deduplicated, EGFR-OUTER_TRAIN-disjoint screening library from local external data."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()

    def _load_egfr_outer_train_hashes(self) -> Set[str]:
        split_path = self._root / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
        if not split_path.exists():
            return set()
        data = json.loads(split_path.read_text(encoding="utf-8"))
        return set(data.get("outer_train_structure_hashes", []))

    def build_index(self, *, max_entries: Optional[int] = None) -> tuple[DiverseLibrarySummary, List[IndexedLibraryEntry]]:
        std_dir = self._root / "data" / "external" / "processed" / "standardized"
        train_hashes = self._load_egfr_outer_train_hashes()

        seen: Dict[str, IndexedLibraryEntry] = {}
        overlap_hashes: Set[str] = set()
        source_counts: Dict[str, int] = {}

        for csv_path in sorted(std_dir.glob("*_standardized.csv")):
            ds_name = csv_path.stem.replace("_standardized", "")
            df = pd.read_csv(csv_path, usecols=["structure_hash", "standardized_smiles"]).dropna()
            for sh, smi in zip(df["structure_hash"].astype(str), df["standardized_smiles"].astype(str)):
                if sh in train_hashes:
                    overlap_hashes.add(sh)
                    continue
                if sh not in seen:
                    seen[sh] = IndexedLibraryEntry(
                        structure_hash=sh,
                        standardized_smiles=smi,
                        source_dataset=ds_name,
                    )
                    source_counts[ds_name] = source_counts.get(ds_name, 0) + 1

        entries = list(seen.values())
        if max_entries is not None:
            entries = entries[:max_entries]

        summary = DiverseLibrarySummary(
            total_unique_external_structures=len(seen) + len(overlap_hashes),
            overlap_with_egfr_outer_train=len(overlap_hashes),
            disjoint_screening_ready_structures=len(seen),
            source_dataset_counts=source_counts,
        )
        return summary, entries
