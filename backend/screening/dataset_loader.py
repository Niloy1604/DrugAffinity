"""
Read-Only EGFR T001 Dataset & Partition Provenance Loader (Plan 6.2 v2.2.2).

Reconciles all 5,568 raw T001 records, 5,563 primary ML records, 5 excluded
records (NEITHER), and all 5,531 unique standardized structures across
OUTER_TRAIN, OUTER_TEST, and NEITHER without modifying any frozen files.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd

from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES, ZINC_DICATION_HASH
from backend.screening.models import CohortType, ExperimentalAssayRecord


class EgfrDatasetLoader:
    """Read-only provenance loader for the frozen EGFR T001 dataset and split."""

    def __init__(self, workspace_root: Optional[Path] = None) -> None:
        root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._raw_csv = root / "data" / "raw" / "egfr" / "EGFR_compounds.csv"
        self._std_csv = root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv"
        self._rmap_csv = root / "data" / "fingerprints" / "egfr" / "EGFR_compounds_record_map.csv"
        self._split_json = root / "data" / "ml" / "egfr" / "scaffold_split_indices.json"

        self._loaded = False
        self._records_by_row: List[Tuple[str, ExperimentalAssayRecord]] = []
        self._records_by_hash: Dict[str, List[ExperimentalAssayRecord]] = {}
        self._std_smiles_by_hash: Dict[str, str] = {}
        self._cohorts_by_hash: Dict[str, Set[CohortType]] = {}
        self._train_hashes: Set[str] = set()
        self._test_hashes: Set[str] = set()
        self._neither_hashes: Set[str] = set()
        self._all_historical_hashes: Set[str] = set()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        raw_df = pd.read_csv(self._raw_csv)
        std_df = pd.read_csv(self._std_csv)
        rmap_df = pd.read_csv(self._rmap_csv)
        split = json.loads(self._split_json.read_text(encoding="utf-8"))

        if not (len(raw_df) == len(std_df) == len(rmap_df) == 5568):
            raise RuntimeError(
                f"Expected 5,568 reconciled EGFR records, got raw={len(raw_df)}, "
                f"std={len(std_df)}, rmap={len(rmap_df)}."
            )

        train_set = set(split["train_indices"])
        test_set = set(split["test_indices"])

        primary_pos = 0
        for row_idx in range(len(std_df)):
            std_row = std_df.iloc[row_idx]
            raw_row = raw_df.iloc[row_idx]
            rmap_row = rmap_df.iloc[row_idx]
            sh = str(std_row["structure_hash"])

            exclusion_reason: Optional[str] = None
            if sh in EXCLUDED_STRUCTURE_HASHES:
                cohort: CohortType = "NEITHER"
                if sh == ZINC_DICATION_HASH:
                    exclusion_reason = "Excluded inorganic zinc dication singleton ([Zn+2])."
                else:
                    exclusion_reason = "Excluded discordant duplicate structure with >1.0 log-unit pIC50 spread."
                self._neither_hashes.add(sh)
            else:
                if primary_pos in train_set:
                    cohort = "OUTER_TRAIN"
                    self._train_hashes.add(sh)
                elif primary_pos in test_set:
                    cohort = "OUTER_TEST"
                    self._test_hashes.add(sh)
                else:  # pragma: no cover
                    raise RuntimeError(f"Primary record {primary_pos} missing from scaffold split.")
                primary_pos += 1

            raw_id = None if pd.isna(raw_row["molecule_chembl_id"]) else str(raw_row["molecule_chembl_id"])
            rec_uid = None if pd.isna(rmap_row.get("record_uid")) else str(rmap_row["record_uid"])
            orig_val = None if pd.isna(raw_row["IC50"]) else float(raw_row["IC50"])
            orig_units = None if pd.isna(raw_row["units"]) else str(raw_row["units"])
            exp_pic50 = None if pd.isna(raw_row["pIC50"]) else float(raw_row["pIC50"])
            exp_ic50_nm = orig_val if orig_units == "nM" else None

            assay_rec = ExperimentalAssayRecord(
                assay_id=None,
                target_chembl_id=None,  # Not present per-row in raw T001 CSV; preserved separately as CHEMBL203
                assay_type=None,
                standard_type="IC50" if orig_val is not None else None,
                standard_relation="=" if orig_val is not None else None,
                original_value=orig_val,
                original_units=orig_units,
                publication_id=None,
                source_dataset="TeachOpenCADD T001 (EGFR_compounds.csv)",
                source_record_id=rec_uid or raw_id,
                experimental_ic50_nM=exp_ic50_nm,
                experimental_pic50=exp_pic50,
                original_smiles=str(raw_row["smiles"]),
                partition_membership=cohort,
                exclusion_reason=exclusion_reason,
            )

            self._records_by_row.append((sh, assay_rec))
            self._records_by_hash.setdefault(sh, []).append(assay_rec)
            self._std_smiles_by_hash.setdefault(sh, str(std_row["standardized_smiles"]))
            self._cohorts_by_hash.setdefault(sh, set()).add(cohort)
            self._all_historical_hashes.add(sh)

        self._loaded = True

    @property
    def train_hashes(self) -> Set[str]:
        self._ensure_loaded()
        return self._train_hashes

    @property
    def test_hashes(self) -> Set[str]:
        self._ensure_loaded()
        return self._test_hashes

    @property
    def neither_hashes(self) -> Set[str]:
        self._ensure_loaded()
        return self._neither_hashes

    @property
    def all_historical_hashes(self) -> Set[str]:
        self._ensure_loaded()
        return self._all_historical_hashes

    def get_records_by_row(self) -> List[Tuple[str, ExperimentalAssayRecord]]:
        self._ensure_loaded()
        return self._records_by_row

    def get_records_for_hash(self, structure_hash: str) -> List[ExperimentalAssayRecord]:
        self._ensure_loaded()
        return list(self._records_by_hash.get(structure_hash, []))

    def get_cohorts_for_hash(self, structure_hash: str) -> Set[CohortType]:
        self._ensure_loaded()
        return set(self._cohorts_by_hash.get(structure_hash, set()))

    def get_standardized_smiles(self, structure_hash: str) -> Optional[str]:
        self._ensure_loaded()
        return self._std_smiles_by_hash.get(structure_hash)
