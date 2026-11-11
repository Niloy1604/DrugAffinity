"""
Dataset Management & Validation Module for DrugAffinity.

Handles raw dataset ingestion, schema validation, RDKit structure verification,
pIC50 mathematical consistency checking, and profiling while preserving
original raw files immutably.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import List, Optional, Set
import numpy as np
import pandas as pd
from rdkit import Chem

from backend.datasets.models import DatasetProfile
from backend.storage.base import BaseStorageAdapter
from backend.storage.csv_adapter import CSVStorageAdapter


class DatasetValidationError(ValueError):
    """Raised when a dataset fails mandatory schema or scientific validation."""
    pass


class DatasetManager:
    """
    Manages loading, inspecting, and validating compound bioactivity datasets.
    """

    REQUIRED_COLUMNS: Set[str] = {
        "molecule_chembl_id",
        "IC50",
        "units",
        "smiles",
        "pIC50",
    }

    def __init__(self, storage: Optional[BaseStorageAdapter] = None) -> None:
        """
        Initialize DatasetManager with a storage adapter.

        Args:
            storage: Concrete storage adapter (defaults to CSVStorageAdapter).
        """
        self.storage = storage or CSVStorageAdapter()

    def inspect_raw_dataset(
        self,
        target_id: str,
        filename: str = "EGFR_compounds.csv",
    ) -> DatasetProfile:
        """
        Inspect and profile a raw dataset without modifying the source file.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            filename: Exact filename in data/raw/{target_id}/ (e.g. 'EGFR_compounds.csv').

        Returns:
            DatasetProfile: Detailed scientific profile and validation summary.

        Raises:
            FileNotFoundError: If the raw dataset does not exist.
            DatasetValidationError: If required columns are missing.
        """
        # Load raw file immutably via the storage adapter
        df = self.storage.load_raw_data(target_id, filename)

        # 1. Validate required columns
        missing_required = self.REQUIRED_COLUMNS - set(df.columns)
        if missing_required:
            raise DatasetValidationError(
                f"Dataset '{filename}' is missing required columns: {sorted(missing_required)}. "
                f"Present columns: {list(df.columns)}"
            )

        total_records = len(df)
        if total_records == 0:
            raise DatasetValidationError(f"Dataset '{filename}' is empty (0 records).")

        unique_compounds = int(df["molecule_chembl_id"].nunique())
        duplicate_compound_ids = int(df["molecule_chembl_id"].duplicated().sum())

        missing_values = {col: int(df[col].isnull().sum()) for col in df.columns}
        units = [str(u) for u in df["units"].dropna().unique().tolist()]

        # 2. Activity metrics
        ic50_series = pd.to_numeric(df["IC50"], errors="coerce")
        pic50_series = pd.to_numeric(df["pIC50"], errors="coerce")

        ic50_min_nM = float(ic50_series.min()) if not ic50_series.empty else None
        ic50_max_nM = float(ic50_series.max()) if not ic50_series.empty else None
        pic50_min = float(pic50_series.min()) if not pic50_series.empty else None
        pic50_max = float(pic50_series.max()) if not pic50_series.empty else None

        # 3. RDKit SMILES validation and pIC50 consistency check
        valid_rdkit = 0
        invalid_rdkit = 0
        pic50_matches = 0
        validation_messages: List[str] = []

        for idx, row in df.iterrows():
            smi = str(row["smiles"])
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                valid_rdkit += 1
            else:
                invalid_rdkit += 1

            # Check pIC50 consistency for nM units: pIC50 = 9 - log10(IC50_nM)
            ic50_val = row.get("IC50")
            pic50_val = row.get("pIC50")
            unit_val = str(row.get("units", "")).strip().lower()

            if unit_val == "nm" and pd.notnull(ic50_val) and pd.notnull(pic50_val):
                try:
                    ic50_num = float(ic50_val)
                    if ic50_num > 0:
                        calc_pic50 = 9.0 - np.log10(ic50_num)
                        if abs(calc_pic50 - float(pic50_val)) < 1e-4:
                            pic50_matches += 1
                except (ValueError, TypeError):
                    pass

        is_valid = (
            len(missing_required) == 0
            and invalid_rdkit == 0
            and missing_values.get("smiles", 0) == 0
            and missing_values.get("pIC50", 0) == 0
        )

        validation_messages.append(
            f"Verified {total_records} records: {valid_rdkit} valid RDKit structures, "
            f"{pic50_matches}/{total_records} pIC50 consistency matches."
        )

        if duplicate_compound_ids > 0:
            validation_messages.append(
                f"Note: Found {duplicate_compound_ids} duplicated compound IDs in raw assay data."
            )

        now_iso = datetime.now(timezone.utc).isoformat()

        return DatasetProfile(
            target_id=target_id.lower(),
            filename=filename,
            total_records=total_records,
            unique_compounds=unique_compounds,
            duplicate_compound_ids=duplicate_compound_ids,
            columns=list(df.columns),
            missing_values=missing_values,
            units=units,
            ic50_min_nM=ic50_min_nM,
            ic50_max_nM=ic50_max_nM,
            pic50_min=pic50_min,
            pic50_max=pic50_max,
            valid_rdkit_molecules=valid_rdkit,
            invalid_rdkit_molecules=invalid_rdkit,
            pic50_consistency_matches=pic50_matches,
            ingested_at=now_iso,
            is_valid=is_valid,
            validation_messages=validation_messages,
        )

    def ingest_dataset(
        self,
        target_id: str,
        filename: str = "EGFR_compounds.csv",
    ) -> DatasetProfile:
        """
        Ingest and record validation provenance for a raw dataset.

        Saves the validation report JSON in data/processed/{target_id}/,
        leaving the source raw file 100% immutable.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            filename: Exact raw CSV filename.

        Returns:
            DatasetProfile: The generated dataset profile.
        """
        profile = self.inspect_raw_dataset(target_id=target_id, filename=filename)

        # Save the validation report in processed directory (outside data/raw)
        processed_dir = Path("data/processed") / target_id.lower()
        processed_dir.mkdir(parents=True, exist_ok=True)
        report_path = processed_dir / f"{Path(filename).stem}_profile.json"

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(profile.model_dump(), f, indent=2)

        return profile
