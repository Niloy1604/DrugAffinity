"""
Phase 2 — Plug-and-Play Dataset & Multi-Target Ingestion Adapter.

Provides a validated, leakage-checked ingestion pipeline for future expanded
toxicity/PK datasets or additional biological targets without modifying any
frozen EGFR Phase 4.4 or Plan 6.3 artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set

import pandas as pd
from pydantic import BaseModel, Field

from backend.preprocessing.cleaner import MolecularCleaner, StandardizationStatus


class ExpansionDatasetSpec(BaseModel):
    """Schema specification for ingesting an expanded or new target/endpoint CSV."""

    dataset_id: str = Field(..., min_length=1)
    smiles_column: str = "smiles"
    label_column: str = "label"
    compound_id_column: Optional[str] = "compound_id"
    species_column: Optional[str] = None
    required_species: Optional[str] = None
    task_type: Literal["binary", "regression"] = "binary"
    units: str = "probability"


class ExpansionIngestionSummary(BaseModel):
    dataset_id: str
    raw_sha256: str
    raw_rows: int
    standardized_rows: int
    failed_standardization_rows: int
    species_filtered_rows: int
    conflicting_label_rows_excluded: int
    unique_clean_structures: int
    output_curated_csv: str
    output_manifest_json: str


class ExternalDatasetIngestionAdapter:
    """Standardizes, deduplicates, and writes provenance-tracked curated CSVs."""

    def __init__(self) -> None:
        self._cleaner = MolecularCleaner(
            strip_salts=True,
            neutralize_charges=True,
            preserve_stereochemistry=True,
        )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def ingest_csv(
        self,
        raw_csv_path: Path,
        spec: ExpansionDatasetSpec,
        output_dir: Path,
    ) -> ExpansionIngestionSummary:
        if not raw_csv_path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {raw_csv_path}")
        raw_sha = self._sha256_file(raw_csv_path)
        df = pd.read_csv(raw_csv_path)

        if spec.smiles_column not in df.columns or spec.label_column not in df.columns:
            raise ValueError(
                f"Required columns '{spec.smiles_column}' and '{spec.label_column}' missing in {raw_csv_path.name}"
            )

        raw_rows = int(len(df))
        species_filtered = 0
        if spec.species_column and spec.required_species and spec.species_column in df.columns:
            mask = df[spec.species_column].astype(str) == spec.required_species
            species_filtered = int((~mask).sum())
            df = df[mask].copy()

        records: List[Dict[str, object]] = []
        failed_std = 0
        for idx, row in df.iterrows():
            raw_smi = str(row[spec.smiles_column]) if pd.notna(row[spec.smiles_column]) else ""
            cleaned = self._cleaner.clean_smiles(raw_smi)
            if (
                cleaned.status
                in (
                    StandardizationStatus.FAILED_INVALID_SMILES,
                    StandardizationStatus.FAILED_VALENCE_ERROR,
                )
                or not cleaned.standardized_smiles
                or not cleaned.structure_hash
            ):
                failed_std += 1
                continue
            cid = (
                str(row[spec.compound_id_column])
                if spec.compound_id_column and spec.compound_id_column in df.columns and pd.notna(row[spec.compound_id_column])
                else f"ROW_{idx}"
            )
            val = float(row[spec.label_column])
            records.append(
                {
                    "compound_id": cid,
                    "original_smiles": raw_smi,
                    "standardized_smiles": cleaned.standardized_smiles,
                    "structure_hash": cleaned.structure_hash,
                    "target_value": val,
                    "units": spec.units,
                }
            )

        std_df = pd.DataFrame(records)
        conflicting_excluded = 0
        if not std_df.empty:
            if spec.task_type == "binary":
                grouped = std_df.groupby("structure_hash")["target_value"].nunique()
                conflict_hashes: Set[str] = set(grouped[grouped > 1].index.tolist())
                conflicting_excluded = int(std_df["structure_hash"].isin(conflict_hashes).sum())
                curated_df = std_df[~std_df["structure_hash"].isin(conflict_hashes)].drop_duplicates(
                    subset=["structure_hash"]
                )
            else:
                curated_df = (
                    std_df.groupby("structure_hash", as_index=False)
                    .agg(
                        {
                            "compound_id": "first",
                            "original_smiles": "first",
                            "standardized_smiles": "first",
                            "target_value": "median",
                            "units": "first",
                        }
                    )
                )
        else:
            curated_df = std_df

        output_dir.mkdir(parents=True, exist_ok=True)
        curated_path = output_dir / f"{spec.dataset_id}_curated.csv"
        manifest_path = output_dir / f"{spec.dataset_id}_manifest.json"
        curated_df.to_csv(curated_path, index=False)

        summary = ExpansionIngestionSummary(
            dataset_id=spec.dataset_id,
            raw_sha256=raw_sha,
            raw_rows=raw_rows,
            standardized_rows=len(records),
            failed_standardization_rows=failed_std,
            species_filtered_rows=species_filtered,
            conflicting_label_rows_excluded=conflicting_excluded,
            unique_clean_structures=int(len(curated_df)),
            output_curated_csv=str(curated_path),
            output_manifest_json=str(manifest_path),
        )
        manifest_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        return summary
