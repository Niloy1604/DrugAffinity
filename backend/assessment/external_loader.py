"""Read-Only External Dataset Audit & Curation Loader (Stage 6.3.1, Plan 6.3 v2.0.8)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem

from backend.assessment.registry import ENDPOINT_REGISTRY, EndpointSpec, get_endpoint_spec


@dataclass(frozen=True)
class ExternalAssayLookupRecord:
    """Preserved assay-level observation from data/external/processed/curated/*.csv."""

    dataset_name: str
    endpoint: str
    original_compound_id: Optional[str]
    original_smiles: str
    standardized_smiles: str
    structure_hash: str
    assay_id: Optional[str]
    experimental_value: float
    units: str
    activity_label: Optional[str]
    label_definition: Optional[str]
    experimental_conditions: Optional[str]
    source_citation: Optional[str]
    evidence_quality: Optional[str]


@dataclass(frozen=True)
class CuratedObservation:
    """Clean, species- and condition-verified observation for model training/evaluation."""

    structure_hash: str
    standardized_smiles: str
    target_value: float
    experimental_conditions: Optional[str]
    replicate_count: int


@dataclass(frozen=True)
class EndpointAuditResult:
    """Stage 6.3.1 curation & feasibility audit summary for a single endpoint."""

    endpoint_id: str
    dataset_name: str
    task_type: str
    raw_rows: int
    unique_raw_structures: int
    excluded_species_rows: int
    excluded_conflicting_structures: int
    excluded_incompatible_condition_structures: int
    clean_unique_structures: int
    clean_positive_count: Optional[int]
    clean_negative_count: Optional[int]
    observations: Tuple[CuratedObservation, ...]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _opt_str(val: object) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


class ExternalDatasetLoader:
    """
    Read-only loader verifying Plan 6.1.1 external raw SHA-256 hashes and providing:
      1. Preserved assay-level experimental lookups across all 21 external endpoints.
      2. Leakage-free, species- and condition-curated modeling sets per endpoint.
    """

    def __init__(self, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._ext_dir = self._root / "data" / "external"
        self._manifest_path = self._ext_dir / "manifest.json"
        self._curated_dir = self._ext_dir / "processed" / "curated"

        self._manifest_verified = False
        self._df_cache: Dict[str, pd.DataFrame] = {}
        self._lookup_index: Optional[Dict[str, List[ExternalAssayLookupRecord]]] = None

    def verify_raw_manifest(self) -> None:
        """Fail-closed SHA-256 verification of all 10 raw Plan 6.1.1 external datasets."""
        if self._manifest_verified:
            return
        if not self._manifest_path.exists():
            raise FileNotFoundError(f"Missing external manifest: {self._manifest_path}")
        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        datasets = manifest.get("datasets", [])
        if len(datasets) != 10:
            raise RuntimeError(f"Expected 10 external datasets in manifest, found {len(datasets)}.")
        for entry in datasets:
            raw_path = self._root / entry["raw_file_path"]
            if not raw_path.exists():
                raise FileNotFoundError(f"Missing raw external dataset: {raw_path}")
            actual = _sha256_file(raw_path)
            expected = str(entry["sha256"]).lower()
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch on {entry['raw_file_path']}: "
                    f"expected {expected}, got {actual}."
                )
        self._manifest_verified = True

    def _load_curated_df(self, curated_filename: str) -> pd.DataFrame:
        self.verify_raw_manifest()
        if curated_filename not in self._df_cache:
            path = self._curated_dir / curated_filename
            if not path.exists():
                raise FileNotFoundError(f"Missing curated dataset: {path}")
            self._df_cache[curated_filename] = pd.read_csv(path, low_memory=False)
        return self._df_cache[curated_filename]

    def _ensure_lookup_index(self) -> None:
        if self._lookup_index is not None:
            return
        self.verify_raw_manifest()
        index: Dict[str, List[ExternalAssayLookupRecord]] = {}
        seen_files: set[str] = set()
        for spec in ENDPOINT_REGISTRY.values():
            if not spec.curated_filename or spec.curated_filename in seen_files:
                continue
            seen_files.add(spec.curated_filename)
            df = self._load_curated_df(spec.curated_filename)
            for row in df.to_dict(orient="records"):
                sh = str(row["structure_hash"])
                rec = ExternalAssayLookupRecord(
                    dataset_name=str(row["dataset_name"]),
                    endpoint=str(row["endpoint"]),
                    original_compound_id=_opt_str(row.get("original_compound_id")),
                    original_smiles=str(row["original_smiles"]),
                    standardized_smiles=str(row["standardized_smiles"]),
                    structure_hash=sh,
                    assay_id=_opt_str(row.get("assay_id")),
                    experimental_value=float(row["experimental_value"]),
                    units=str(row["units"]),
                    activity_label=_opt_str(row.get("activity_label")),
                    label_definition=_opt_str(row.get("label_definition")),
                    experimental_conditions=_opt_str(row.get("experimental_conditions")),
                    source_citation=_opt_str(row.get("source_citation")),
                    evidence_quality=_opt_str(row.get("evidence_quality")),
                )
                index.setdefault(sh, []).append(rec)
        self._lookup_index = index

    def lookup_structure(self, structure_hash: str) -> List[ExternalAssayLookupRecord]:
        """Return all preserved experimental assay records matching structure_hash."""
        self._ensure_lookup_index()
        assert self._lookup_index is not None
        return list(self._lookup_index.get(structure_hash, []))

    def audit_endpoint(self, endpoint_id: str) -> EndpointAuditResult:
        """
        Perform Stage 6.3.1 audit and clean curation for a single external endpoint:
          - Applies species_filter (e.g., Species=Homo sapiens for PPBR).
          - Binary: excludes any structure_hash with conflicting 0/1 labels.
          - Regression: groups by (structure_hash, experimental_conditions) without collapsing
            across incompatible conditions, excludes extreme-spread replicates, and aggregates
            compatible same-species/same-condition replicates by median.
        """
        spec: EndpointSpec = get_endpoint_spec(endpoint_id)
        if not spec.curated_filename:
            raise ValueError(f"Endpoint '{endpoint_id}' is not backed by an external curated CSV.")

        df = self._load_curated_df(spec.curated_filename)
        ep_df = df[df["endpoint"] == endpoint_id].copy()
        raw_rows = len(ep_df)
        unique_raw_structures = int(ep_df["structure_hash"].nunique())

        excluded_species_rows = 0
        if spec.species_filter is not None:
            mask = ep_df["experimental_conditions"].fillna("") == spec.species_filter
            excluded_species_rows = int((~mask).sum())
            ep_df = ep_df[mask].copy()

        excluded_conflicting = 0
        excluded_incompat_cond = 0
        clean_obs: List[CuratedObservation] = []

        if spec.task_type == "binary":
            for sh, grp in ep_df.groupby("structure_hash", sort=True):
                vals = {int(round(float(v))) for v in grp["experimental_value"].dropna().tolist()}
                if len(vals) != 1:
                    excluded_conflicting += 1
                    continue
                val = float(next(iter(vals)))
                std_smi = str(grp["standardized_smiles"].iloc[0])
                if Chem.MolFromSmiles(std_smi) is None:
                    excluded_conflicting += 1
                    continue
                cond = _opt_str(grp["experimental_conditions"].iloc[0])
                clean_obs.append(
                    CuratedObservation(
                        structure_hash=str(sh),
                        standardized_smiles=std_smi,
                        target_value=val,
                        experimental_conditions=cond,
                        replicate_count=len(grp),
                    )
                )
            pos_count = sum(1 for o in clean_obs if o.target_value == 1.0)
            neg_count = sum(1 for o in clean_obs if o.target_value == 0.0)
        else:
            # Regression: enforce same-species + compatible-condition grouping
            max_spread = 30.0 if spec.units == "% bound" else 1.5
            for sh, grp in ep_df.groupby("structure_hash", sort=True):
                cond_groups = grp["experimental_conditions"].fillna("__NONE__").unique().tolist()
                if len(cond_groups) > 1:
                    excluded_incompat_cond += 1
                    continue
                vals = grp["experimental_value"].dropna().astype(float).to_numpy()
                if len(vals) == 0:
                    continue
                if float(np.max(vals) - np.min(vals)) > max_spread:
                    excluded_conflicting += 1
                    continue
                med = float(np.median(vals))
                std_smi = str(grp["standardized_smiles"].iloc[0])
                if Chem.MolFromSmiles(std_smi) is None:
                    excluded_conflicting += 1
                    continue
                cond = _opt_str(grp["experimental_conditions"].iloc[0])
                clean_obs.append(
                    CuratedObservation(
                        structure_hash=str(sh),
                        standardized_smiles=std_smi,
                        target_value=med,
                        experimental_conditions=cond,
                        replicate_count=len(vals),
                    )
                )
            pos_count = None
            neg_count = None

        return EndpointAuditResult(
            endpoint_id=spec.endpoint_id,
            dataset_name=spec.dataset_name,
            task_type=spec.task_type,
            raw_rows=raw_rows,
            unique_raw_structures=unique_raw_structures,
            excluded_species_rows=excluded_species_rows,
            excluded_conflicting_structures=excluded_conflicting,
            excluded_incompatible_condition_structures=excluded_incompat_cond,
            clean_unique_structures=len(clean_obs),
            clean_positive_count=pos_count,
            clean_negative_count=neg_count,
            observations=tuple(clean_obs),
        )
