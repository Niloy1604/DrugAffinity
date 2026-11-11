"""
Molecular Fingerprint Generation Engine for DrugAffinity.

Implements scientifically reproducible 2048-bit Morgan (ECFP4) fingerprinting
using RDKit, with stereochemistry preservation, deduplication by standardized
structure hash, full traceability back to experimental records, and atomic persistence.
"""

from abc import ABC, abstractmethod
import base64
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from backend.cheminformatics.models import (
    FingerprintConfig,
    FingerprintDatasetSummary,
    FingerprintResult,
    RecordStructureMapping,
)
from backend.storage.base import BaseStorageAdapter
from backend.storage.csv_adapter import CSVStorageAdapter

logger = logging.getLogger(__name__)


class BaseFingerprintGenerator(ABC):
    """
    Abstract base class for molecular fingerprint generators.
    Allows plugging in alternate algorithms (e.g. MACCS, Topological, AtomPair) in the future.
    """

    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        """
        Initialize the generator with explicit configuration.

        Args:
            config: Fingerprint configuration parameters. Defaults to standard 2048-bit ECFP4.
        """
        self.config = config or FingerprintConfig()

    @abstractmethod
    def generate_bitvect(
        self, mol_or_smiles: Union[Chem.Mol, str]
    ) -> DataStructs.ExplicitBitVect:
        """
        Generate a native RDKit ExplicitBitVect from a molecule or SMILES string.

        Args:
            mol_or_smiles: RDKit Mol object or SMILES string.

        Returns:
            DataStructs.ExplicitBitVect: Fixed-length binary fingerprint.

        Raises:
            ValueError: If molecule parsing fails or input is invalid.
        """
        pass

    def to_on_bits(self, fp: DataStructs.ExplicitBitVect) -> List[int]:
        """Extract sorted list of active (1-valued) bit indices."""
        return sorted(list(fp.GetOnBits()))

    def to_base64(self, fp: DataStructs.ExplicitBitVect) -> str:
        """
        Serialize native ExplicitBitVect to a base64-encoded binary string.
        Enables exact, lossless reconstruction without re-parsing chemical graphs.
        """
        raw_bytes = DataStructs.BitVectToBinaryText(fp)
        return base64.b64encode(raw_bytes).decode("ascii")

    def from_base64(self, b64_str: str) -> DataStructs.ExplicitBitVect:
        """
        Reconstruct native RDKit ExplicitBitVect from base64-encoded binary string.
        """
        raw_bytes = base64.b64decode(b64_str.encode("ascii"))
        return DataStructs.CreateFromBinaryText(raw_bytes)

    def to_numpy(self, fp: DataStructs.ExplicitBitVect) -> np.ndarray:
        """
        Convert ExplicitBitVect to a 1D NumPy array of shape (n_bits,) and dtype int8.
        """
        arr = np.zeros((self.config.n_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    def from_numpy(self, arr: np.ndarray) -> DataStructs.ExplicitBitVect:
        """
        Convert a 1D binary NumPy array back to an RDKit ExplicitBitVect.
        """
        fp = DataStructs.ExplicitBitVect(len(arr))
        for idx in np.where(arr > 0)[0]:
            fp.SetBit(int(idx))
        return fp


class MorganFingerprintGenerator(BaseFingerprintGenerator):
    """
    RDKit Morgan (Extended-Connectivity Fingerprint / ECFP) generator.
    Standardized on radius 2 (ECFP4), 2048 bits, with chirality preservation.
    """

    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        super().__init__(config=config)
        # Initialize modern RDKit Morgan generator with explicit radius, chirality, and bond types
        self._generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.config.radius,
            fpSize=self.config.n_bits,
            includeChirality=self.config.include_chirality,
            useBondTypes=self.config.use_bond_types,
            includeRingMembership=self.config.include_ring_membership,
        )

    def generate_bitvect(
        self, mol_or_smiles: Union[Chem.Mol, str]
    ) -> DataStructs.ExplicitBitVect:
        """
        Generate Morgan/ECFP4 fingerprint bit vector.

        Args:
            mol_or_smiles: RDKit Mol object or canonical SMILES string.

        Returns:
            DataStructs.ExplicitBitVect: Fixed-length 2048-bit vector.

        Raises:
            ValueError: If SMILES string cannot be parsed into a valid RDKit molecule.
        """
        if isinstance(mol_or_smiles, Chem.Mol):
            mol = mol_or_smiles
        elif isinstance(mol_or_smiles, str):
            clean_smiles = mol_or_smiles.strip()
            if not clean_smiles:
                raise ValueError("Cannot generate fingerprint for empty or whitespace SMILES string.")
            mol = Chem.MolFromSmiles(clean_smiles)
            if mol is None:
                raise ValueError(
                    f"RDKit failed to parse SMILES string into a valid molecular graph: '{clean_smiles}'"
                )
        else:
            raise TypeError(
                f"Expected Chem.Mol or str, got {type(mol_or_smiles).__name__}"
            )

        return self._generator.GetFingerprint(mol)

    def generate_result(
        self,
        structure_hash: str,
        standardized_smiles: str,
        associated_chembl_ids: Optional[List[str]] = None,
        replicate_count: int = 1,
    ) -> FingerprintResult:
        """
        Generate complete structured FingerprintResult for a unique parent structure.
        """
        chembl_ids = associated_chembl_ids or []
        try:
            fp = self.generate_bitvect(standardized_smiles)
            on_bits = self.to_on_bits(fp)
            b64_str = self.to_base64(fp)
            return FingerprintResult(
                structure_hash=structure_hash,
                standardized_smiles=standardized_smiles,
                bit_count_on=len(on_bits),
                on_bits=on_bits,
                fp_bytes_b64=b64_str,
                associated_chembl_ids=chembl_ids,
                replicate_count=replicate_count,
                status="SUCCESS",
            )
        except Exception as e:
            logger.warning(
                "Fingerprint generation failed for structure_hash '%s': %s",
                structure_hash,
                e,
            )
            return FingerprintResult(
                structure_hash=structure_hash,
                standardized_smiles=standardized_smiles,
                bit_count_on=0,
                on_bits=[],
                fp_bytes_b64="",
                associated_chembl_ids=chembl_ids,
                replicate_count=replicate_count,
                status="FAILED",
                error_message=str(e),
            )


class FingerprintService:
    """
    Dataset-level orchestration service for molecular fingerprinting.
    Ensures fingerprints are computed once per unique standardized parent structure,
    mapped back to all associated experimental assay records, and stored atomically.
    """

    def __init__(
        self,
        storage: Optional[BaseStorageAdapter] = None,
        generator: Optional[BaseFingerprintGenerator] = None,
    ) -> None:
        """
        Initialize FingerprintService.

        Args:
            storage: Concrete storage adapter (defaults to CSVStorageAdapter).
            generator: Fingerprint generator (defaults to MorganFingerprintGenerator).
        """
        self.storage = storage or CSVStorageAdapter()
        self.generator = generator or MorganFingerprintGenerator()

    def generate_for_dataset(
        self,
        target_id: str,
        processed_dataset_name: str = "EGFR_compounds_standardized",
        output_name: str = "EGFR_compounds_fingerprints",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate fingerprints for all unique standardized structures in a dataset.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            processed_dataset_name: Name of standardized dataset in data/processed/{target_id}/.
            output_name: Output dataset identifier in data/fingerprints/{target_id}/.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Unique fingerprints DataFrame and audit metadata summary.

        Raises:
            FileNotFoundError: If processed dataset does not exist.
            ValueError: If required columns ('structure_hash', 'standardized_smiles') are missing.
        """
        clean_target = target_id.strip().lower()

        # 1. Load standardized dataset from storage
        df = self.storage.load_processed_data(clean_target, processed_dataset_name)

        required_cols = {"structure_hash", "standardized_smiles", "molecule_chembl_id"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Standardized dataset '{processed_dataset_name}' is missing required columns: {sorted(missing_cols)}"
            )

        total_input_records = len(df)
        if total_input_records == 0:
            raise ValueError(f"Processed dataset '{processed_dataset_name}' is empty (0 records).")

        # 2. Group by unique standardized structure hash
        # Map each structure_hash to its associated experimental records
        records_by_hash: Dict[str, Dict[str, Any]] = {}
        for _, row in df.iterrows():
            shash = str(row["structure_hash"])
            smiles = str(row["standardized_smiles"])
            chembl_id = str(row["molecule_chembl_id"])
            dup_group = str(row["duplicate_group_id"]) if pd.notnull(row.get("duplicate_group_id")) else None

            if shash not in records_by_hash:
                records_by_hash[shash] = {
                    "structure_hash": shash,
                    "standardized_smiles": smiles,
                    "associated_chembl_ids": [chembl_id],
                    "duplicate_group_id": dup_group,
                    "replicate_count": 1,
                }
            else:
                entry = records_by_hash[shash]
                entry["associated_chembl_ids"].append(chembl_id)
                entry["replicate_count"] += 1
                if entry["duplicate_group_id"] is None and dup_group is not None:
                    entry["duplicate_group_id"] = dup_group

        unique_structure_count = len(records_by_hash)
        logger.info(
            "Found %d unique parent structures across %d records for target '%s'.",
            unique_structure_count,
            total_input_records,
            clean_target,
        )

        # 3. Generate fingerprints once per unique structure
        rows: List[Dict[str, Any]] = []
        failed_count = 0
        duplicate_group_count = sum(1 for e in records_by_hash.values() if e["replicate_count"] > 1)

        for shash, item in records_by_hash.items():
            result = self.generator.generate_result(
                structure_hash=shash,
                standardized_smiles=item["standardized_smiles"],
                associated_chembl_ids=item["associated_chembl_ids"],
                replicate_count=item["replicate_count"],
            )

            if result.status == "FAILED":
                failed_count += 1

            rows.append({
                "structure_hash": result.structure_hash,
                "standardized_smiles": result.standardized_smiles,
                "bit_count_on": result.bit_count_on,
                "on_bits": json.dumps(result.on_bits),
                "fp_bytes_b64": result.fp_bytes_b64,
                "associated_chembl_ids": json.dumps(result.associated_chembl_ids),
                "replicate_count": result.replicate_count,
                "duplicate_group_id": item["duplicate_group_id"],
                "fingerprint_status": result.status,
            })

        fp_df = pd.DataFrame(rows)

        # 4. Assemble audit metadata summary
        summary = FingerprintDatasetSummary(
            target_id=clean_target,
            source_dataset_name=processed_dataset_name,
            total_input_records=total_input_records,
            unique_structures_fingerprinted=unique_structure_count,
            duplicate_structure_groups_mapped=duplicate_group_count,
            failed_fingerprint_count=failed_count,
            config=self.generator.config,
            generated_at=datetime.now(timezone.utc).isoformat(),
            storage_path=f"data/fingerprints/{clean_target}/{output_name}.csv",
        )
        summary_dict = summary.model_dump()

        # 5. Persist fingerprints DataFrame and companion metadata atomically
        saved_path = self.storage.save_fingerprints(
            target_id=clean_target,
            name=output_name,
            df=fp_df,
            metadata=summary_dict,
        )
        summary_dict["storage_path"] = f"data/fingerprints/{clean_target}/{output_name}.csv"

        logger.info(
            "Persisted %d unique fingerprints to '%s' (failed: %d).",
            len(fp_df),
            saved_path,
            failed_count,
        )

        return fp_df, summary_dict

    def load_dataset_fingerprints(
        self,
        target_id: str,
        name: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load persisted fingerprints DataFrame and companion metadata.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            name: Optional fingerprint run identifier. If None, dynamically resolves.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Fingerprints DataFrame and metadata dictionary.
        """
        clean_target = target_id.strip().lower()
        if name is not None:
            df = self.storage.load_fingerprints(clean_target, name)
            meta = self.storage.load_metadata("fingerprints", clean_target, name)
            return df, meta

        # Dynamic fallback for standard dataset names
        candidates = [
            f"{clean_target.upper()}_compounds_fingerprints",
            f"{clean_target}_compounds_fingerprints",
            f"{clean_target}_fingerprints",
        ]
        last_err: Optional[Exception] = None
        for cand in candidates:
            try:
                df = self.storage.load_fingerprints(clean_target, cand)
                meta = self.storage.load_metadata("fingerprints", clean_target, cand)
                return df, meta
            except FileNotFoundError as err:
                last_err = err

        raise last_err or FileNotFoundError(f"Fingerprints not found for target '{clean_target}'.")

    def get_bitvect_by_hash(
        self,
        target_id: str,
        structure_hash: str,
        name: str = "EGFR_compounds_fingerprints",
    ) -> Optional[DataStructs.ExplicitBitVect]:
        """
        Reconstruct native RDKit ExplicitBitVect for a given structure hash from stored data.

        Args:
            target_id: Target identifier.
            structure_hash: 64-char SHA-256 structure hash.
            name: Fingerprint dataset name.

        Returns:
            Optional[DataStructs.ExplicitBitVect]: Reconstructed bit vector or None if not found.
        """
        df, _ = self.load_dataset_fingerprints(target_id, name)
        match = df[df["structure_hash"] == structure_hash]
        if match.empty:
            return None

        b64_str = match.iloc[0]["fp_bytes_b64"]
        if not b64_str:
            return None
        return self.generator.from_base64(b64_str)

    def get_bitvect_map(
        self,
        target_id: str,
        name: Optional[str] = None,
    ) -> Dict[str, DataStructs.ExplicitBitVect]:
        """
        Load and reconstruct a dictionary of {structure_hash: ExplicitBitVect} for all unique structures.
        Optimized for in-memory Tanimoto similarity matrix and screening operations.
        """
        df, _ = self.load_dataset_fingerprints(target_id, name)
        bitvect_map: Dict[str, DataStructs.ExplicitBitVect] = {}
        for _, row in df.iterrows():
            shash = row["structure_hash"]
            b64_str = row["fp_bytes_b64"]
            if b64_str and row.get("fingerprint_status") == "SUCCESS":
                bitvect_map[shash] = self.generator.from_base64(b64_str)
        return bitvect_map

    def get_numpy_matrix(
        self,
        target_id: str,
        name: str = "EGFR_compounds_fingerprints",
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Unpack all stored fingerprints into a 2D NumPy array of shape (N_unique, n_bits).

        Args:
            target_id: Target identifier.
            name: Fingerprint dataset name.

        Returns:
            Tuple[np.ndarray, List[str]]: Feature matrix (N, 2048) of dtype int8 and ordered list of structure hashes.
        """
        df, _ = self.load_dataset_fingerprints(target_id, name)
        successful = df[df["fingerprint_status"] == "SUCCESS"].reset_index(drop=True)
        n_samples = len(successful)
        n_bits = self.generator.config.n_bits

        matrix = np.zeros((n_samples, n_bits), dtype=np.int8)
        hashes: List[str] = []

        for idx, row in successful.iterrows():
            fp = self.generator.from_base64(row["fp_bytes_b64"])
            self.generator.to_numpy(fp)
            DataStructs.ConvertToNumpyArray(fp, matrix[idx])
            hashes.append(row["structure_hash"])

        return matrix, hashes

    def _get_dataset_sha256(self, target_id: str, dataset_name: str) -> str:
        """
        Compute or retrieve SHA-256 hash of a processed dataset file.
        """
        clean_target = target_id.strip().lower()
        if hasattr(self.storage, "base_dir"):
            proc_path = Path(self.storage.base_dir) / "processed" / clean_target / f"{dataset_name}.csv"
            if proc_path.exists():
                return hashlib.sha256(proc_path.read_bytes()).hexdigest()
        # Fallback for virtual/in-memory datasets
        df = self.storage.load_processed_data(clean_target, dataset_name)
        return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()

    def build_record_structure_mapping(
        self,
        target_id: str,
        processed_dataset_name: str = "EGFR_compounds_standardized",
    ) -> Tuple[pd.DataFrame, str]:
        """
        Build a record-to-structure mapping DataFrame linking every individual experimental
        assay record to its corresponding standardized structure hash.

        Features:
        - Dataset-version-scoped deterministic record identifier (record_uid) computed as
          sha256(source_dataset_sha256:source_row_index). Note: any change to source dataset
          bytes (including record reordering or modification) alters source_dataset_sha256
          and therefore generates different record UIDs.
        - Preserves source_record_id and source_row_index for backward compatibility.
        - Direct access to original experimental measurements (original_IC50, original_units, measurement_relation, original_pIC50).
        - Preserves individual pipeline_status and is_model_ready without collapsing or averaging.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            processed_dataset_name: Processed dataset name.

        Returns:
            Tuple[pd.DataFrame, str]: Table mapping each experimental record to its structure hash and metrics, and dataset SHA-256.
        """
        clean_target = target_id.strip().lower()
        df = self.storage.load_processed_data(clean_target, processed_dataset_name)
        source_dataset_sha256 = self._get_dataset_sha256(clean_target, processed_dataset_name)

        source_id_col = "Unnamed: 0" if "Unnamed: 0" in df.columns else None

        mapping_rows = []
        for idx, row in df.iterrows():
            row_idx = int(idx)
            source_id = int(row[source_id_col]) if source_id_col else row_idx
            record_uid = hashlib.sha256(f"{source_dataset_sha256}:{row_idx}".encode("utf-8")).hexdigest()
            dup_id = row.get("duplicate_group_id")

            # Extract original measurement fields safely
            orig_ic50 = row.get("original_IC50")
            if pd.isnull(orig_ic50):
                orig_ic50 = row.get("IC50")
            orig_units = row.get("original_units")
            if pd.isnull(orig_units):
                orig_units = row.get("units")
            orig_pic50 = row.get("original_pIC50")
            if pd.isnull(orig_pic50):
                orig_pic50 = row.get("pIC50")
            meas_rel = row.get("measurement_relation")

            mapping_rows.append({
                "record_uid": record_uid,
                "source_record_id": source_id,
                "source_row_index": row_idx,
                "molecule_chembl_id": str(row["molecule_chembl_id"]),
                "standardized_structure_hash": str(row["structure_hash"]),
                "original_IC50": float(orig_ic50) if pd.notnull(orig_ic50) else None,
                "original_units": str(orig_units) if pd.notnull(orig_units) else None,
                "measurement_relation": str(meas_rel) if pd.notnull(meas_rel) else None,
                "original_pIC50": float(orig_pic50) if pd.notnull(orig_pic50) else None,
                "IC50_nM": float(row["IC50_nM"]) if pd.notnull(row.get("IC50_nM")) else None,
                "calculated_pIC50": float(row["calculated_pIC50"]) if pd.notnull(row.get("calculated_pIC50")) else None,
                "pipeline_status": str(row["pipeline_status"]),
                "is_model_ready": bool(row["is_model_ready"]) if pd.notnull(row.get("is_model_ready")) else False,
                "duplicate_group_id": str(dup_id) if pd.notnull(dup_id) else None,
            })

        return pd.DataFrame(mapping_rows), source_dataset_sha256

    def save_record_structure_mapping(
        self,
        target_id: str,
        mapping_df: pd.DataFrame,
        source_dataset_sha256: str,
        source_dataset_name: str = "EGFR_compounds_standardized",
        name: str = "EGFR_compounds_record_map",
    ) -> Path:
        """
        Persist the record-to-structure mapping artifact and provenance metadata atomically.

        Args:
            target_id: Target identifier.
            mapping_df: DataFrame generated by build_record_structure_mapping.
            source_dataset_sha256: SHA-256 of the source standardized dataset.
            source_dataset_name: Name of the source standardized dataset.
            name: Output name.

        Returns:
            Path: Path to saved mapping file.
        """
        clean_target = target_id.strip().lower()
        metadata = {
            "target_id": clean_target,
            "source_dataset_name": source_dataset_name,
            "source_dataset_sha256": source_dataset_sha256,
            "deterministic_id_scheme": "sha256(source_dataset_sha256:source_row_index)",
            "total_records": len(mapping_df),
            "unique_structures": int(mapping_df["standardized_structure_hash"].nunique()),
            "unique_chembl_ids": int(mapping_df["molecule_chembl_id"].nunique()),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self.storage.save_fingerprints(
            target_id=clean_target,
            name=name,
            df=mapping_df,
            metadata=metadata,
        )

    def load_record_structure_mapping(
        self,
        target_id: str,
        name: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load the persisted record-to-structure mapping artifact and metadata.

        Args:
            target_id: Target identifier.
            name: Optional mapping artifact name.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Mapping DataFrame and metadata dictionary.
        """
        clean_target = target_id.strip().lower()
        if name is not None:
            df = self.storage.load_fingerprints(clean_target, name)
            meta = self.storage.load_metadata("fingerprints", clean_target, name)
            return df, meta

        candidates = [
            f"{clean_target.upper()}_compounds_record_map",
            f"{clean_target}_compounds_record_map",
            f"{clean_target}_record_map",
        ]
        last_err: Optional[Exception] = None
        for cand in candidates:
            try:
                df = self.storage.load_fingerprints(clean_target, cand)
                meta = self.storage.load_metadata("fingerprints", clean_target, cand)
                return df, meta
            except FileNotFoundError as err:
                last_err = err

        raise last_err or FileNotFoundError(f"Record mapping not found for target '{clean_target}'.")

    def resolve_standardized_record(
        self,
        target_id: str,
        record_identifier: Union[str, int],
        processed_dataset_name: str = "EGFR_compounds_standardized",
        mapping_name: str = "EGFR_compounds_record_map",
    ) -> Dict[str, Any]:
        """
        Resolve a record from the record-to-structure mapping to its exact corresponding
        full row in the standardized dataset.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            record_identifier: Deterministic record_uid (64-char hex string), source_record_id (int),
                               source_row_index (int), or molecule_chembl_id (str).
            processed_dataset_name: Standardized dataset name.
            mapping_name: Record mapping artifact name.

        Returns:
            Dict[str, Any]: Complete standardized record dictionary with all source and audit fields.

        Raises:
            KeyError: If record_identifier cannot be resolved.
        """
        clean_target = target_id.strip().lower()
        map_df, _ = self.load_record_structure_mapping(clean_target, mapping_name)
        proc_df = self.storage.load_processed_data(clean_target, processed_dataset_name)

        target_row_idx: Optional[int] = None

        if isinstance(record_identifier, str):
            clean_id = record_identifier.strip()
            # 1. Try matching by 64-char deterministic record_uid
            match_uid = map_df[map_df["record_uid"] == clean_id]
            if not match_uid.empty:
                target_row_idx = int(match_uid.iloc[0]["source_row_index"])
            else:
                # 2. Try matching by molecule_chembl_id
                match_chembl = map_df[map_df["molecule_chembl_id"] == clean_id]
                if not match_chembl.empty:
                    target_row_idx = int(match_chembl.iloc[0]["source_row_index"])
                else:
                    # 3. Try integer conversion in case an integer ID was passed as string
                    try:
                        int_val = int(clean_id)
                        match_src = map_df[map_df["source_record_id"] == int_val]
                        if not match_src.empty:
                            target_row_idx = int(match_src.iloc[0]["source_row_index"])
                    except ValueError:
                        pass
        elif isinstance(record_identifier, (int, np.integer)):
            int_id = int(record_identifier)
            match_src = map_df[map_df["source_record_id"] == int_id]
            if not match_src.empty:
                target_row_idx = int(match_src.iloc[0]["source_row_index"])
            elif 0 <= int_id < len(proc_df):
                target_row_idx = int_id

        if target_row_idx is None or target_row_idx >= len(proc_df):
            raise KeyError(
                f"Could not resolve record identifier '{record_identifier}' in dataset '{clean_target}'."
            )

        row_dict = proc_df.iloc[target_row_idx].to_dict()
        return row_dict
