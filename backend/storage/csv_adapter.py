"""
CSV Storage Adapter Implementation.

Implements BaseStorageAdapter using local CSV files managed by Pandas,
with atomic file writes, automatic directory hierarchy management,
and strict immutability enforcement for raw experimental data.
"""

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from backend.storage.base import BaseStorageAdapter


class CSVStorageAdapter(BaseStorageAdapter):
    """
    Storage adapter that persists data as CSV files and JSON metadata on the local filesystem.
    """

    VALID_DATA_TYPES = {"raw", "processed", "fingerprints", "predictions"}

    def __init__(self, base_dir: Optional[Path | str] = None) -> None:
        """
        Initialize the CSV storage adapter.

        Args:
            base_dir: Root directory for data storage. Defaults to 'data' at project root.
        """
        if base_dir is None:
            # Default to 'data' directory in project root
            self.base_dir = Path("data").resolve()
        else:
            self.base_dir = Path(base_dir).resolve()

        # Ensure root directories exist
        for dtype in self.VALID_DATA_TYPES:
            (self.base_dir / dtype).mkdir(parents=True, exist_ok=True)

    def _get_target_dir(self, data_type: str, target_id: str) -> Path:
        """Resolve and ensure target-specific subdirectory exists."""
        if data_type not in self.VALID_DATA_TYPES:
            raise ValueError(
                f"Invalid data_type '{data_type}'. Must be one of {self.VALID_DATA_TYPES}"
            )
        target_dir = self.base_dir / data_type / target_id.strip().lower()
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir

    def _atomic_write_csv(self, df: pd.DataFrame, target_path: Path) -> None:
        """
        Write a DataFrame to CSV atomically using a temporary file.

        Prevents file corruption or partial reads if a process terminates
        mid-write.
        """
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target_path.with_name(
            f".{target_path.stem}_{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            df.to_csv(temp_path, index=False)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

    def _atomic_write_json(self, data: Dict[str, Any], target_path: Path) -> None:
        """Write metadata JSON atomically."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target_path.with_name(
            f".{target_path.stem}_{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

    # -------------------------------------------------------------------------
    # Raw Data Operations (Immutable)
    # -------------------------------------------------------------------------

    def save_raw_data(
        self,
        target_id: str,
        filename: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Store a raw dataset file. Enforces raw data immutability.
        """
        target_dir = self._get_target_dir("raw", target_id)
        # Ensure filename has .csv extension
        if not filename.endswith(".csv"):
            filename = f"{filename}.csv"
        file_path = target_dir / filename

        if file_path.exists():
            raise FileExistsError(
                f"Raw dataset file already exists: '{file_path}'. "
                f"Raw data is immutable and cannot be overwritten."
            )

        self._atomic_write_csv(df, file_path)

        if metadata:
            meta_path = file_path.with_suffix(".meta.json")
            self._atomic_write_json(metadata, meta_path)

        return file_path

    def load_raw_data(self, target_id: str, filename: str) -> pd.DataFrame:
        """Load an immutable raw dataset."""
        target_dir = self._get_target_dir("raw", target_id)
        if not filename.endswith(".csv"):
            filename = f"{filename}.csv"
        file_path = target_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Raw dataset not found: '{file_path}'. Check target ID and filename."
            )

        return pd.read_csv(file_path)

    # -------------------------------------------------------------------------
    # Processed Data Operations
    # -------------------------------------------------------------------------

    def save_processed_data(
        self,
        target_id: str,
        dataset_name: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save cleaned and standardized compound data."""
        target_dir = self._get_target_dir("processed", target_id)
        clean_name = dataset_name if dataset_name.endswith(".csv") else f"{dataset_name}.csv"
        file_path = target_dir / clean_name

        self._atomic_write_csv(df, file_path)

        if metadata:
            meta_path = file_path.with_suffix(".meta.json")
            self._atomic_write_json(metadata, meta_path)

        return file_path

    def load_processed_data(self, target_id: str, dataset_name: str) -> pd.DataFrame:
        """Load cleaned compound data."""
        target_dir = self._get_target_dir("processed", target_id)
        clean_name = dataset_name if dataset_name.endswith(".csv") else f"{dataset_name}.csv"
        file_path = target_dir / clean_name

        if not file_path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: '{file_path}'. Run data preprocessing first."
            )

        return pd.read_csv(file_path)

    # -------------------------------------------------------------------------
    # Fingerprint Operations
    # -------------------------------------------------------------------------

    def save_fingerprints(
        self,
        target_id: str,
        name: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save molecular fingerprints linked to identifiers."""
        target_dir = self._get_target_dir("fingerprints", target_id)
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = target_dir / clean_name

        self._atomic_write_csv(df, file_path)

        if metadata:
            meta_path = file_path.with_suffix(".meta.json")
            self._atomic_write_json(metadata, meta_path)

        return file_path

    def load_fingerprints(self, target_id: str, name: str) -> pd.DataFrame:
        """Load molecular fingerprints."""
        target_dir = self._get_target_dir("fingerprints", target_id)
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = target_dir / clean_name

        if not file_path.exists():
            raise FileNotFoundError(
                f"Fingerprints not found: '{file_path}'. Run fingerprint generation first."
            )

        return pd.read_csv(file_path)

    # -------------------------------------------------------------------------
    # Prediction Operations
    # -------------------------------------------------------------------------

    def save_predictions(
        self,
        target_id: str,
        run_id: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save ranked compound predictions."""
        target_dir = self._get_target_dir("predictions", target_id)
        clean_name = run_id if run_id.endswith(".csv") else f"{run_id}.csv"
        file_path = target_dir / clean_name

        self._atomic_write_csv(df, file_path)

        if metadata:
            meta_path = file_path.with_suffix(".meta.json")
            self._atomic_write_json(metadata, meta_path)

        return file_path

    def load_predictions(self, target_id: str, run_id: str) -> pd.DataFrame:
        """Load compound predictions."""
        target_dir = self._get_target_dir("predictions", target_id)
        clean_name = run_id if run_id.endswith(".csv") else f"{run_id}.csv"
        file_path = target_dir / clean_name

        if not file_path.exists():
            raise FileNotFoundError(
                f"Predictions not found: '{file_path}'."
            )

        return pd.read_csv(file_path)

    # -------------------------------------------------------------------------
    # Discovery & Metadata Queries
    # -------------------------------------------------------------------------

    def list_datasets(self, target_id: str, data_type: str = "processed") -> List[str]:
        """List available datasets of a given type for a target."""
        target_dir = self._get_target_dir(data_type, target_id)
        if not target_dir.exists():
            return []

        # Find all .csv files, excluding hidden or .tmp files
        files = [
            f.stem
            for f in target_dir.glob("*.csv")
            if not f.name.startswith(".") and not f.name.endswith(".tmp")
        ]
        return sorted(files)

    def exists(self, data_type: str, target_id: str, name: str) -> bool:
        """Check if an item exists."""
        target_dir = self._get_target_dir(data_type, target_id)
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        return (target_dir / clean_name).exists()

    def load_metadata(self, data_type: str, target_id: str, name: str) -> Dict[str, Any]:
        """Load the JSON metadata associated with a dataset or item."""
        target_dir = self._get_target_dir(data_type, target_id)
        stem = name[:-4] if name.endswith(".csv") else name
        meta_path = target_dir / f"{stem}.meta.json"

        if not meta_path.exists():
            return {}

        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
