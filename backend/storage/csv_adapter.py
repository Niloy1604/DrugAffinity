"""
CSV Storage Adapter Implementation.

Implements BaseStorageAdapter using local CSV files managed by Pandas,
with atomic file writes, automatic directory hierarchy management,
path confinement to prevent directory traversal, and strict immutability
enforcement for raw experimental data.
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
        """Resolve and ensure target-specific subdirectory exists, preventing directory traversal."""
        if data_type not in self.VALID_DATA_TYPES:
            raise ValueError(
                f"Invalid data_type '{data_type}'. Must be one of {self.VALID_DATA_TYPES}"
            )
        
        # Sanitize target_id and ensure it cannot escape data_type root
        dtype_root = (self.base_dir / data_type).resolve()
        target_dir = (dtype_root / target_id.strip().lower()).resolve()

        if not target_dir.is_relative_to(dtype_root):
            raise ValueError(
                f"Invalid target_id '{target_id}': attempts to escape designated data directory."
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir

    def _safe_resolve_file(self, data_type: str, target_id: str, filename: str) -> Path:
        """Resolve target file path and guarantee it remains strictly within target directory."""
        target_dir = self._get_target_dir(data_type, target_id)
        file_path = (target_dir / filename).resolve()

        if not file_path.is_relative_to(target_dir):
            raise ValueError(
                f"Security violation: filename '{filename}' attempts to write outside '{target_dir}'."
            )
        return file_path

    def _atomic_write_csv(self, df: pd.DataFrame, target_path: Path) -> None:
        """
        Write a DataFrame to CSV atomically using a temporary file.

        Prevents file corruption or partial reads if a process terminates
        mid-write. Ensures temporary files are cleaned up if an error occurs.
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
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise

    def _atomic_write_json(self, data: Dict[str, Any], target_path: Path) -> None:
        """Write metadata JSON atomically with cleanup on failure."""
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
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise

    def _write_data_and_metadata(
        self,
        file_path: Path,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]],
    ) -> Path:
        """
        Write tabular data and companion metadata consistently.
        If writing metadata fails, clean up the written data file to prevent
        leaving inconsistent or corrupted storage state.
        """
        self._atomic_write_csv(df, file_path)
        if metadata:
            meta_path = file_path.with_suffix(".meta.json")
            try:
                self._atomic_write_json(metadata, meta_path)
            except Exception:
                # Rollback CSV write to preserve consistency
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except OSError:
                        pass
                raise
        return file_path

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
        clean_name = filename if filename.endswith(".csv") else f"{filename}.csv"
        file_path = self._safe_resolve_file("raw", target_id, clean_name)

        if file_path.exists():
            raise FileExistsError(
                f"Raw dataset file already exists: '{file_path}'. "
                f"Raw data is immutable and cannot be overwritten."
            )

        return self._write_data_and_metadata(file_path, df, metadata)

    def load_raw_data(self, target_id: str, filename: str) -> pd.DataFrame:
        """Load an immutable raw dataset."""
        clean_name = filename if filename.endswith(".csv") else f"{filename}.csv"
        file_path = self._safe_resolve_file("raw", target_id, clean_name)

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
        clean_name = dataset_name if dataset_name.endswith(".csv") else f"{dataset_name}.csv"
        file_path = self._safe_resolve_file("processed", target_id, clean_name)
        return self._write_data_and_metadata(file_path, df, metadata)

    def load_processed_data(self, target_id: str, dataset_name: str) -> pd.DataFrame:
        """Load cleaned compound data."""
        clean_name = dataset_name if dataset_name.endswith(".csv") else f"{dataset_name}.csv"
        file_path = self._safe_resolve_file("processed", target_id, clean_name)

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
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = self._safe_resolve_file("fingerprints", target_id, clean_name)
        return self._write_data_and_metadata(file_path, df, metadata)

    def load_fingerprints(self, target_id: str, name: str) -> pd.DataFrame:
        """Load molecular fingerprints."""
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = self._safe_resolve_file("fingerprints", target_id, clean_name)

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
        clean_name = run_id if run_id.endswith(".csv") else f"{run_id}.csv"
        file_path = self._safe_resolve_file("predictions", target_id, clean_name)
        return self._write_data_and_metadata(file_path, df, metadata)

    def load_predictions(self, target_id: str, run_id: str) -> pd.DataFrame:
        """Load compound predictions."""
        clean_name = run_id if run_id.endswith(".csv") else f"{run_id}.csv"
        file_path = self._safe_resolve_file("predictions", target_id, clean_name)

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

        files = [
            f.stem
            for f in target_dir.glob("*.csv")
            if not f.name.startswith(".") and not f.name.endswith(".tmp")
        ]
        return sorted(files)

    def exists(self, data_type: str, target_id: str, name: str) -> bool:
        """Check if an item exists."""
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = self._safe_resolve_file(data_type, target_id, clean_name)
        return file_path.exists()

    def load_metadata(self, data_type: str, target_id: str, name: str) -> Dict[str, Any]:
        """Load the JSON metadata associated with a dataset or item."""
        clean_name = name if name.endswith(".csv") else f"{name}.csv"
        file_path = self._safe_resolve_file(data_type, target_id, clean_name)
        meta_path = file_path.with_suffix(".meta.json")

        if not meta_path.exists():
            return {}

        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
