"""
Base Storage Adapter Interface.

Defines the contract for persisting and retrieving datasets, fingerprints,
and prediction results across the DrugAffinity platform.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd


class BaseStorageAdapter(ABC):
    """
    Abstract interface for DrugAffinity storage adapters.
    
    Any storage backend (Phase 1 CSV files, or future MongoDB) must implement
    these methods to ensure complete decoupling from scientific and ML modules.
    """

    @abstractmethod
    def load_raw_data(self, target_id: str, filename: str) -> pd.DataFrame:
        """
        Load an immutable raw dataset file into a Pandas DataFrame.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            filename: Name of the raw CSV file (e.g. 'EGFR_compounds_ea055ef.csv').

        Returns:
            pd.DataFrame: Loaded tabular data.

        Raises:
            FileNotFoundError: If the raw dataset does not exist.
        """
        pass

    @abstractmethod
    def save_raw_data(
        self,
        target_id: str,
        filename: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Store a raw dataset file for initial seeding or upload.
        Raw files are immutable; attempting to overwrite an existing file MUST raise FileExistsError.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            filename: Target filename.
            df: Raw tabular data.
            metadata: Optional provenance dictionary.

        Returns:
            Path: Path or URI of stored raw file.

        Raises:
            FileExistsError: If file already exists, enforcing raw data immutability.
        """
        pass

    @abstractmethod
    def save_processed_data(
        self,
        target_id: str,
        dataset_name: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save cleaned and standardized compound data.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            dataset_name: Dataset name or version identifier.
            df: Standardized DataFrame.
            metadata: Cleaning logs and processing parameters.

        Returns:
            Path: Stored file path or URI.
        """
        pass

    @abstractmethod
    def load_processed_data(self, target_id: str, dataset_name: str) -> pd.DataFrame:
        """
        Load cleaned and standardized compound data.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            dataset_name: Dataset name or version identifier.

        Returns:
            pd.DataFrame: Standardized compound DataFrame.

        Raises:
            FileNotFoundError: If dataset does not exist.
        """
        pass

    @abstractmethod
    def save_fingerprints(
        self,
        target_id: str,
        name: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save calculated molecular fingerprints linked to compound IDs and SMILES.

        Args:
            target_id: Target identifier (e.g. 'egfr').
            name: Fingerprint run name or identifier.
            df: DataFrame containing compound IDs, SMILES, and fingerprint vectors.
            metadata: Fingerprint generator settings (radius, nBits).

        Returns:
            Path: Stored path or URI.
        """
        pass

    @abstractmethod
    def load_fingerprints(self, target_id: str, name: str) -> pd.DataFrame:
        """
        Load molecular fingerprints for a given target.

        Args:
            target_id: Target identifier.
            name: Fingerprint run identifier.

        Returns:
            pd.DataFrame: Fingerprint DataFrame.

        Raises:
            FileNotFoundError: If fingerprints do not exist.
        """
        pass

    @abstractmethod
    def save_predictions(
        self,
        target_id: str,
        run_id: str,
        df: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save ranked compound prediction results.

        Args:
            target_id: Target identifier.
            run_id: Unique prediction run identifier.
            df: Ranked prediction DataFrame.
            metadata: Model version, metrics, and parameters.

        Returns:
            Path: Stored path or URI.
        """
        pass

    @abstractmethod
    def load_predictions(self, target_id: str, run_id: str) -> pd.DataFrame:
        """
        Load compound prediction results.

        Args:
            target_id: Target identifier.
            run_id: Prediction run identifier.

        Returns:
            pd.DataFrame: Prediction DataFrame.

        Raises:
            FileNotFoundError: If prediction run does not exist.
        """
        pass

    @abstractmethod
    def list_datasets(self, target_id: str, data_type: str = "processed") -> List[str]:
        """
        List available datasets for a target.

        Args:
            target_id: Target identifier.
            data_type: 'raw', 'processed', 'fingerprints', or 'predictions'.

        Returns:
            List[str]: Names/identifiers of stored datasets.
        """
        pass

    @abstractmethod
    def exists(self, data_type: str, target_id: str, name: str) -> bool:
        """
        Check whether an entry exists in storage.

        Args:
            data_type: 'raw', 'processed', 'fingerprints', or 'predictions'.
            target_id: Target identifier.
            name: Name or filename.

        Returns:
            bool: True if entry exists, False otherwise.
        """
        pass

    @abstractmethod
    def load_metadata(self, data_type: str, target_id: str, name: str) -> Dict[str, Any]:
        """
        Load metadata dictionary associated with a stored item.

        Args:
            data_type: 'raw', 'processed', 'fingerprints', or 'predictions'.
            target_id: Target identifier.
            name: Item identifier.

        Returns:
            Dict[str, Any]: Metadata dictionary.
        """
        pass
