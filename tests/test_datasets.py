"""
Unit tests for DrugAffinity Dataset Management & Ingestion (backend/datasets/).
Verifies:
- Accurate profiling of actual EGFR_compounds.csv (5568 compounds)
- RDKit structure validity check
- pIC50 mathematical consistency check (pIC50 = 9 - log10(IC50_nM))
- Missing column rejection
- Missing file error handling
- Zero modification to raw files (hash immutability test)
- Persistence of ingestion reports outside data/raw
"""

import hashlib
from pathlib import Path
import pandas as pd
import pytest

from backend.datasets.manager import DatasetManager, DatasetValidationError
from backend.storage.csv_adapter import CSVStorageAdapter


@pytest.fixture
def dataset_manager() -> DatasetManager:
    """DatasetManager using the project root storage adapter."""
    return DatasetManager()


@pytest.fixture
def isolated_manager(tmp_path: Path) -> DatasetManager:
    """DatasetManager using an isolated temporary directory."""
    storage = CSVStorageAdapter(base_dir=tmp_path / "data")
    return DatasetManager(storage=storage)


class TestDatasetManagerWithActualData:
    def test_inspect_actual_egfr_compounds_csv(self, dataset_manager: DatasetManager):
        """Profile the real user-provided EGFR_compounds.csv in data/raw/egfr/."""
        profile = dataset_manager.inspect_raw_dataset(
            target_id="egfr", filename="EGFR_compounds.csv"
        )

        assert profile.target_id == "egfr"
        assert profile.filename == "EGFR_compounds.csv"
        assert profile.total_records == 5568
        assert profile.unique_compounds == 5568
        assert profile.duplicate_compound_ids == 0
        assert profile.units == ["nM"]
        assert profile.valid_rdkit_molecules == 5568
        assert profile.invalid_rdkit_molecules == 0
        assert profile.pic50_consistency_matches == 5568
        assert profile.is_valid is True
        assert profile.missing_values["smiles"] == 0
        assert profile.missing_values["pIC50"] == 0
        assert profile.missing_values["IC50"] == 0

    def test_raw_csv_immutability_proven_by_sha256(self, dataset_manager: DatasetManager):
        """CRITICAL: Compute SHA256 before and after ingestion to prove raw file is untouched."""
        raw_file = Path("data/raw/egfr/EGFR_compounds.csv")
        assert raw_file.exists()

        sha256_before = hashlib.sha256(raw_file.read_bytes()).hexdigest()

        # Ingest the dataset
        profile = dataset_manager.ingest_dataset(
            target_id="egfr", filename="EGFR_compounds.csv"
        )
        assert profile.is_valid is True

        sha256_after = hashlib.sha256(raw_file.read_bytes()).hexdigest()
        assert sha256_before == sha256_after, "Raw CSV file was altered during ingestion!"

        # Verify report was saved in processed/ (outside data/raw)
        report_file = Path("data/processed/egfr/EGFR_compounds_profile.json")
        assert report_file.exists()
        assert report_file.is_file()


class TestDatasetValidationEdgeCases:
    def test_missing_required_columns_rejected(self, isolated_manager: DatasetManager):
        """Datasets lacking any required column must raise DatasetValidationError."""
        bad_df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL1"],
            "IC50": [10.0],
            # 'smiles' missing
            "units": ["nM"],
            "pIC50": [8.0],
        })
        isolated_manager.storage.save_raw_data("egfr", "bad_cols.csv", bad_df)

        with pytest.raises(DatasetValidationError) as exc_info:
            isolated_manager.inspect_raw_dataset("egfr", "bad_cols.csv")
        assert "missing required columns" in str(exc_info.value)
        assert "smiles" in str(exc_info.value)

    def test_missing_raw_file_raises_filenotfound(self, isolated_manager: DatasetManager):
        """Querying non-existent file must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            isolated_manager.inspect_raw_dataset("egfr", "non_existent.csv")

    def test_dataset_with_invalid_smiles_flagged(self, isolated_manager: DatasetManager):
        """Invalid chemical SMILES are detected by RDKit and flagged in the profile."""
        mixed_df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL1", "CHEMBL2"],
            "smiles": ["c1ccccc1", "NOT_A_VALID_SMILES_STRING!!!"],
            "IC50": [10.0, 50.0],
            "units": ["nM", "nM"],
            "pIC50": [8.0, 7.3],
        })
        isolated_manager.storage.save_raw_data("egfr", "mixed_smiles.csv", mixed_df)

        profile = isolated_manager.inspect_raw_dataset("egfr", "mixed_smiles.csv")
        assert profile.total_records == 2
        assert profile.valid_rdkit_molecules == 1
        assert profile.invalid_rdkit_molecules == 1
        assert profile.is_valid is False
