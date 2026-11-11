"""
Unit tests for DrugAffinity Storage Abstraction Layer (CSVStorageAdapter).
Verifies:
- Raw data immutability (cannot overwrite existing raw data)
- Round-trip save and load for raw, processed, fingerprints, and predictions
- Metadata persistence
- Error handling for missing files and invalid data types
- Atomic file write safety
"""

import json
from pathlib import Path
import pandas as pd
import pytest

from backend.storage.csv_adapter import CSVStorageAdapter


@pytest.fixture
def temp_storage(tmp_path: Path) -> CSVStorageAdapter:
    """Fixture providing a CSVStorageAdapter rooted in an isolated temporary directory."""
    return CSVStorageAdapter(base_dir=tmp_path / "test_data")


@pytest.fixture
def sample_compound_df() -> pd.DataFrame:
    """Sample bioactivity DataFrame mimicking ChEMBL compound data."""
    return pd.DataFrame({
        "molecule_chembl_id": ["CHEMBL1", "CHEMBL2", "CHEMBL3"],
        "smiles": ["c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC"],
        "IC50": [12.5, 450.0, 1200.0],
        "units": ["nM", "nM", "nM"],
        "pIC50": [7.903, 6.347, 5.921],
    })


class TestCSVStorageAdapter:
    def test_initialization_creates_base_directories(self, temp_storage: CSVStorageAdapter):
        """Adapter must automatically create raw, processed, fingerprints, and predictions roots."""
        for dtype in ["raw", "processed", "fingerprints", "predictions"]:
            assert (temp_storage.base_dir / dtype).is_dir()

    def test_raw_data_save_and_load(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Raw dataset can be saved and accurately loaded back."""
        saved_path = temp_storage.save_raw_data(
            target_id="egfr",
            filename="EGFR_test.csv",
            df=sample_compound_df,
            metadata={"source": "TeachOpenCADD", "count": 3},
        )
        assert saved_path.exists()

        # Load back and verify equality
        loaded_df = temp_storage.load_raw_data("egfr", "EGFR_test.csv")
        assert len(loaded_df) == 3
        assert list(loaded_df.columns) == list(sample_compound_df.columns)
        assert loaded_df["molecule_chembl_id"].tolist() == ["CHEMBL1", "CHEMBL2", "CHEMBL3"]

        # Verify metadata
        meta = temp_storage.load_metadata("raw", "egfr", "EGFR_test")
        assert meta["source"] == "TeachOpenCADD"
        assert meta["count"] == 3

    def test_raw_data_immutability_enforced(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """CRITICAL: Attempting to overwrite an existing raw file MUST raise FileExistsError."""
        temp_storage.save_raw_data(
            target_id="egfr", filename="EGFR_immutable.csv", df=sample_compound_df
        )

        modified_df = sample_compound_df.copy()
        modified_df["IC50"] = [999.0, 999.0, 999.0]

        with pytest.raises(FileExistsError) as exc_info:
            temp_storage.save_raw_data(
                target_id="egfr", filename="EGFR_immutable.csv", df=modified_df
            )
        assert "Raw data is immutable and cannot be overwritten" in str(exc_info.value)

        # Confirm original data was NOT altered
        persisted_df = temp_storage.load_raw_data("egfr", "EGFR_immutable.csv")
        assert persisted_df["IC50"].iloc[0] == 12.5

    def test_raw_data_missing_file_raises_error(self, temp_storage: CSVStorageAdapter):
        """Loading a non-existent raw file must raise FileNotFoundError with a clear message."""
        with pytest.raises(FileNotFoundError) as exc_info:
            temp_storage.load_raw_data("egfr", "non_existent_file.csv")
        assert "Raw dataset not found" in str(exc_info.value)

    def test_processed_data_save_load_and_overwrite(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Processed data can be saved, updated (pipeline re-runs), and loaded."""
        temp_storage.save_processed_data(
            target_id="egfr",
            dataset_name="egfr_cleaned_v1",
            df=sample_compound_df,
            metadata={"step": "standardization", "valid_count": 3},
        )

        loaded_df = temp_storage.load_processed_data("egfr", "egfr_cleaned_v1")
        assert len(loaded_df) == 3

        meta = temp_storage.load_metadata("processed", "egfr", "egfr_cleaned_v1")
        assert meta["step"] == "standardization"

        # Overwrite processed data is permitted for pipeline updates
        updated_df = sample_compound_df.iloc[:2]
        temp_storage.save_processed_data(
            target_id="egfr", dataset_name="egfr_cleaned_v1", df=updated_df
        )
        reloaded_df = temp_storage.load_processed_data("egfr", "egfr_cleaned_v1")
        assert len(reloaded_df) == 2

    def test_processed_data_missing_file_raises_error(self, temp_storage: CSVStorageAdapter):
        """Loading non-existent processed data must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError) as exc_info:
            temp_storage.load_processed_data("egfr", "missing_dataset")
        assert "Processed dataset not found" in str(exc_info.value)

    def test_fingerprints_save_and_load(self, temp_storage: CSVStorageAdapter):
        """Fingerprints DataFrame with bit representations can be saved and loaded."""
        fp_df = pd.DataFrame({
            "compound_id": ["CHEMBL1", "CHEMBL2"],
            "canonical_smiles": ["c1ccccc1", "CCN(CC)CC"],
            "fingerprint_bits": ["00101010...", "11000101..."],
        })

        temp_storage.save_fingerprints(
            target_id="egfr",
            name="egfr_ecfp4",
            df=fp_df,
            metadata={"radius": 2, "nBits": 2048},
        )

        loaded_fp = temp_storage.load_fingerprints("egfr", "egfr_ecfp4")
        assert len(loaded_fp) == 2
        assert "fingerprint_bits" in loaded_fp.columns

        meta = temp_storage.load_metadata("fingerprints", "egfr", "egfr_ecfp4")
        assert meta["radius"] == 2
        assert meta["nBits"] == 2048

    def test_predictions_save_and_load(self, temp_storage: CSVStorageAdapter):
        """Model predictions can be saved and loaded."""
        pred_df = pd.DataFrame({
            "compound_id": ["CANDIDATE_1"],
            "smiles": ["CC(=O)Nc1ccc(O)cc1"],
            "predicted_pIC50": [6.85],
            "estimated_IC50_nM": [141.25],
            "tanimoto_similarity": [0.62],
        })

        temp_storage.save_predictions(
            target_id="egfr",
            run_id="run_20261111_001",
            df=pred_df,
            metadata={"model": "RandomForestRegressor", "n_estimators": 100},
        )

        loaded_pred = temp_storage.load_predictions("egfr", "run_20261111_001")
        assert len(loaded_pred) == 1
        assert loaded_pred["predicted_pIC50"].iloc[0] == 6.85
        assert loaded_pred["estimated_IC50_nM"].iloc[0] == 141.25

    def test_list_datasets_and_exists(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Listing datasets and checking existence must return correct status."""
        assert temp_storage.list_datasets("egfr", "processed") == []
        assert not temp_storage.exists("processed", "egfr", "ds_alpha")

        temp_storage.save_processed_data("egfr", "ds_alpha", sample_compound_df)
        temp_storage.save_processed_data("egfr", "ds_beta", sample_compound_df)

        available = temp_storage.list_datasets("egfr", "processed")
        assert available == ["ds_alpha", "ds_beta"]
        assert temp_storage.exists("processed", "egfr", "ds_alpha")
        assert temp_storage.exists("processed", "egfr", "ds_alpha.csv")
        assert not temp_storage.exists("processed", "egfr", "ds_gamma")

    def test_invalid_data_type_raises_value_error(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Invalid data_type must raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            temp_storage.list_datasets("egfr", "invalid_type")
        assert "Invalid data_type" in str(exc_info.value)

    def test_atomic_write_leaves_no_temporary_files(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Atomic write must clean up temporary files upon success."""
        temp_storage.save_processed_data("egfr", "atomic_test", sample_compound_df)
        target_dir = temp_storage.base_dir / "processed" / "egfr"
        tmp_files = list(target_dir.glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_path_traversal_prevention(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame
    ):
        """Storage must reject paths attempting to escape target directory."""
        with pytest.raises(ValueError) as exc_info:
            temp_storage.save_processed_data(
                target_id="../malicious", dataset_name="hack", df=sample_compound_df
            )
        assert "escape" in str(exc_info.value).lower()

        with pytest.raises(ValueError) as exc_info2:
            temp_storage.save_processed_data(
                target_id="egfr", dataset_name="../../outside", df=sample_compound_df
            )
        assert "outside" in str(exc_info2.value).lower() or "escape" in str(exc_info2.value).lower()

    def test_metadata_write_failure_rolls_back_csv(
        self, temp_storage: CSVStorageAdapter, sample_compound_df: pd.DataFrame, monkeypatch
    ):
        """If metadata serialization fails, CSV write must be rolled back to avoid inconsistent state."""
        # Monkeypatch _atomic_write_json to simulate failure
        def failing_write_json(*args, **kwargs):
            raise IOError("Simulated metadata write failure")

        monkeypatch.setattr(temp_storage, "_atomic_write_json", failing_write_json)

        with pytest.raises(IOError):
            temp_storage.save_processed_data(
                target_id="egfr",
                dataset_name="inconsistent_test",
                df=sample_compound_df,
                metadata={"test": "data"},
            )

        # The CSV file should have been rolled back / unlinked
        assert not temp_storage.exists("processed", "egfr", "inconsistent_test")


