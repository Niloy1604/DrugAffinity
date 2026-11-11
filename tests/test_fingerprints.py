"""
Comprehensive Unit and Integration Tests for Molecular Fingerprint Generation Engine.

Verifies:
1. Morgan fingerprint generation (ECFP4 / 2048-bit).
2. Correct radius and bit count.
3. Deterministic fingerprint generation.
4. Identical structures producing identical fingerprints.
5. Different structures producing appropriate distinct representations.
6. Stereochemical distinctions being preserved (chiral R/S and geometric E/Z).
7. Invalid and missing SMILES handling.
8. Duplicate structure deduplication and record mapping.
9. Lossless Base64 and NumPy roundtrip serialization.
10. Fingerprint storage and retrieval via CSVStorageAdapter.
11. Reconstruction of bit vectors by structure hash and NumPy feature matrix generation.
12. Reconciliation with actual EGFR dataset (5,568 records -> 5,531 unique fingerprints).
13. Strict immutability of raw and processed dataset files.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs

from backend.cheminformatics.fingerprints import (
    FingerprintService,
    MorganFingerprintGenerator,
)
from backend.cheminformatics.models import FingerprintConfig
from backend.storage.csv_adapter import CSVStorageAdapter


class TestMorganFingerprintGeneratorUnit:
    """Unit tests for the MorganFingerprintGenerator class using small synthetic molecules."""

    def test_default_configuration(self):
        """Generator defaults to 2048-bit ECFP4 with chirality enabled."""
        gen = MorganFingerprintGenerator()
        assert gen.config.algorithm == "Morgan"
        assert gen.config.sub_type == "ECFP4"
        assert gen.config.radius == 2
        assert gen.config.n_bits == 2048
        assert gen.config.include_chirality is True
        assert gen.config.toolkit == "RDKit"
        assert gen.config.rdkit_version != ""

    def test_bitvect_generation_and_length(self):
        """Generated fingerprint is an ExplicitBitVect of exact length 2048."""
        gen = MorganFingerprintGenerator()
        fp = gen.generate_bitvect("CCO")
        assert isinstance(fp, DataStructs.ExplicitBitVect)
        assert len(fp) == 2048
        assert fp.GetNumOnBits() > 0

    def test_deterministic_fingerprint_generation(self):
        """Repeated generation on the same molecule produces identical bit vectors."""
        gen = MorganFingerprintGenerator()
        fp1 = gen.generate_bitvect("CC(=O)Oc1ccccc1C(=O)O")  # Aspirin
        fp2 = gen.generate_bitvect("CC(=O)Oc1ccccc1C(=O)O")
        assert fp1 == fp2
        assert list(fp1.GetOnBits()) == list(fp2.GetOnBits())

    def test_identical_structures_produce_identical_fingerprints(self):
        """Molecules with equivalent chemical structures produce identical fingerprints."""
        gen = MorganFingerprintGenerator()
        # Ethanol represented differently
        fp1 = gen.generate_bitvect("CCO")
        fp2 = gen.generate_bitvect("OCC")
        assert fp1 == fp2
        assert DataStructs.TanimotoSimilarity(fp1, fp2) == 1.0

    def test_different_structures_produce_distinct_fingerprints(self):
        """Distinct chemical scaffolds produce distinct bit vectors with Tanimoto < 1.0."""
        gen = MorganFingerprintGenerator()
        fp_ethanol = gen.generate_bitvect("CCO")
        fp_benzene = gen.generate_bitvect("c1ccccc1")
        fp_aspirin = gen.generate_bitvect("CC(=O)Oc1ccccc1C(=O)O")

        assert fp_ethanol != fp_benzene
        assert fp_benzene != fp_aspirin
        assert DataStructs.TanimotoSimilarity(fp_ethanol, fp_benzene) < 0.5
        assert DataStructs.TanimotoSimilarity(fp_benzene, fp_aspirin) < 0.5

    def test_stereochemical_distinctions_preserved(self):
        """Chiral enantiomers and E/Z geometric isomers produce distinct fingerprints."""
        gen = MorganFingerprintGenerator()

        # 1. Tetrahedral chirality: (R)-lactic acid vs (S)-lactic acid
        fp_r = gen.generate_bitvect("C[C@@H](O)C(=O)O")
        fp_s = gen.generate_bitvect("C[C@H](O)C(=O)O")
        fp_flat = gen.generate_bitvect("CC(O)C(=O)O")

        assert fp_r != fp_s
        assert fp_r != fp_flat
        sim_rs = DataStructs.TanimotoSimilarity(fp_r, fp_s)
        assert 0.0 < sim_rs < 1.0

        # 2. Geometric stereochemistry: (E)-butene vs (Z)-butene
        fp_e = gen.generate_bitvect("C/C=C/C")
        fp_z = gen.generate_bitvect("C/C=C\\C")
        assert fp_e != fp_z
        sim_ez = DataStructs.TanimotoSimilarity(fp_e, fp_z)
        assert 0.0 < sim_ez < 1.0

    def test_invalid_smiles_handling(self):
        """Invalid SMILES string raises descriptive ValueError."""
        gen = MorganFingerprintGenerator()
        with pytest.raises(ValueError, match="failed to parse SMILES"):
            gen.generate_bitvect("INVALID_NOT_A_SMILES_123")

        # generate_result returns FAILED status gracefully
        res = gen.generate_result(
            structure_hash="dummy_hash",
            standardized_smiles="INVALID_NOT_A_SMILES_123",
        )
        assert res.status == "FAILED"
        assert res.bit_count_on == 0
        assert res.error_message is not None

    def test_missing_and_empty_smiles_handling(self):
        """Empty or whitespace-only SMILES raises ValueError."""
        gen = MorganFingerprintGenerator()
        with pytest.raises(ValueError, match="empty or whitespace"):
            gen.generate_bitvect("")
        with pytest.raises(ValueError, match="empty or whitespace"):
            gen.generate_bitvect("   ")

    def test_base64_roundtrip_lossless(self):
        """Base64 serialization restores exact native ExplicitBitVect with zero loss."""
        gen = MorganFingerprintGenerator()
        original_fp = gen.generate_bitvect("c1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC")
        b64 = gen.to_base64(original_fp)
        restored_fp = gen.from_base64(b64)

        assert original_fp == restored_fp
        assert DataStructs.TanimotoSimilarity(original_fp, restored_fp) == 1.0
        assert list(original_fp.GetOnBits()) == list(restored_fp.GetOnBits())

    def test_numpy_roundtrip(self):
        """Converting to and from NumPy array preserves active bits accurately."""
        gen = MorganFingerprintGenerator()
        fp = gen.generate_bitvect("CCO")
        arr = gen.to_numpy(fp)

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (2048,)
        assert arr.dtype == np.int8
        assert int(arr.sum()) == fp.GetNumOnBits()
        assert np.where(arr > 0)[0].tolist() == list(fp.GetOnBits())

        restored_fp = gen.from_numpy(arr)
        assert fp == restored_fp


class TestFingerprintServiceDeduplicationAndMapping:
    """Tests for FingerprintService dataset-level deduplication, mapping, and persistence."""

    def test_service_deduplication_on_synthetic_data(self, tmp_path: Path):
        """
        Service computes fingerprints once per unique structure_hash,
        mapping duplicate experimental records back to the single fingerprint.
        """
        storage = CSVStorageAdapter(base_dir=tmp_path)

        # Create mock processed dataset with 4 records but only 2 unique structures
        # Hash A has 3 replicate records; Hash B has 1 record
        hash_a = hashlib.sha256(b"CCO").hexdigest()
        hash_b = hashlib.sha256(b"c1ccccc1").hexdigest()

        mock_df = pd.DataFrame([
            {
                "molecule_chembl_id": "CHEMBL_1",
                "standardized_smiles": "CCO",
                "structure_hash": hash_a,
                "duplicate_group_id": "group_a",
            },
            {
                "molecule_chembl_id": "CHEMBL_2",
                "standardized_smiles": "CCO",
                "structure_hash": hash_a,
                "duplicate_group_id": "group_a",
            },
            {
                "molecule_chembl_id": "CHEMBL_3",
                "standardized_smiles": "CCO",
                "structure_hash": hash_a,
                "duplicate_group_id": "group_a",
            },
            {
                "molecule_chembl_id": "CHEMBL_4",
                "standardized_smiles": "c1ccccc1",
                "structure_hash": hash_b,
                "duplicate_group_id": None,
            },
        ])
        storage.save_processed_data("test_target", "test_dataset", mock_df)

        service = FingerprintService(storage=storage)
        fp_df, summary = service.generate_for_dataset(
            target_id="test_target",
            processed_dataset_name="test_dataset",
            output_name="test_fingerprints",
        )

        # 4 records -> 2 unique fingerprints
        assert len(fp_df) == 2
        assert summary["total_input_records"] == 4
        assert summary["unique_structures_fingerprinted"] == 2
        assert summary["duplicate_structure_groups_mapped"] == 1
        assert summary["failed_fingerprint_count"] == 0

        # Check replicate counts and mapping
        row_a = fp_df[fp_df["structure_hash"] == hash_a].iloc[0]
        assert row_a["replicate_count"] == 3
        chembl_ids_a = json.loads(row_a["associated_chembl_ids"])
        assert set(chembl_ids_a) == {"CHEMBL_1", "CHEMBL_2", "CHEMBL_3"}

        row_b = fp_df[fp_df["structure_hash"] == hash_b].iloc[0]
        assert row_b["replicate_count"] == 1
        chembl_ids_b = json.loads(row_b["associated_chembl_ids"])
        assert chembl_ids_b == ["CHEMBL_4"]

    def test_reconstruct_bitvect_by_hash_and_bitvect_map(self, tmp_path: Path):
        """Test retrieving individual reconstructed bit vectors and full in-memory map."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        hash_a = hashlib.sha256(b"CCO").hexdigest()
        mock_df = pd.DataFrame([{
            "molecule_chembl_id": "CHEMBL_1",
            "standardized_smiles": "CCO",
            "structure_hash": hash_a,
            "duplicate_group_id": None,
        }])
        storage.save_processed_data("test_target", "test_dataset", mock_df)

        service = FingerprintService(storage=storage)
        service.generate_for_dataset("test_target", "test_dataset", "test_fp")

        # Test single lookup
        fp = service.get_bitvect_by_hash("test_target", hash_a, "test_fp")
        assert fp is not None
        assert isinstance(fp, DataStructs.ExplicitBitVect)

        # Test full map
        fp_map = service.get_bitvect_map("test_target", "test_fp")
        assert len(fp_map) == 1
        assert hash_a in fp_map
        assert fp_map[hash_a] == fp

        # Test non-existent hash returns None
        assert service.get_bitvect_by_hash("test_target", "non_existent_hash", "test_fp") is None

    def test_get_numpy_matrix(self, tmp_path: Path):
        """Test unpacking stored fingerprints into 2D feature matrix."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        hashes = [hashlib.sha256(f"smi_{i}".encode()).hexdigest() for i in range(3)]
        smiles = ["CCO", "CCC", "CCCC"]
        mock_df = pd.DataFrame([
            {
                "molecule_chembl_id": f"CHEMBL_{i}",
                "standardized_smiles": smiles[i],
                "structure_hash": hashes[i],
                "duplicate_group_id": None,
            }
            for i in range(3)
        ])
        storage.save_processed_data("test_target", "test_dataset", mock_df)

        service = FingerprintService(storage=storage)
        service.generate_for_dataset("test_target", "test_dataset", "test_fp")

        matrix, ret_hashes = service.get_numpy_matrix("test_target", "test_fp")
        assert matrix.shape == (3, 2048)
        assert matrix.dtype == np.int8
        assert ret_hashes == hashes


class TestRealEGFRDatasetFingerprinting:
    """Integration tests verifying fingerprinting over the full real EGFR compound dataset."""

    def test_egfr_fingerprint_reconciliation_and_counts(self):
        """
        Verify that the 5,568 processed EGFR compound records reconcile exactly
        to 5,531 unique parent structure fingerprints with 37 duplicate groups.
        """
        service = FingerprintService()
        fp_df, meta = service.load_dataset_fingerprints("egfr", "EGFR_compounds_fingerprints")

        # Exact structure counts
        assert len(fp_df) == 5531
        assert meta["total_input_records"] == 5568
        assert meta["unique_structures_fingerprinted"] == 5531
        assert meta["duplicate_structure_groups_mapped"] == 37
        assert meta["failed_fingerprint_count"] == 0

        # Check configuration metadata
        config = meta["config"]
        assert config["algorithm"] == "Morgan"
        assert config["sub_type"] == "ECFP4"
        assert config["radius"] == 2
        assert config["n_bits"] == 2048
        assert config["include_chirality"] is True

        # Check all fingerprints are valid and successful
        assert (fp_df["fingerprint_status"] == "SUCCESS").all()
        assert (fp_df["bit_count_on"] > 0).all()

        # Verify duplicate structure accounting:
        # Sum of replicates across all unique structures must equal 5,568
        total_replicates = fp_df["replicate_count"].sum()
        assert total_replicates == 5568

        # Exactly 37 unique structures have replicate_count > 1
        multi_replicate_df = fp_df[fp_df["replicate_count"] > 1]
        assert len(multi_replicate_df) == 37
        assert multi_replicate_df["replicate_count"].sum() == 74  # 37 * 2 = 74

    def test_egfr_dataset_files_immutability(self):
        """Confirm that raw and processed datasets were not modified during fingerprint generation."""
        raw_path = Path("data/raw/egfr/EGFR_compounds.csv")
        proc_csv_path = Path("data/processed/egfr/EGFR_compounds_standardized.csv")
        proc_rep_path = Path("data/processed/egfr/EGFR_preprocessing_report.json")

        expected_raw_sha = "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016"
        expected_proc_csv_sha = "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792"
        expected_proc_rep_sha = "1bbf1fd31f521f85ab7516ef8af5d4cad18de67b0fad8291e2aa36cb01c5c364"

        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == expected_raw_sha
        assert hashlib.sha256(proc_csv_path.read_bytes()).hexdigest() == expected_proc_csv_sha
        assert hashlib.sha256(proc_rep_path.read_bytes()).hexdigest() == expected_proc_rep_sha
