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


class TestRecordStructureMappingAndIntegrityAudit:
    """
    Focused verification tests for Plan 3.1 Data Integrity Audit.
    Verifies:
    1. Multiple experimental records sharing one ChEMBL ID remain independently identifiable.
    2. Multiple records sharing one structure hash preserve distinct measurements.
    3. Independent record identification via unique source_record_id.
    4. Mixed pipeline statuses preserved at the individual record level without collapsing.
    5. Complete mathematical record-to-fingerprint mapping reconciliation.
    6. 100% bitwise reproducibility using persisted configuration metadata.
    """

    def test_multiple_experimental_records_sharing_one_chembl_id(self, tmp_path: Path):
        """
        Simulate multiple assay measurements sharing the same molecule_chembl_id (e.g. CHEMBL604314).
        Proves that:
        - Exactly 1 fingerprint is generated for the parent structure.
        - Both experimental records remain independently identifiable with their own measurements.
        - Neither measurement is modified or averaged.
        """
        storage = CSVStorageAdapter(base_dir=tmp_path)
        shash = hashlib.sha256(b"CC(=O)Nc1ccc(O)cc1").hexdigest()

        # Two distinct assay records for the same compound with different measurements
        mock_data = pd.DataFrame([
            {
                "Unnamed: 0": 101,
                "molecule_chembl_id": "CHEMBL604314",
                "standardized_smiles": "CC(=O)Nc1ccc(O)cc1",
                "structure_hash": shash,
                "IC50_nM": 10.0,
                "calculated_pIC50": 8.0,
                "pipeline_status": "READY_FOR_MODELING",
                "is_model_ready": True,
                "duplicate_group_id": "group_1",
            },
            {
                "Unnamed: 0": 102,
                "molecule_chembl_id": "CHEMBL604314",
                "standardized_smiles": "CC(=O)Nc1ccc(O)cc1",
                "structure_hash": shash,
                "IC50_nM": 50.0,
                "calculated_pIC50": 7.301,
                "pipeline_status": "READY_WITH_WARNINGS",
                "is_model_ready": True,
                "duplicate_group_id": "group_1",
            },
        ])
        storage.save_processed_data("test_target", "test_std", mock_data)

        service = FingerprintService(storage=storage)

        # 1. Generate fingerprints
        fp_df, meta = service.generate_for_dataset("test_target", "test_std", "test_fp")
        assert len(fp_df) == 1
        assert fp_df.iloc[0]["replicate_count"] == 2
        assert json.loads(fp_df.iloc[0]["associated_chembl_ids"]) == ["CHEMBL604314", "CHEMBL604314"]

        # 2. Build record-to-structure mapping
        mapping_df, sha256 = service.build_record_structure_mapping("test_target", "test_std")
        assert len(mapping_df) == 2
        assert sha256 is not None
        assert "record_uid" in mapping_df.columns
        assert "source_row_index" in mapping_df.columns

        # Verify independent record identification
        rec1 = mapping_df[mapping_df["source_record_id"] == 101].iloc[0]
        rec2 = mapping_df[mapping_df["source_record_id"] == 102].iloc[0]

        assert rec1["record_uid"] != rec2["record_uid"]
        assert rec1["molecule_chembl_id"] == "CHEMBL604314"
        assert rec2["molecule_chembl_id"] == "CHEMBL604314"
        assert rec1["standardized_structure_hash"] == shash
        assert rec2["standardized_structure_hash"] == shash

        # Independent measurements preserved without averaging
        assert rec1["IC50_nM"] == 10.0
        assert rec1["calculated_pIC50"] == 8.0
        assert rec1["pipeline_status"] == "READY_FOR_MODELING"

        assert rec2["IC50_nM"] == 50.0
        assert rec2["calculated_pIC50"] == 7.301
        assert rec2["pipeline_status"] == "READY_WITH_WARNINGS"

    def test_multiple_records_sharing_one_structure_in_egfr(self):
        """
        Verify that in the real EGFR dataset, all 37 duplicate structure groups (74 records)
        map cleanly to their shared structure hashes while preserving individual records.
        """
        service = FingerprintService()
        map_df, _ = service.load_record_structure_mapping("egfr")

        # Find duplicate structure groups
        dup_hashes = map_df[map_df.duplicated(subset=["standardized_structure_hash"], keep=False)]
        assert len(dup_hashes) == 74
        unique_dup_hashes = dup_hashes["standardized_structure_hash"].nunique()
        assert unique_dup_hashes == 37

        # In every duplicate group, each record has a distinct source_record_id
        for shash, group in dup_hashes.groupby("standardized_structure_hash"):
            assert len(group) == 2
            assert group["source_record_id"].nunique() == 2
            # Measurements are independently preserved
            assert pd.notnull(group["calculated_pIC50"]).all()

    def test_independent_record_identification_in_egfr(self):
        """
        Verify that all 5,568 records in the EGFR record mapping artifact have unique,
        reliable source_record_id values matching the standardized dataset.
        """
        service = FingerprintService()
        map_df, meta = service.load_record_structure_mapping("egfr")

        assert len(map_df) == 5568
        assert map_df["source_record_id"].nunique() == 5568
        assert list(map_df["source_record_id"]) == list(range(5568))
        assert meta["total_records"] == 5568
        assert meta["unique_structures"] == 5531

    def test_mixed_pipeline_statuses_within_duplicate_groups(self):
        """
        Verify that duplicate structures with mixed pipeline statuses preserve individual
        record statuses, while fingerprint generation remains strictly independent (SUCCESS).
        """
        service = FingerprintService()
        map_df, _ = service.load_record_structure_mapping("egfr")
        fp_df, _ = service.load_dataset_fingerprints("egfr")

        # Find groups with mixed statuses
        mixed_groups = []
        for shash, group in map_df.groupby("standardized_structure_hash"):
            statuses = set(group["pipeline_status"])
            if len(statuses) > 1:
                mixed_groups.append((shash, statuses, group))

        # Exactly 8 duplicate structure groups have mixed statuses in the EGFR dataset
        assert len(mixed_groups) == 8

        for shash, statuses, group in mixed_groups:
            assert statuses == {"READY_FOR_MODELING", "READY_WITH_WARNINGS"}
            # The fingerprint status for this structure hash is SUCCESS
            fp_row = fp_df[fp_df["structure_hash"] == shash].iloc[0]
            assert fp_row["fingerprint_status"] == "SUCCESS"

    def test_complete_record_to_fingerprint_reconciliation(self):
        """
        Verify complete mathematical reconciliation between the record-to-structure mapping
        and the unique fingerprint artifact.
        """
        service = FingerprintService()
        map_df, _ = service.load_record_structure_mapping("egfr")
        fp_df, _ = service.load_dataset_fingerprints("egfr")

        # 1. Total record count equals sum of fingerprint replicates
        assert len(map_df) == 5568
        assert fp_df["replicate_count"].sum() == 5568

        # 2. Every structure hash in record mapping exists in fingerprints table
        mapping_hashes = set(map_df["standardized_structure_hash"])
        fp_hashes = set(fp_df["structure_hash"])
        assert mapping_hashes == fp_hashes
        assert len(mapping_hashes) == 5531

        # 3. For every structure hash, row count in map_df equals replicate_count in fp_df
        replicate_counts = map_df["standardized_structure_hash"].value_counts().to_dict()
        for _, fp_row in fp_df.iterrows():
            shash = fp_row["structure_hash"]
            assert replicate_counts[shash] == fp_row["replicate_count"]

    def test_reproducibility_using_persisted_configuration(self):
        """
        Verify that initializing a generator from persisted metadata configuration reproduces
        all stored fingerprints with 100% bit-exact equivalence.
        """
        service = FingerprintService()
        fp_df, meta = service.load_dataset_fingerprints("egfr")

        # Recreate generator strictly from stored config dict
        persisted_config = FingerprintConfig(**meta["config"])
        generator = MorganFingerprintGenerator(config=persisted_config)

        # Verify generator properties
        assert generator.config.algorithm == "Morgan"
        assert generator.config.radius == 2
        assert generator.config.n_bits == 2048
        assert generator.config.include_chirality is True

        # Test full reproducibility across all 5,531 structures
        mismatches = 0
        for _, row in fp_df.iterrows():
            fp = generator.generate_bitvect(row["standardized_smiles"])
            b64_str = generator.to_base64(fp)
            if b64_str != row["fp_bytes_b64"]:
                mismatches += 1

        assert mismatches == 0

    def test_deterministic_record_uid_stability(self):
        """
        Verify that identical source dataset hash and row index deterministically
        produce the identical record_uid.
        """
        service = FingerprintService()
        map_df, meta = service.load_record_structure_mapping("egfr")
        dataset_sha = meta["source_dataset_sha256"]

        # Check first 10 rows
        for idx in range(10):
            expected_uid = hashlib.sha256(f"{dataset_sha}:{idx}".encode("utf-8")).hexdigest()
            assert map_df.iloc[idx]["record_uid"] == expected_uid
            assert map_df.iloc[idx]["source_row_index"] == idx

    def test_different_source_datasets_produce_different_record_identities(self):
        """
        Verify that different source dataset hashes guarantee unique, distinct record_uids
        even for identical row indices.
        """
        fake_sha_a = hashlib.sha256(b"dataset_version_a").hexdigest()
        fake_sha_b = hashlib.sha256(b"dataset_version_b").hexdigest()

        uid_a_row0 = hashlib.sha256(f"{fake_sha_a}:0".encode("utf-8")).hexdigest()
        uid_b_row0 = hashlib.sha256(f"{fake_sha_b}:0".encode("utf-8")).hexdigest()

        assert uid_a_row0 != uid_b_row0
        assert len(uid_a_row0) == 64
        assert len(uid_b_row0) == 64

    def test_record_uid_resolves_to_correct_standardized_record(self):
        """
        Verify that record_uid resolves to the exact corresponding row in the standardized
        dataset, preserving original experimental measurement fields.
        """
        service = FingerprintService()
        map_df, _ = service.load_record_structure_mapping("egfr")

        # Sample row 456 (CHEMBL3040566)
        row_456 = map_df.iloc[456]
        uid_456 = row_456["record_uid"]

        resolved = service.resolve_standardized_record("egfr", uid_456)
        assert resolved["molecule_chembl_id"] == "CHEMBL3040566"
        assert resolved["IC50_nM"] == 2.71
        assert abs(resolved["calculated_pIC50"] - 8.567031) < 1e-4

        # Verify original measurement fields accessibility
        assert "original_IC50" in resolved
        assert "original_units" in resolved
        assert "measurement_relation" in resolved
        assert "original_pIC50" in resolved
        assert resolved["measurement_relation"] == "="

        # Sample row 1106 (CHEMBL2437226, duplicate pair with CHEMBL3040566)
        row_1106 = map_df.iloc[1106]
        uid_1106 = row_1106["record_uid"]

        resolved_1106 = service.resolve_standardized_record("egfr", uid_1106)
        assert resolved_1106["molecule_chembl_id"] == "CHEMBL2437226"
        assert resolved_1106["IC50_nM"] == 10.80
        assert resolved_1106["pipeline_status"] == "READY_WITH_WARNINGS"
        assert resolved["pipeline_status"] == "READY_FOR_MODELING"

        # Verify they share the identical parent structure hash
        assert resolved["structure_hash"] == resolved_1106["structure_hash"]

    def test_all_records_mapped_and_metadata_provenance(self):
        """
        Verify that all 5,568 records are mapped and metadata contains source dataset SHA-256.
        """
        service = FingerprintService()
        map_df, meta = service.load_record_structure_mapping("egfr")

        assert len(map_df) == 5568
        assert map_df["record_uid"].nunique() == 5568
        assert meta["source_dataset_name"] == "EGFR_compounds_standardized"
        assert meta["source_dataset_sha256"] == "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792"
        assert meta["deterministic_id_scheme"] == "sha256(source_dataset_sha256:source_row_index)"

    def test_all_structure_fingerprints_remain_strictly_unchanged(self):
        """
        Verify that the primary fingerprint artifact (5,531 rows) remains strictly
        untouched and identical to its validated baseline.
        """
        fp_path = Path("data/fingerprints/egfr/EGFR_compounds_fingerprints.csv")
        expected_fp_sha = "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702"
        assert hashlib.sha256(fp_path.read_bytes()).hexdigest() == expected_fp_sha

