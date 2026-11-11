"""
Comprehensive Unit and Integration Tests for Molecular Reference Similarity Screening Engine (Plan 3.2).

Verifies:
1. Reference molecule validation, empty SMILES rejection, syntax errors, and standardization.
2. Handling of tetrahedral and geometric stereochemistry (defined vs unspecified).
3. Fingerprint configuration compatibility checks and error handling.
4. Native RDKit Tanimoto similarity math: identical (1.0), disjoint (0.0), and [0.0, 1.0] range.
5. Deterministic ranking order with lexicographical structure_hash tie-breaking.
6. Full EGFR library screening against all 5,531 unique standardized structures.
7. Exact self-match detection (e.g., Gefitinib), score 1.0, and optional exclusion.
8. Top-K and minimum similarity threshold filtering.
9. Population score distribution statistics (min, max, mean, median, quartiles).
10. Un-averaged record-level resolution, duplicate groups, and preservation of mixed pipeline statuses.
11. Strict immutability of raw, standardized, and fingerprint artifacts.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs

from backend.cheminformatics.fingerprints import FingerprintService, MorganFingerprintGenerator
from backend.cheminformatics.models import (
    FingerprintConfig,
    IncompatibleFingerprintConfigError,
    ReferenceCompoundInput,
    ReferenceMoleculeValidationError,
    SimilaritySearchConfig,
)
from backend.cheminformatics.similarity import SimilarityScreeningService
from backend.storage.csv_adapter import CSVStorageAdapter


class TestReferenceValidationAndStandardization:
    """Unit tests for user-submitted reference compound validation and chemical standardization."""

    def test_valid_smiles_standardization(self):
        """Valid SMILES is normalized, canonicalized, and hashed."""
        service = SimilarityScreeningService()
        # Aspirin
        ref = service.validate_and_standardize_reference("CC(=O)Oc1ccccc1C(=O)O", compound_name="Aspirin")
        assert ref.submitted_smiles == "CC(=O)Oc1ccccc1C(=O)O"
        assert ref.compound_name == "Aspirin"
        assert ref.standardized_smiles == "CC(=O)Oc1ccccc1C(=O)O"
        assert len(ref.structure_hash) == 64
        assert ref.standardization_status == "SUCCESS"

    def test_salt_stripped_from_reference(self):
        """Salts and counterions in reference molecule are stripped with audit log."""
        service = SimilarityScreeningService()
        # Sodium benzoate: [Na+].[O-]C(=O)c1ccccc1 -> O=C(O)c1ccccc1
        ref = service.validate_and_standardize_reference("[Na+].[O-]C(=O)c1ccccc1")
        assert ref.standardized_smiles == "O=C(O)c1ccccc1"
        assert len(ref.transformations_applied) > 0

    def test_reference_standardization_visibility_and_audit(self):
        """Standardization transformations and status changes are fully visible in the reference model."""
        service = SimilarityScreeningService()
        # Hydrochloride salt with counterion
        ref = service.validate_and_standardize_reference("CCN.Cl")
        assert ref.submitted_smiles == "CCN.Cl"
        assert ref.standardized_smiles == "CCN"
        assert ref.standardization_status == "SUCCESS_WITH_CHANGES"
        assert len(ref.transformations_applied) >= 1
        # Explicitly verify that submitted and standardized representations are not identical
        assert ref.submitted_smiles != ref.standardized_smiles

    def test_empty_and_whitespace_smiles_rejected(self):
        """Empty or whitespace SMILES raises ReferenceMoleculeValidationError."""
        service = SimilarityScreeningService()
        with pytest.raises(ReferenceMoleculeValidationError, match="empty or missing"):
            service.validate_and_standardize_reference("")

        with pytest.raises(ReferenceMoleculeValidationError, match="empty or missing"):
            service.validate_and_standardize_reference("   ")

    def test_invalid_smiles_syntax_rejected(self):
        """Chemically unparsable SMILES string raises ReferenceMoleculeValidationError."""
        service = SimilarityScreeningService()
        with pytest.raises(ReferenceMoleculeValidationError, match="validation failed"):
            service.validate_and_standardize_reference("INVALID_CHEMICAL_STRING_123")

        with pytest.raises(ReferenceMoleculeValidationError, match="validation failed"):
            service.validate_and_standardize_reference("C12345")

    def test_valence_error_rejected(self):
        """Chemically impossible valences raise ReferenceMoleculeValidationError."""
        service = SimilarityScreeningService()
        with pytest.raises(ReferenceMoleculeValidationError, match="validation failed"):
            service.validate_and_standardize_reference("C(=O)(=O)(=O)O")

    def test_stereochemical_reference_handling(self):
        """Tetrahedral chiral markers (R/S) are preserved in reference structure."""
        service = SimilarityScreeningService()
        ref_r = service.validate_and_standardize_reference("C[C@@H](O)C(=O)O")  # (R)-lactic acid
        ref_s = service.validate_and_standardize_reference("C[C@H](O)C(=O)O")   # (S)-lactic acid

        assert ref_r.has_chiral_centers is True
        assert ref_r.defined_stereocenters_count == 1
        assert ref_s.has_chiral_centers is True
        assert ref_s.defined_stereocenters_count == 1
        assert ref_r.standardized_smiles != ref_s.standardized_smiles
        assert ref_r.structure_hash != ref_s.structure_hash

    def test_unspecified_stereochemistry_handling(self):
        """Unspecified stereochemistry is preserved as unspecified without inventing markers."""
        service = SimilarityScreeningService()
        ref_flat = service.validate_and_standardize_reference("CC(O)C(=O)O")  # Flat lactic acid
        assert ref_flat.has_chiral_centers is False
        assert ref_flat.defined_stereocenters_count == 0
        assert ref_flat.undefined_stereocenters_count == 1
        assert "@" not in ref_flat.standardized_smiles

    def test_reference_input_model_acceptance(self):
        """ReferenceCompoundInput model is accepted directly."""
        service = SimilarityScreeningService()
        ref_input = ReferenceCompoundInput(
            smiles="c1ccccc1",
            compound_name="Benzene",
            target_id="egfr",
        )
        res = service.validate_and_standardize_reference(ref_input)
        assert res.compound_name == "Benzene"
        assert res.standardized_smiles == "c1ccccc1"


class TestFingerprintCompatibilityChecks:
    """Tests for validating configuration compatibility between query and stored library."""

    def test_incompatible_algorithm_rejected(self, tmp_path: Path):
        """Library generated with non-Morgan algorithm raises IncompatibleFingerprintConfigError."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        mock_df = pd.DataFrame([{"structure_hash": "h1", "fp_bytes_b64": "abc"}])
        meta = {
            "config": {
                "algorithm": "MACCS",
                "sub_type": "MACCS",
                "radius": 2,
                "n_bits": 166,
                "include_chirality": True,
                "use_bond_types": True,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        svc = FingerprintService(storage=storage)
        sim_service = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="Incompatible algorithm"):
            sim_service._load_and_validate_library("test_target")

    def test_incompatible_radius_rejected(self, tmp_path: Path):
        """Library generated with radius != 2 raises IncompatibleFingerprintConfigError."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        mock_df = pd.DataFrame([{"structure_hash": "h1", "fp_bytes_b64": "abc"}])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 3,
                "n_bits": 2048,
                "include_chirality": True,
                "use_bond_types": True,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        svc = FingerprintService(storage=storage)
        sim_service = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="Incompatible radius"):
            sim_service._load_and_validate_library("test_target")

    def test_incompatible_chirality_rejected(self, tmp_path: Path):
        """Library generated without chirality raises IncompatibleFingerprintConfigError."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        mock_df = pd.DataFrame([{"structure_hash": "h1", "fp_bytes_b64": "abc"}])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": False,
                "use_bond_types": True,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        svc = FingerprintService(storage=storage)
        sim_service = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="chirality"):
            sim_service._load_and_validate_library("test_target")

    def test_incompatible_bond_types_rejected(self, tmp_path: Path):
        """Library generated with use_bond_types=False raises IncompatibleFingerprintConfigError."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        mock_df = pd.DataFrame([{"structure_hash": "h1", "fp_bytes_b64": "abc"}])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": True,
                "use_bond_types": False,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        svc = FingerprintService(storage=storage)
        sim_service = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="bond type"):
            sim_service._load_and_validate_library("test_target")

    def test_incompatible_ring_membership_rejected(self, tmp_path: Path):
        """Library generated with include_ring_membership=False raises IncompatibleFingerprintConfigError."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        mock_df = pd.DataFrame([{"structure_hash": "h1", "fp_bytes_b64": "abc"}])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": True,
                "use_bond_types": True,
                "include_ring_membership": False,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        svc = FingerprintService(storage=storage)
        sim_service = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="ring membership"):
            sim_service._load_and_validate_library("test_target")

    def test_strict_boolean_true_accepted(self):
        """1. Explicit Boolean True is strictly accepted for use_bond_types and include_ring_membership."""
        sim_service = SimilarityScreeningService()
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }
        res = sim_service.validate_fingerprint_config(cfg)
        assert res.use_bond_types is True
        assert res.include_ring_membership is True
        assert type(res.use_bond_types) is bool
        assert type(res.include_ring_membership) is bool

    def test_strict_boolean_false_rejected(self):
        """2. Explicit False is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        base_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }

        cfg_false_bond = dict(base_cfg, use_bond_types=False)
        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_service.validate_fingerprint_config(cfg_false_bond)

        cfg_false_ring = dict(base_cfg, include_ring_membership=False)
        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_service.validate_fingerprint_config(cfg_false_ring)

    def test_missing_use_bond_types_rejected(self):
        """3. Missing use_bond_types key is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "include_ring_membership": True,
        }
        with pytest.raises(IncompatibleFingerprintConfigError, match="Missing required 'use_bond_types' parameter"):
            sim_service.validate_fingerprint_config(cfg)

    def test_missing_include_ring_membership_rejected(self):
        """4. Missing include_ring_membership key is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
        }
        with pytest.raises(IncompatibleFingerprintConfigError, match="Missing required 'include_ring_membership' parameter"):
            sim_service.validate_fingerprint_config(cfg)

    def test_none_value_rejected(self):
        """5. None value is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        base_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }

        cfg_none_bond = dict(base_cfg, use_bond_types=None)
        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_service.validate_fingerprint_config(cfg_none_bond)

        cfg_none_ring = dict(base_cfg, include_ring_membership=None)
        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_service.validate_fingerprint_config(cfg_none_ring)

    def test_string_true_rejected(self):
        """6. String 'true' (truthy) is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        base_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }

        cfg_str_bond = dict(base_cfg, use_bond_types="true")
        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_service.validate_fingerprint_config(cfg_str_bond)

        cfg_str_ring = dict(base_cfg, include_ring_membership="true")
        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_service.validate_fingerprint_config(cfg_str_ring)

    def test_integer_one_rejected(self):
        """7. Integer 1 (truthy) is rejected with IncompatibleFingerprintConfigError."""
        sim_service = SimilarityScreeningService()
        base_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }

        cfg_int_bond = dict(base_cfg, use_bond_types=1)
        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_service.validate_fingerprint_config(cfg_int_bond)

        cfg_int_ring = dict(base_cfg, include_ring_membership=1)
        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_service.validate_fingerprint_config(cfg_int_ring)


class TestLibraryLoadingAndMetadataValidationIntegration:
    """
    Integration-level tests for _load_and_validate_library() verifying that the library-loading
    path strictly validates persisted metadata without inserting defaults or silently repairing values.
    """

    def _setup_mock_library(self, storage: CSVStorageAdapter, target_id: str, config: Dict[str, Any]) -> None:
        """Helper to stage a target fingerprint library and companion record map."""
        gen = MorganFingerprintGenerator()
        fp = gen.generate_bitvect("c1ccccc1")
        b64 = gen.to_base64(fp)
        mock_df = pd.DataFrame([
            {
                "structure_hash": "test_hash_00000000000000000000000000000000000000000000000000000000",
                "standardized_smiles": "c1ccccc1",
                "bit_count_on": fp.GetNumOnBits(),
                "on_bits": json.dumps(list(fp.GetOnBits())),
                "fp_bytes_b64": b64,
                "associated_chembl_ids": json.dumps(["CHEMBL1"]),
                "replicate_count": 1,
                "duplicate_group_id": None,
                "fingerprint_status": "SUCCESS",
            }
        ])
        meta = {"config": config}
        storage.save_fingerprints(target_id, f"{target_id}_compounds_fingerprints", mock_df, meta)

        map_df = pd.DataFrame([
            {
                "record_uid": "test_uid_00000000000000000000000000000000000000000000000000000000",
                "source_record_id": 0,
                "source_row_index": 0,
                "molecule_chembl_id": "CHEMBL1",
                "standardized_structure_hash": "test_hash_00000000000000000000000000000000000000000000000000000000",
                "original_IC50": 10.0,
                "original_units": "nM",
                "measurement_relation": "=",
                "original_pIC50": 8.0,
                "IC50_nM": 10.0,
                "calculated_pIC50": 8.0,
                "pipeline_status": "READY_FOR_MODELING",
                "is_model_ready": True,
                "duplicate_group_id": None,
            }
        ])
        storage.save_fingerprints(target_id, f"{target_id}_compounds_record_map", map_df)

    def test_load_complete_valid_persisted_metadata_succeeds(self, tmp_path: Path):
        """1. Complete valid persisted metadata loads successfully via _load_and_validate_library()."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        valid_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }
        self._setup_mock_library(storage, "valid_target", valid_cfg)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        fp_config, hashes, fps, fp_df, record_map = sim_svc._load_and_validate_library("valid_target")
        assert fp_config.algorithm == "Morgan"
        assert fp_config.radius == 2
        assert fp_config.n_bits == 2048
        assert fp_config.include_chirality is True
        assert fp_config.use_bond_types is True
        assert fp_config.include_ring_membership is True
        assert len(hashes) == 1
        assert len(fps) == 1

    def test_load_missing_use_bond_types_rejected(self, tmp_path: Path):
        """2. Missing use_bond_types is rejected during _load_and_validate_library()."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "include_ring_membership": True,
        }
        self._setup_mock_library(storage, "missing_bond_types_target", cfg)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_svc._load_and_validate_library("missing_bond_types_target")

    def test_load_missing_include_ring_membership_rejected(self, tmp_path: Path):
        """3. Missing include_ring_membership is rejected during _load_and_validate_library()."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
        }
        self._setup_mock_library(storage, "missing_ring_target", cfg)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_svc._load_and_validate_library("missing_ring_target")

    def test_load_missing_include_chirality_rejected(self, tmp_path: Path):
        """4. Missing include_chirality is rejected during _load_and_validate_library()."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "use_bond_types": True,
            "include_ring_membership": True,
        }
        self._setup_mock_library(storage, "missing_chirality_target", cfg)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        with pytest.raises(IncompatibleFingerprintConfigError, match="include_chirality"):
            sim_svc._load_and_validate_library("missing_chirality_target")

    def test_load_incorrect_boolean_types_rejected(self, tmp_path: Path):
        """5. Incorrect Boolean types (string, int, None) are rejected during _load_and_validate_library()."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        # Test string 'true'
        cfg_str = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": "true",
            "include_ring_membership": True,
        }
        self._setup_mock_library(storage, "bad_type_str", cfg_str)
        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)
        with pytest.raises(IncompatibleFingerprintConfigError, match="use_bond_types"):
            sim_svc._load_and_validate_library("bad_type_str")

        # Test integer 1
        cfg_int = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": 1,
        }
        self._setup_mock_library(storage, "bad_type_int", cfg_int)
        with pytest.raises(IncompatibleFingerprintConfigError, match="include_ring_membership"):
            sim_svc._load_and_validate_library("bad_type_int")

    def test_no_default_configuration_inserted_before_validation(self, tmp_path: Path):
        """6. No default configuration is inserted or inferred before validation in library loading."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        incomplete_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
        }
        self._setup_mock_library(storage, "incomplete_target", incomplete_cfg)
        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        # Must raise IncompatibleFingerprintConfigError rather than silently inserting default use_bond_types
        with pytest.raises(IncompatibleFingerprintConfigError):
            sim_svc._load_and_validate_library("incomplete_target")

    def test_valid_persisted_metadata_not_mutated_during_loading(self, tmp_path: Path):
        """7. Valid persisted metadata is not mutated on disk or in-memory during loading."""
        storage = CSVStorageAdapter(base_dir=tmp_path)
        valid_cfg = {
            "algorithm": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        }
        self._setup_mock_library(storage, "unmutated_target", valid_cfg)

        meta_file = tmp_path / "fingerprints" / "unmutated_target" / "unmutated_target_compounds_fingerprints.meta.json"
        bytes_before = meta_file.read_bytes()
        hash_before = hashlib.sha256(bytes_before).hexdigest()

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)
        sim_svc._load_and_validate_library("unmutated_target")

        bytes_after = meta_file.read_bytes()
        hash_after = hashlib.sha256(bytes_after).hexdigest()

        assert hash_before == hash_after
        assert bytes_before == bytes_after


class TestTanimotoMathAndRankingOrder:
    """Unit tests verifying Tanimoto similarity math, bounds, and deterministic tie-breaking."""

    def test_tanimoto_mathematical_bounds(self):
        """Identical vectors produce 1.0; disjoint produce 0.0; intermediate in [0, 1]."""
        gen = MorganFingerprintGenerator()
        fp_eth = gen.generate_bitvect("CCO")
        fp_eth2 = gen.generate_bitvect("CCO")
        assert DataStructs.TanimotoSimilarity(fp_eth, fp_eth2) == 1.0

        # Synthetic disjoint bit vectors
        fp_a = DataStructs.ExplicitBitVect(2048)
        fp_b = DataStructs.ExplicitBitVect(2048)
        fp_a.SetBit(1)
        fp_a.SetBit(2)
        fp_b.SetBit(3)
        fp_b.SetBit(4)
        assert DataStructs.TanimotoSimilarity(fp_a, fp_b) == 0.0

        # Partial overlap: |A|=2, |B|=3, |A n B|=1 -> 1 / (2 + 3 - 1) = 1/4 = 0.25
        fp_b.SetBit(2)
        assert abs(DataStructs.TanimotoSimilarity(fp_a, fp_b) - 0.25) < 1e-9

    def test_deterministic_tie_breaking(self, tmp_path: Path):
        """
        Verify that structures with identical similarity scores are ranked
        deterministically using structure_hash as lexicographical tie-breaker.
        """
        storage = CSVStorageAdapter(base_dir=tmp_path)
        # Create 3 distinct molecules that have identical similarity to query
        gen = MorganFingerprintGenerator()
        query_fp = gen.generate_bitvect("c1ccccc1")

        # Two identical dummy bit vectors with different structure hashes
        h_zeta = "zeta_hash_" + "0" * 54
        h_alpha = "alpha_hash_" + "0" * 53
        b64 = gen.to_base64(query_fp)

        mock_df = pd.DataFrame([
            {
                "structure_hash": h_zeta,
                "standardized_smiles": "c1ccccc1",
                "bit_count_on": query_fp.GetNumOnBits(),
                "on_bits": json.dumps(list(query_fp.GetOnBits())),
                "fp_bytes_b64": b64,
                "associated_chembl_ids": json.dumps(["CHEMBL_ZETA"]),
                "replicate_count": 1,
                "duplicate_group_id": None,
                "fingerprint_status": "SUCCESS",
            },
            {
                "structure_hash": h_alpha,
                "standardized_smiles": "c1ccccc1",
                "bit_count_on": query_fp.GetNumOnBits(),
                "on_bits": json.dumps(list(query_fp.GetOnBits())),
                "fp_bytes_b64": b64,
                "associated_chembl_ids": json.dumps(["CHEMBL_ALPHA"]),
                "replicate_count": 1,
                "duplicate_group_id": None,
                "fingerprint_status": "SUCCESS",
            },
        ])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": True,
                "use_bond_types": True,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        # Mock record map
        map_df = pd.DataFrame([
            {
                "record_uid": "uid1",
                "source_record_id": 0,
                "source_row_index": 0,
                "molecule_chembl_id": "CHEMBL_ZETA",
                "standardized_structure_hash": h_zeta,
                "original_IC50": 10.0,
                "original_units": "nM",
                "measurement_relation": "=",
                "original_pIC50": 8.0,
                "IC50_nM": 10.0,
                "calculated_pIC50": 8.0,
                "pipeline_status": "READY_FOR_MODELING",
                "is_model_ready": True,
                "duplicate_group_id": None,
            },
            {
                "record_uid": "uid2",
                "source_record_id": 1,
                "source_row_index": 1,
                "molecule_chembl_id": "CHEMBL_ALPHA",
                "standardized_structure_hash": h_alpha,
                "original_IC50": 20.0,
                "original_units": "nM",
                "measurement_relation": "=",
                "original_pIC50": 7.7,
                "IC50_nM": 20.0,
                "calculated_pIC50": 7.7,
                "pipeline_status": "READY_FOR_MODELING",
                "is_model_ready": True,
                "duplicate_group_id": None,
            },
        ])
        storage.save_fingerprints("test_target", "test_target_compounds_record_map", map_df)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        resp = sim_svc.screen_similarity(
            ReferenceCompoundInput(smiles="c1ccccc1", target_id="test_target")
        )
        assert len(resp.results) == 2
        # Both have score 1.0, but alpha_hash must precede zeta_hash lexicographically
        assert resp.results[0].structure_hash == h_alpha
        assert resp.results[1].structure_hash == h_zeta
        assert resp.results[0].rank == 1
        assert resp.results[1].rank == 2

    def test_tanimoto_1_point_0_without_exact_structure_hash_is_not_exact_match(self, tmp_path: Path):
        """
        Prove that Tanimoto score 1.0 alone does NOT constitute an exact structural match.
        If a molecule has an identical fingerprint (e.g. bit collision or identical fragment)
        but a different structure_hash:
        - is_exact_match MUST be False.
        - distribution.exact_matches_found MUST be 0.
        - exclude_exact_matches=True MUST NOT exclude this record.
        """
        storage = CSVStorageAdapter(base_dir=tmp_path)
        gen = MorganFingerprintGenerator()
        query_fp = gen.generate_bitvect("c1ccccc1")  # Benzene

        # A collision structure with identical bit vector representation but a different structure hash
        collision_hash = "collision_hash_different_chemical_structure_00000000000000000000"
        b64 = gen.to_base64(query_fp)

        mock_df = pd.DataFrame([
            {
                "structure_hash": collision_hash,
                "standardized_smiles": "c1ccccc1",  # Mocked collision
                "bit_count_on": query_fp.GetNumOnBits(),
                "on_bits": json.dumps(list(query_fp.GetOnBits())),
                "fp_bytes_b64": b64,
                "associated_chembl_ids": json.dumps(["CHEMBL_COLLISION"]),
                "replicate_count": 1,
                "duplicate_group_id": None,
                "fingerprint_status": "SUCCESS",
            },
        ])
        meta = {
            "config": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": True,
                "use_bond_types": True,
                "include_ring_membership": True,
            }
        }
        storage.save_fingerprints("test_target", "test_target_compounds_fingerprints", mock_df, meta)

        map_df = pd.DataFrame([
            {
                "record_uid": "uid_collision",
                "source_record_id": 0,
                "source_row_index": 0,
                "molecule_chembl_id": "CHEMBL_COLLISION",
                "standardized_structure_hash": collision_hash,
                "original_IC50": 10.0,
                "original_units": "nM",
                "measurement_relation": "=",
                "original_pIC50": 8.0,
                "IC50_nM": 10.0,
                "calculated_pIC50": 8.0,
                "pipeline_status": "READY_FOR_MODELING",
                "is_model_ready": True,
                "duplicate_group_id": None,
            },
        ])
        storage.save_fingerprints("test_target", "test_target_compounds_record_map", map_df)

        svc = FingerprintService(storage=storage)
        sim_svc = SimilarityScreeningService(fingerprint_service=svc)

        # 1. Screen with exclude_exact_matches=False
        resp = sim_svc.screen_similarity(
            ReferenceCompoundInput(smiles="c1ccccc1", target_id="test_target")
        )
        assert len(resp.results) == 1
        res = resp.results[0]
        # Score is 1.0 due to identical fingerprint
        assert res.similarity_score == 1.0
        # BUT structure_hash does NOT match reference structure_hash
        assert res.structure_hash != resp.reference_compound.structure_hash
        # Therefore is_exact_match MUST be False!
        assert res.is_exact_match is False
        assert resp.distribution.exact_matches_found == 0

        # 2. Screen with exclude_exact_matches=True
        # Because is_exact_match is False, this record MUST NOT be excluded!
        resp_excluded = sim_svc.screen_similarity(
            ReferenceCompoundInput(smiles="c1ccccc1", target_id="test_target"),
            config=SimilaritySearchConfig(exclude_exact_matches=True),
        )
        assert len(resp_excluded.results) == 1
        assert resp_excluded.results[0].structure_hash == collision_hash
        assert resp_excluded.results[0].is_exact_match is False


class TestEGFRDatasetSimilarityScreening:
    """Integration tests running reference similarity screening against the real EGFR dataset."""

    @pytest.fixture(autouse=True)
    def setup_service(self):
        self.service = SimilarityScreeningService()

    def test_screen_all_5531_structures_with_gefitinib(self):
        """
        Screening Gefitinib (EGFR drug) against the dataset:
        - All 5,531 unique parent structures are screened.
        - Gefitinib is identified as an exact match (score 1.0, is_exact_match=True).
        - Rank 1 is Gefitinib.
        - Scores decrease monotonically.
        """
        gefitinib_smiles = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(
                smiles=gefitinib_smiles,
                compound_name="Gefitinib",
                target_id="egfr",
            )
        )

        assert resp.target_id == "egfr"
        assert resp.reference_compound.compound_name == "Gefitinib"
        assert resp.distribution.total_structures_screened == 5531
        assert resp.distribution.total_structures_returned == 5531
        assert resp.distribution.exact_matches_found == 1
        assert resp.distribution.max_score == 1.0
        assert resp.distribution.min_score >= 0.0

        # Gefitinib is rank 1
        rank1 = resp.results[0]
        assert rank1.rank == 1
        assert rank1.similarity_score == 1.0
        assert rank1.is_exact_match is True
        assert rank1.structure_hash == resp.reference_compound.structure_hash

        # Verify monotonic non-increasing scores
        scores = [r.similarity_score for r in resp.results]
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_top_k_filtering(self):
        """top_k limit returns exactly k structures."""
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(
                smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                target_id="egfr",
            ),
            config=SimilaritySearchConfig(top_k=25),
        )
        assert len(resp.results) == 25
        assert resp.results[0].rank == 1
        assert resp.results[-1].rank == 25
        assert resp.distribution.total_structures_screened == 5531
        assert resp.distribution.total_structures_returned == 25

    def test_min_similarity_filtering(self):
        """min_similarity threshold returns only structures with score >= threshold."""
        threshold = 0.65
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(
                smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                target_id="egfr",
            ),
            config=SimilaritySearchConfig(min_similarity=threshold),
        )
        assert len(resp.results) > 0
        assert all(r.similarity_score >= threshold for r in resp.results)
        assert resp.distribution.total_structures_screened == 5531

    def test_exclude_exact_matches(self):
        """exclude_exact_matches removes the 1.0 self-match while tracking exact_matches_found."""
        gefitinib = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(smiles=gefitinib, target_id="egfr"),
            config=SimilaritySearchConfig(exclude_exact_matches=True),
        )
        assert resp.distribution.exact_matches_found == 1
        assert resp.distribution.total_structures_returned == 5530
        assert all(r.is_exact_match is False for r in resp.results)
        # Top result is now the most similar non-identical analog
        assert resp.results[0].similarity_score < 1.0

    def test_novel_molecule_similarity_distribution(self):
        """A molecule not in the EGFR dataset (e.g. Aspirin) produces 0 exact matches."""
        aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(smiles=aspirin, compound_name="Aspirin", target_id="egfr"),
            config=SimilaritySearchConfig(top_k=10),
        )
        assert resp.distribution.exact_matches_found == 0
        assert all(r.is_exact_match is False for r in resp.results)
        assert resp.distribution.max_score < 0.6
        assert len(resp.results) == 10

    def test_record_level_resolution_and_un_averaged_measurements(self):
        """Ranked structures include complete record-level details without averaging."""
        resp = self.service.screen_similarity(
            ReferenceCompoundInput(
                smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                target_id="egfr",
            ),
            config=SimilaritySearchConfig(top_k=50),
        )

        for r in resp.results:
            assert len(r.records) == r.replicate_count
            for rec in r.records:
                assert len(rec.record_uid) == 64
                assert rec.source_record_id >= 0
                assert rec.molecule_chembl_id in r.associated_chembl_ids
                assert rec.pipeline_status in ("READY_FOR_MODELING", "READY_WITH_WARNINGS")

        # Find a result that has replicate_count > 1
        multi_rec_result = next((r for r in resp.results if r.replicate_count > 1), None)
        if multi_rec_result:
            assert len(multi_rec_result.records) == multi_rec_result.replicate_count
            # Measurements are independently preserved
            assert all(rec.calculated_pIC50 is not None for rec in multi_rec_result.records)

    def test_disclaimer_presence(self):
        """Mandatory scientific interpretation disclaimer is always included in response."""
        resp = self.service.screen_similarity("c1ccccc1")
        assert "Tanimoto structural similarity measures topological and 2D chemical fragment" in resp.disclaimer
        assert "It does not measure or predict biological activity" in resp.disclaimer

    def test_caching_and_sub_millisecond_throughput(self):
        """Repeated screening on cached library executes in milliseconds."""
        gefitinib = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
        # First call loads library and caches
        self.service.screen_similarity(gefitinib)

        # Subsequent call uses in-memory bit vector cache
        resp2 = self.service.screen_similarity(gefitinib, config=SimilaritySearchConfig(top_k=10))
        assert resp2.screening_time_ms < 50.0  # Typically < 10ms
        assert len(resp2.results) == 10

    def test_dataset_artifact_immutability(self):
        """Screening does not alter any raw, standardized, or fingerprint files on disk."""
        raw_path = Path("data/raw/egfr/EGFR_compounds.csv")
        proc_csv_path = Path("data/processed/egfr/EGFR_compounds_standardized.csv")
        proc_rep_path = Path("data/processed/egfr/EGFR_preprocessing_report.json")
        fp_csv_path = Path("data/fingerprints/egfr/EGFR_compounds_fingerprints.csv")
        fp_meta_path = Path("data/fingerprints/egfr/EGFR_compounds_fingerprints.meta.json")
        rec_map_path = Path("data/fingerprints/egfr/EGFR_compounds_record_map.csv")
        rec_meta_path = Path("data/fingerprints/egfr/EGFR_compounds_record_map.meta.json")

        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016"
        assert hashlib.sha256(proc_csv_path.read_bytes()).hexdigest() == "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792"
        assert hashlib.sha256(proc_rep_path.read_bytes()).hexdigest() == "1bbf1fd31f521f85ab7516ef8af5d4cad18de67b0fad8291e2aa36cb01c5c364"
        assert hashlib.sha256(fp_csv_path.read_bytes()).hexdigest() == "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702"
        # Fingerprint metadata SHA-256 updated intentionally following documented Plan 3.2 migration
        assert hashlib.sha256(fp_meta_path.read_bytes()).hexdigest() == "d5d80f511c2ce17eb619839b2764324eccff64f2b25984b2045956227f8e0a2c"
        assert hashlib.sha256(rec_map_path.read_bytes()).hexdigest() == "3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402"
        assert hashlib.sha256(rec_meta_path.read_bytes()).hexdigest() == "1efaa6982a4c63be8790521edabb50832da9f4db62afcaf3e8928b60d32b17df"

    def test_migrated_persisted_egfr_metadata_loads_successfully(self):
        """1. Migrated persisted EGFR metadata loads and passes strict configuration validation."""
        fp_config, hashes, fps, fp_df, record_map = self.service._load_and_validate_library("egfr")
        assert fp_config.algorithm == "Morgan"
        assert fp_config.sub_type == "ECFP4"
        assert fp_config.radius == 2
        assert fp_config.n_bits == 2048
        assert fp_config.include_chirality is True
        assert fp_config.use_bond_types is True
        assert fp_config.include_ring_membership is True
        assert type(fp_config.use_bond_types) is bool
        assert type(fp_config.include_ring_membership) is bool
        assert len(hashes) == 5531
        assert len(fps) == 5531
        assert len(fp_df) == 5531
        assert len(record_map) == 5531

    def test_all_5531_fingerprint_vectors_remain_identical_post_migration(self):
        """6. Re-generating all 5,531 Morgan fingerprints reproduces stored vectors bit-for-bit."""
        std_df = pd.read_csv("data/processed/egfr/EGFR_compounds_standardized.csv")
        unique_structures = std_df.drop_duplicates(subset=["structure_hash"])
        assert len(unique_structures) == 5531

        bitvect_map = self.service.fingerprint_service.get_bitvect_map("egfr")
        assert len(bitvect_map) == 5531

        gen = MorganFingerprintGenerator(
            FingerprintConfig(
                algorithm="Morgan",
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

        for _, row in unique_structures.iterrows():
            shash = row["structure_hash"]
            smiles = row["standardized_smiles"]
            fresh_fp = gen.generate_bitvect(smiles)
            stored_fp = bitvect_map[shash]
            assert fresh_fp == stored_fp, f"Mismatch in structure {shash}"
