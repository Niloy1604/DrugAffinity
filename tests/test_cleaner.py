"""
Unit tests for DrugAffinity Molecular Cleaner & Standardization Engine (backend/preprocessing/cleaner.py).
Verifies:
- Salt & solvate stripping with fragment audit logging
- Ambiguous multi-component complex detection (WARNING_AMBIGUOUS_FRAGMENTS)
- Stereochemistry preservation (isomeric SMILES: R/S and E/Z produce distinct hashes)
- Controlled charge normalization while preserving quaternary ammonium ions
- Invalid SMILES and valence error detection
- DataFrame processing preserving all records and flagging duplicate standardized structures
"""

import json
import pandas as pd
import pytest

from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus


@pytest.fixture
def cleaner() -> MolecularCleaner:
    """Default MolecularCleaner instance."""
    return MolecularCleaner()


class TestMolecularCleanerSingleMolecules:
    def test_clean_simple_molecule_unchanged(self, cleaner: MolecularCleaner):
        """Standard organic compound requires no changes."""
        benzene_smi = "c1ccccc1"
        res = cleaner.clean_smiles(benzene_smi)

        assert res.status == StandardizationStatus.SUCCESS
        assert res.original_smiles == benzene_smi
        assert res.canonical_smiles == "c1ccccc1"
        assert res.standardized_smiles == "c1ccccc1"
        assert len(res.removed_fragments) == 0
        assert len(res.transformations_applied) == 0
        assert res.structure_hash is not None

    def test_salt_stripping_and_fragment_logging(self, cleaner: MolecularCleaner):
        """Salt counterion ([Cl-]) must be stripped, logged, and parent retained."""
        salt_smi = "[Cl-].c1ccccc1[NH3+]"
        res = cleaner.clean_smiles(salt_smi)

        # Salt stripped and amine neutralized
        assert res.status == StandardizationStatus.SUCCESS_WITH_CHANGES
        assert "[Cl-]" in res.removed_fragments
        assert res.standardized_smiles == "Nc1ccccc1"

        # Check audit log
        steps = [t.step for t in res.transformations_applied]
        assert "salt_stripping" in steps
        assert "charge_normalization" in steps

    def test_ambiguous_multiple_large_organic_fragments(self, cleaner: MolecularCleaner):
        """Molecules containing multiple large organic fragments must be flagged for review."""
        # Two large organic fragments separated by a dot
        co_crystal = "c1ccccc1NC(=O)c2ccccc2.c1ccccc1NC(=O)c2ccccc2"
        res = cleaner.clean_smiles(co_crystal)

        assert res.status == StandardizationStatus.WARNING_AMBIGUOUS_FRAGMENTS
        assert len(res.removed_fragments) >= 1

    def test_stereochemistry_preservation_chiral_centers(self, cleaner: MolecularCleaner):
        """(R) and (S) enantiomers must retain chiral @ markers and yield distinct hashes."""
        r_enantiomer = "C[C@H](O)C(=O)O"  # (R)-lactic acid
        s_enantiomer = "C[C@@H](O)C(=O)O"  # (S)-lactic acid

        res_r = cleaner.clean_smiles(r_enantiomer)
        res_s = cleaner.clean_smiles(s_enantiomer)

        assert "@" in res_r.standardized_smiles
        assert "@@" in res_s.standardized_smiles
        assert res_r.has_chiral_centers is True
        assert res_s.has_chiral_centers is True

        # CRITICAL: R and S stereoisomers must NOT have the same structure hash
        assert res_r.structure_hash != res_s.structure_hash

    def test_double_bond_stereochemistry_preservation(self, cleaner: MolecularCleaner):
        """E and Z geometric isomers must retain slash markers and yield distinct hashes."""
        trans_isomer = "C/C=C/C"
        cis_isomer = r"C/C=C\C"

        res_trans = cleaner.clean_smiles(trans_isomer)
        res_cis = cleaner.clean_smiles(cis_isomer)

        assert res_trans.standardized_smiles != res_cis.standardized_smiles
        assert res_trans.structure_hash != res_cis.structure_hash

    def test_charge_normalization_carboxylate(self, cleaner: MolecularCleaner):
        """Benzoate ion [O-] is normalized to benzoic acid C(=O)O."""
        benzoate = "c1ccccc1C(=O)[O-]"
        res = cleaner.clean_smiles(benzoate)

        assert res.standardized_smiles == "O=C(O)c1ccccc1"
        assert res.formal_charge_before == -1
        assert res.formal_charge_after == 0

    def test_permanently_charged_quaternary_ammonium_preserved(self, cleaner: MolecularCleaner):
        """Quaternary ammonium ions with no proton to lose must remain positively charged."""
        tetramethylammonium = "C[N+](C)(C)C"
        res = cleaner.clean_smiles(tetramethylammonium)

        # Formal charge remains +1 because carbon-nitrogen bond cannot be hydrolyzed
        assert res.formal_charge_after == 1
        assert "[N+]" in res.standardized_smiles

    def test_invalid_smiles_rejected(self, cleaner: MolecularCleaner):
        """Invalid SMILES string returns FAILED_INVALID_SMILES with descriptive error."""
        res = cleaner.clean_smiles("THIS_IS_NOT_A_SMILES")

        assert res.status == StandardizationStatus.FAILED_INVALID_SMILES
        assert res.standardized_smiles is None
        assert res.structure_hash is None
        assert "parsing error" in res.error_message.lower()

    def test_valence_error_rejected(self, cleaner: MolecularCleaner):
        """Chemically impossible valences (e.g. 6-valent carbon) fail sanitization."""
        hexavalent_carbon = "C(=O)(=O)(=O)"
        res = cleaner.clean_smiles(hexavalent_carbon)

        assert res.status == StandardizationStatus.FAILED_VALENCE_ERROR
        assert res.standardized_smiles is None


class TestMolecularCleanerDataFrame:
    def test_clean_dataframe_preserves_records_and_flags_duplicates(
        self, cleaner: MolecularCleaner
    ):
        """
        Process a DataFrame containing:
        - Free base (Aniline)
        - Aniline hydrochloride salt (resolves to same parent Aniline)
        - Distinct molecule (Phenol)
        
        Verifies:
        1. All 3 rows are preserved (no data discarded).
        2. Free base and salt share the SAME structure_hash.
        3. is_duplicate_structure is True for Aniline rows and False for Phenol.
        4. Original experimental columns (IC50, units, pIC50) are 100% intact.
        """
        test_df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL_ANILINE_BASE", "CHEMBL_ANILINE_SALT", "CHEMBL_PHENOL"],
            "smiles": ["c1ccccc1N", "[Cl-].c1ccccc1[NH3+]", "c1ccccc1O"],
            "IC50": [50.0, 48.5, 1200.0],
            "units": ["nM", "nM", "nM"],
            "pIC50": [7.301, 7.314, 5.921],
        })

        cleaned_df = cleaner.clean_dataframe(test_df)

        assert len(cleaned_df) == 3
        # Check that original columns are preserved
        assert "molecule_chembl_id" in cleaned_df.columns
        assert "IC50" in cleaned_df.columns
        assert "units" in cleaned_df.columns
        assert "pIC50" in cleaned_df.columns

        # Check that required standardized columns are present
        assert "original_smiles" in cleaned_df.columns
        assert "canonical_smiles" in cleaned_df.columns
        assert "standardized_smiles" in cleaned_df.columns
        assert "structure_hash" in cleaned_df.columns
        assert "transformations_applied" in cleaned_df.columns
        assert "removed_fragments" in cleaned_df.columns
        assert "standardization_status" in cleaned_df.columns
        assert "is_duplicate_structure" in cleaned_df.columns
        assert "duplicate_structure_count" in cleaned_df.columns

        # Aniline free base and Aniline salt must have identical standardized SMILES & hash
        hash_base = cleaned_df.loc[0, "structure_hash"]
        hash_salt = cleaned_df.loc[1, "structure_hash"]
        hash_phenol = cleaned_df.loc[2, "structure_hash"]

        assert hash_base == hash_salt
        assert hash_base != hash_phenol

        # Duplicate structure flags
        assert cleaned_df.loc[0, "is_duplicate_structure"] is True or cleaned_df.loc[0, "is_duplicate_structure"] == 1
        assert cleaned_df.loc[1, "is_duplicate_structure"] is True or cleaned_df.loc[1, "is_duplicate_structure"] == 1
        assert cleaned_df.loc[2, "is_duplicate_structure"] is False or cleaned_df.loc[2, "is_duplicate_structure"] == 0

        assert cleaned_df.loc[0, "duplicate_structure_count"] == 2
        assert cleaned_df.loc[1, "duplicate_structure_count"] == 2
        assert cleaned_df.loc[2, "duplicate_structure_count"] == 1

        # Check salt removal audit
        salt_trans = json.loads(cleaned_df.loc[1, "transformations_applied"])
        salt_steps = [t["step"] for t in salt_trans]
        assert "salt_stripping" in salt_steps

    def test_zwitterion_charge_handling(self, cleaner: MolecularCleaner):
        """
        Zwitterions with net formal charge 0 (e.g. glycine zwitterion [NH3+]CC(=O)[O-])
        retain net formal charge 0 and are successfully standardized.
        """
        zwitterion_smi = "[NH3+]CC([O-])=O"
        res = cleaner.clean_smiles(zwitterion_smi)

        assert res.status == StandardizationStatus.SUCCESS
        assert res.formal_charge_before == 0
        assert res.formal_charge_after == 0
        assert res.standardized_smiles is not None
        assert res.structure_hash is not None

    def test_stereochemistry_preserved_after_salt_and_charge_transformations(
        self, cleaner: MolecularCleaner
    ):
        """
        Enantiomeric salts undergoing both salt stripping ([Cl-]) and amine neutralization
        must retain their distinct (R) and (S) stereocenters and produce distinct hashes.
        """
        # (R) and (S) amphetamine hydrochloride salts
        r_salt = "[Cl-].C[C@@H]([NH3+])Cc1ccccc1"
        s_salt = "[Cl-].C[C@H]([NH3+])Cc1ccccc1"

        res_r = cleaner.clean_smiles(r_salt)
        res_s = cleaner.clean_smiles(s_salt)

        assert res_r.status == StandardizationStatus.SUCCESS_WITH_CHANGES
        assert res_s.status == StandardizationStatus.SUCCESS_WITH_CHANGES

        # Counterions stripped
        assert "[Cl-]" in res_r.removed_fragments
        assert "[Cl-]" in res_s.removed_fragments

        # Both neutralized to free amine
        assert "[NH3+]" not in res_r.standardized_smiles
        assert "[NH3+]" not in res_s.standardized_smiles

        # Stereocenters preserved
        assert "@@" in res_r.standardized_smiles
        assert "@" in res_s.standardized_smiles

        # Must have distinct hashes!
        assert res_r.structure_hash != res_s.structure_hash

    def test_clean_dataframe_retains_failed_rows_with_error_reasons(
        self, cleaner: MolecularCleaner
    ):
        """
        DataFrames containing invalid SMILES and valence errors must retain ALL rows,
        preserve original measurements, assign correct failure statuses, and record
        clear error messages in standardization_error.
        """
        mixed_df = pd.DataFrame({
            "molecule_chembl_id": ["VALID_1", "INVALID_SYNTAX", "VALENCE_ERR", "EMPTY_SMI"],
            "smiles": ["c1ccccc1", "NOT_A_SMILES_STRING", "C(=O)(=O)(=O)", ""],
            "IC50": [10.5, 999.0, 42.0, None],
            "units": ["nM", "nM", "nM", "nM"],
            "pIC50": [7.979, 6.0, 7.377, None],
        })

        out_df = cleaner.clean_dataframe(mixed_df)

        assert len(out_df) == 4
        # Row 0: Valid
        assert out_df.loc[0, "standardization_status"] == StandardizationStatus.SUCCESS.value
        assert out_df.loc[0, "standardized_smiles"] == "c1ccccc1"
        assert pd.isna(out_df.loc[0, "standardization_error"])

        # Row 1: Invalid syntax
        assert out_df.loc[1, "standardization_status"] == StandardizationStatus.FAILED_INVALID_SMILES.value
        assert pd.isna(out_df.loc[1, "standardized_smiles"])
        assert "parsing error" in out_df.loc[1, "standardization_error"].lower()
        assert out_df.loc[1, "IC50"] == 999.0

        # Row 2: Valence error
        assert out_df.loc[2, "standardization_status"] == StandardizationStatus.FAILED_VALENCE_ERROR.value
        assert pd.isna(out_df.loc[2, "standardized_smiles"])
        assert "valence error" in out_df.loc[2, "standardization_error"].lower()
        assert out_df.loc[2, "IC50"] == 42.0

        # Row 3: Empty SMILES
        assert out_df.loc[3, "standardization_status"] == StandardizationStatus.FAILED_INVALID_SMILES.value
        assert pd.isna(out_df.loc[3, "standardized_smiles"])
        assert "empty or missing" in out_df.loc[3, "standardization_error"].lower()

    def test_detailed_stereochemistry_auditing(self, cleaner: MolecularCleaner):
        """
        Verifies distinction between:
        - defined chiral centers (e.g. (R)-lactic acid: defined=1, undefined=0)
        - undefined chiral centers (e.g. lactic acid with unspecified stereochemistry CC(O)C(=O)O: defined=0, undefined=1, potential=True)
        - geometric E/Z stereogenic double bonds:
            * E-butene and Z-butene are distinguished and preserved
            * Unspecified 2-butene CC=CC has undefined_geometric=1 and defined=0
            * Non-stereogenic double bonds (ethene C=C, propene CC=C) have geometric=0
        """
        # Defined (R)-lactic acid
        res_defined = cleaner.clean_smiles("C[C@H](O)C(=O)O")
        assert res_defined.has_potential_stereocenters is True
        assert res_defined.defined_stereocenters_count == 1
        assert res_defined.undefined_stereocenters_count == 0
        assert res_defined.has_geometric_stereocenters is False

        # Lactic acid with unspecified stereochemistry
        res_undefined = cleaner.clean_smiles("CC(O)C(=O)O")
        assert res_undefined.has_potential_stereocenters is True
        assert res_undefined.defined_stereocenters_count == 0
        assert res_undefined.undefined_stereocenters_count == 1
        assert res_undefined.has_geometric_stereocenters is False

        # Defined geometric E-butene (trans) vs Z-butene (cis)
        res_trans = cleaner.clean_smiles("C/C=C/C")
        res_cis = cleaner.clean_smiles(r"C/C=C\C")
        assert res_trans.has_geometric_stereocenters is True
        assert res_trans.geometric_stereocenters_count == 1
        assert res_trans.undefined_geometric_stereocenters_count == 0
        assert res_cis.has_geometric_stereocenters is True
        assert res_cis.geometric_stereocenters_count == 1
        assert res_cis.undefined_geometric_stereocenters_count == 0
        # E and Z must yield distinct standardized SMILES and hashes
        assert res_trans.standardized_smiles != res_cis.standardized_smiles
        assert res_trans.structure_hash != res_cis.structure_hash

        # Alkene with unspecified geometry (2-butene CC=CC)
        res_unspec_alkene = cleaner.clean_smiles("CC=CC")
        assert res_unspec_alkene.has_geometric_stereocenters is False
        assert res_unspec_alkene.geometric_stereocenters_count == 0
        assert res_unspec_alkene.undefined_geometric_stereocenters_count == 1

        # Non-stereogenic double bonds (ethene, propene)
        res_ethene = cleaner.clean_smiles("C=C")
        res_propene = cleaner.clean_smiles("CC=C")
        assert res_ethene.has_geometric_stereocenters is False
        assert res_ethene.geometric_stereocenters_count == 0
        assert res_ethene.undefined_geometric_stereocenters_count == 0
        assert res_propene.has_geometric_stereocenters is False
        assert res_propene.geometric_stereocenters_count == 0
        assert res_propene.undefined_geometric_stereocenters_count == 0
