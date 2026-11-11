"""
Molecular Cleaning & Standardization Engine for DrugAffinity.

Uses RDKit to parse chemical structures, strip salts/solvents with detailed
fragment logging, preserve stereochemistry, normalize charges where appropriate,
and generate deterministic structure hashes without silent data loss.
"""

import hashlib
import json
from typing import List, Optional
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from backend.preprocessing.models import (
    CleanedMoleculeResult,
    StandardizationStatus,
    TransformationRecord,
)


class MolecularCleaner:
    """
    RDKit-based molecular standardization and validation processor.
    """

    def __init__(
        self,
        strip_salts: bool = True,
        neutralize_charges: bool = True,
        preserve_stereochemistry: bool = True,
        heavy_atom_ambiguous_threshold: int = 6,
    ) -> None:
        """
        Initialize the MolecularCleaner.

        Args:
            strip_salts: Whether to remove counterions/solvents to isolate the parent ligand.
            neutralize_charges: Whether to normalize ionizable functional groups into neutral forms.
            preserve_stereochemistry: Whether to strictly preserve R/S and E/Z isomeric markers.
            heavy_atom_ambiguous_threshold: If multiple fragments each have at least this many
                heavy atoms, flag as ambiguous co-crystal/multi-component complex.
        """
        self.strip_salts = strip_salts
        self.neutralize_charges = neutralize_charges
        self.preserve_stereochemistry = preserve_stereochemistry
        self.heavy_atom_ambiguous_threshold = heavy_atom_ambiguous_threshold

        # RDKit standardizers
        self._fragment_chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        self._uncharger = rdMolStandardize.Uncharger()

    def clean_smiles(self, smiles: str) -> CleanedMoleculeResult:
        """
        Standardize an individual chemical structure string.

        Args:
            smiles: Input SMILES string.

        Returns:
            CleanedMoleculeResult: Structured result containing standardized SMILES,
                structure hash, status, and transformation audit log.
        """
        if smiles is None or pd.isna(smiles):
            raw_smiles = ""
        else:
            raw_smiles = str(smiles).strip()
            if raw_smiles.lower() in ("nan", "none", "null"):
                raw_smiles = ""

        if not raw_smiles:
            return CleanedMoleculeResult(
                original_smiles=raw_smiles,
                status=StandardizationStatus.FAILED_INVALID_SMILES,
                error_message="Empty or missing SMILES input.",
            )

        # 1. Parse SMILES with RDKit
        mol = Chem.MolFromSmiles(raw_smiles, sanitize=False)
        if mol is None:
            return CleanedMoleculeResult(
                original_smiles=raw_smiles,
                status=StandardizationStatus.FAILED_INVALID_SMILES,
                error_message=f"RDKit syntax parsing error for SMILES: '{raw_smiles}'.",
            )

        # 2. Sanitize to check valences and aromaticity
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            return CleanedMoleculeResult(
                original_smiles=raw_smiles,
                status=StandardizationStatus.FAILED_VALENCE_ERROR,
                error_message=f"Sanitization / valence error: {e}",
            )

        transformations: List[TransformationRecord] = []
        status = StandardizationStatus.SUCCESS

        # 3. Compute unstandardized canonical SMILES
        canonical_raw = Chem.MolToSmiles(
            mol, isomericSmiles=self.preserve_stereochemistry
        )

        # 4. Salt and Fragment Handling
        working_mol = mol
        removed_fragments: List[str] = []
        fragments = Chem.GetMolFrags(working_mol, asMols=True)

        if len(fragments) > 1 and self.strip_salts:
            # Check for ambiguous multi-component structures
            large_frags = [
                f for f in fragments
                if f.GetNumHeavyAtoms() >= self.heavy_atom_ambiguous_threshold
            ]
            is_ambiguous = len(large_frags) > 1

            all_frag_smiles = [
                Chem.MolToSmiles(f, isomericSmiles=self.preserve_stereochemistry)
                for f in fragments
            ]

            # Choose parent organic molecule
            parent_mol = self._fragment_chooser.choose(working_mol)
            parent_smiles = Chem.MolToSmiles(
                parent_mol, isomericSmiles=self.preserve_stereochemistry
            )

            # Identify exactly which fragments were discarded
            for f_smi in all_frag_smiles:
                if f_smi != parent_smiles or all_frag_smiles.count(f_smi) > 1:
                    removed_fragments.append(f_smi)

            working_mol = parent_mol
            status = (
                StandardizationStatus.WARNING_AMBIGUOUS_FRAGMENTS
                if is_ambiguous
                else StandardizationStatus.SUCCESS_WITH_CHANGES
            )

            transformations.append(
                TransformationRecord(
                    step="salt_stripping",
                    description=(
                        f"Isolated largest organic parent molecule. "
                        f"Removed {len(removed_fragments)} fragment(s): {removed_fragments}."
                        + (" [WARNING: Ambiguous multi-component complex]" if is_ambiguous else "")
                    ),
                    details={
                        "all_fragments": all_frag_smiles,
                        "selected_parent": parent_smiles,
                        "removed_fragments": removed_fragments,
                        "is_ambiguous": is_ambiguous,
                    },
                )
            )

        # 6. Controlled Charge Normalization
        formal_charge_before = Chem.GetFormalCharge(working_mol)
        formal_charge_after = formal_charge_before

        if self.neutralize_charges:
            try:
                uncharged_mol = self._uncharger.uncharge(working_mol)
                formal_charge_after = Chem.GetFormalCharge(uncharged_mol)

                if formal_charge_after != formal_charge_before:
                    working_mol = uncharged_mol
                    if status == StandardizationStatus.SUCCESS:
                        status = StandardizationStatus.SUCCESS_WITH_CHANGES

                    transformations.append(
                        TransformationRecord(
                            step="charge_normalization",
                            description=(
                                f"Normalized formal charge from {formal_charge_before} "
                                f"to {formal_charge_after}."
                            ),
                            details={
                                "charge_before": formal_charge_before,
                                "charge_after": formal_charge_after,
                            },
                        )
                    )
            except Exception as e:
                # If charge neutralization fails, preserve working_mol
                transformations.append(
                    TransformationRecord(
                        step="charge_normalization",
                        description=f"Charge neutralization skipped due to exception: {e}",
                        details={"error": str(e)},
                    )
                )

        # 7. Comprehensive stereochemical audit on standardized parent structure
        Chem.AssignStereochemistry(working_mol, force=True, cleanIt=True)
        stereo_info = Chem.FindPotentialStereo(working_mol)

        # A. Tetrahedral stereocenters (defined vs undefined)
        tetrahedral_centers = [
            s for s in stereo_info if s.type == Chem.StereoType.Atom_Tetrahedral
        ]
        defined_stereo_count = sum(
            1
            for s in tetrahedral_centers
            if s.specified == Chem.StereoSpecified.Specified
        )
        undefined_stereo_count = sum(
            1
            for s in tetrahedral_centers
            if s.specified == Chem.StereoSpecified.Unspecified
        )
        has_potential_stereocenters = len(tetrahedral_centers) > 0
        total_chiral_count = len(tetrahedral_centers)
        has_chiral_centers = defined_stereo_count > 0

        # B. Geometric double-bond stereocenters (defined vs undefined stereogenic double bonds)
        double_bond_stereo = [
            s for s in stereo_info if s.type == Chem.StereoType.Bond_Double
        ]
        defined_geometric_count = sum(
            1
            for s in double_bond_stereo
            if s.specified == Chem.StereoSpecified.Specified
        )
        undefined_geometric_count = sum(
            1
            for s in double_bond_stereo
            if s.specified == Chem.StereoSpecified.Unspecified
        )
        has_geometric_stereocenters = defined_geometric_count > 0

        # 8. Generate final standardized canonical isomeric SMILES
        standardized_smiles = Chem.MolToSmiles(
            working_mol, isomericSmiles=self.preserve_stereochemistry
        )

        # 9. Generate deterministic structure hash
        structure_hash = hashlib.sha256(
            standardized_smiles.encode("utf-8")
        ).hexdigest()

        return CleanedMoleculeResult(
            original_smiles=raw_smiles,
            canonical_smiles=canonical_raw,
            standardized_smiles=standardized_smiles,
            structure_hash=structure_hash,
            status=status,
            transformations_applied=transformations,
            removed_fragments=removed_fragments,
            has_chiral_centers=has_chiral_centers,
            chiral_centers_count=total_chiral_count,
            has_potential_stereocenters=has_potential_stereocenters,
            defined_stereocenters_count=defined_stereo_count,
            undefined_stereocenters_count=undefined_stereo_count,
            has_geometric_stereocenters=has_geometric_stereocenters,
            geometric_stereocenters_count=defined_geometric_count,
            undefined_geometric_stereocenters_count=undefined_geometric_count,
            formal_charge_before=formal_charge_before,
            formal_charge_after=formal_charge_after,
        )

    def clean_dataframe(
        self,
        df: pd.DataFrame,
        smiles_column: str = "smiles",
        id_column: str = "molecule_chembl_id",
    ) -> pd.DataFrame:
        """
        Process an entire DataFrame of compound records.

        Retains every input row and experimental measurement, while appending
        standardized chemical representations, audit logs, and duplicate structure flags.

        Args:
            df: Input DataFrame containing chemical structures.
            smiles_column: Column name holding the raw SMILES strings.
            id_column: Column name holding the compound identifiers.

        Returns:
            pd.DataFrame: Augmented DataFrame containing all required standardization fields.
        """
        out_df = df.copy()

        # Ensure original_smiles is present
        if "original_smiles" not in out_df.columns:
            out_df["original_smiles"] = out_df[smiles_column]

        canonical_smiles_list: List[Optional[str]] = []
        standardized_smiles_list: List[Optional[str]] = []
        structure_hashes: List[Optional[str]] = []
        transformations_list: List[str] = []
        removed_frags_list: List[str] = []
        statuses: List[str] = []
        errors_list: List[Optional[str]] = []
        has_chiral_centers_list: List[bool] = []
        chiral_centers_count_list: List[int] = []
        has_potential_stereocenters_list: List[bool] = []
        defined_stereocenters_count_list: List[int] = []
        undefined_stereocenters_count_list: List[int] = []
        has_geometric_stereocenters_list: List[bool] = []
        geometric_stereocenters_count_list: List[int] = []
        undefined_geometric_stereocenters_count_list: List[int] = []

        for _, row in out_df.iterrows():
            raw_smi = row[smiles_column]
            result = self.clean_smiles(raw_smi)

            canonical_smiles_list.append(result.canonical_smiles)
            standardized_smiles_list.append(result.standardized_smiles)
            structure_hashes.append(result.structure_hash)
            transformations_list.append(
                json.dumps([t.model_dump() for t in result.transformations_applied])
            )
            removed_frags_list.append(json.dumps(result.removed_fragments))
            statuses.append(result.status.value)
            errors_list.append(result.error_message)
            has_chiral_centers_list.append(result.has_chiral_centers)
            chiral_centers_count_list.append(result.chiral_centers_count)
            has_potential_stereocenters_list.append(result.has_potential_stereocenters)
            defined_stereocenters_count_list.append(result.defined_stereocenters_count)
            undefined_stereocenters_count_list.append(result.undefined_stereocenters_count)
            has_geometric_stereocenters_list.append(result.has_geometric_stereocenters)
            geometric_stereocenters_count_list.append(result.geometric_stereocenters_count)
            undefined_geometric_stereocenters_count_list.append(
                result.undefined_geometric_stereocenters_count
            )

        # Attach new standardized fields
        out_df["canonical_smiles"] = canonical_smiles_list
        out_df["standardized_smiles"] = standardized_smiles_list
        out_df["structure_hash"] = structure_hashes
        out_df["transformations_applied"] = transformations_list
        out_df["removed_fragments"] = removed_frags_list
        out_df["standardization_status"] = statuses
        out_df["standardization_error"] = errors_list
        out_df["has_chiral_centers"] = has_chiral_centers_list
        out_df["chiral_centers_count"] = chiral_centers_count_list
        out_df["has_potential_stereocenters"] = has_potential_stereocenters_list
        out_df["defined_stereocenters_count"] = defined_stereocenters_count_list
        out_df["undefined_stereocenters_count"] = undefined_stereocenters_count_list
        out_df["has_geometric_stereocenters"] = has_geometric_stereocenters_list
        out_df["geometric_stereocenters_count"] = geometric_stereocenters_count_list
        out_df["undefined_geometric_stereocenters_count"] = undefined_geometric_stereocenters_count_list

        # Duplicate structure detection across the dataset
        valid_hashes = out_df["structure_hash"].dropna()
        hash_counts = valid_hashes.value_counts().to_dict()

        out_df["duplicate_structure_count"] = out_df["structure_hash"].map(
            lambda h: hash_counts.get(h, 0) if pd.notnull(h) else 0
        )
        out_df["is_duplicate_structure"] = out_df["duplicate_structure_count"] > 1

        return out_df
