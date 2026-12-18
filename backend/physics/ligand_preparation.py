"""Layer 1 — Target-Agnostic Ligand Preparation (Standardization, Stereochemistry, 3D Conformer & PDBQT)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from backend.cheminformatics.conformers import compute_3d_conformer_descriptors
from backend.preprocessing.cleaner import MolecularCleaner, StandardizationStatus


class PreparedLigandRecord(BaseModel):
    original_smiles: str
    canonical_smiles: Optional[str] = None
    isomeric_smiles: Optional[str] = None
    standardized_smiles: Optional[str] = None
    structure_hash: Optional[str] = None
    stereochemistry_preserved: bool = True
    assigned_chiral_centers: int = 0
    unassigned_chiral_centers: int = 0
    protonation_assumption: str = "Neutralized parent form (physiological pH 7.4 microspecies assumption)"
    tautomer_state: str = "Input/canonical RDKit Kekule tautomer preserved (not enumerated)"
    conformer_3d_prepared: bool = False
    force_field_used: str = "MMFF94/ETKDGv3"
    geometry_optimized: bool = False
    conformer_energy_kcal_mol: Optional[float] = None
    charges_and_atom_types: str = "Gasteiger partial charges + AutoDock4 atom types (Meeko 0.9.0)"
    ligand_pdbqt_path: Optional[str] = None
    ligand_prep_id: Optional[str] = None
    original_to_prepared_mapping: Dict[str, Any] = Field(default_factory=dict)
    preparation_warnings: List[str] = Field(default_factory=list)
    prep_status: str


def prepare_ligand_for_docking(
    smiles: str,
    *,
    output_pdbqt_path: Optional[Path] = None,
    seed: int = 42,
) -> PreparedLigandRecord:
    """
    Standardize ligand (preserving stereochemistry), generate deterministic ETKDGv3+MMFF94 3D conformer,
    and prepare AutoDock PDBQT via Meeko.
    """
    cleaner = MolecularCleaner(strip_salts=True, neutralize_charges=True, preserve_stereochemistry=True)
    cleaned = cleaner.clean_smiles(smiles)
    if (
        cleaned.status in (StandardizationStatus.FAILED_INVALID_SMILES, StandardizationStatus.FAILED_VALENCE_ERROR)
        or not cleaned.standardized_smiles
        or not cleaned.structure_hash
    ):
        return PreparedLigandRecord(
            original_smiles=smiles,
            stereochemistry_preserved=False,
            prep_status=f"FAILED_INVALID_LIGAND ({cleaned.status.value})",
        )

    mol_orig = Chem.MolFromSmiles(smiles)
    mol_std = Chem.MolFromSmiles(cleaned.standardized_smiles)
    if mol_std is None:
        return PreparedLigandRecord(
            original_smiles=smiles,
            stereochemistry_preserved=False,
            prep_status="FAILED_INVALID_LIGAND (RDKit MolFromSmiles failed)",
        )

    canonical_smi = Chem.MolToSmiles(mol_std, isomericSmiles=False, canonical=True)
    isomeric_smi = Chem.MolToSmiles(mol_std, isomericSmiles=True, canonical=True)
    chiral_centers = Chem.FindMolChiralCenters(mol_std, includeUnassigned=True)
    assigned_chiral = sum(1 for _, cfg in chiral_centers if cfg in ("R", "S"))
    unassigned_chiral = sum(1 for _, cfg in chiral_centers if cfg == "?")
    warnings: List[str] = []
    if unassigned_chiral > 0:
        warnings.append(f"{unassigned_chiral} unassigned chiral center(s) in input SMILES.")

    conf = compute_3d_conformer_descriptors(cleaned.standardized_smiles)
    if conf.conformer_status != "SUCCESS":
        return PreparedLigandRecord(
            original_smiles=smiles,
            canonical_smiles=canonical_smi,
            isomeric_smiles=isomeric_smi,
            standardized_smiles=cleaned.standardized_smiles,
            structure_hash=cleaned.structure_hash,
            assigned_chiral_centers=assigned_chiral,
            unassigned_chiral_centers=unassigned_chiral,
            conformer_3d_prepared=False,
            force_field_used=conf.force_field_used,
            preparation_warnings=warnings,
            prep_status=f"CONFORMER_FAILED ({conf.conformer_status})",
        )

    # Build deterministic 3D RDKit Mol with explicit Hs for Meeko PDBQT preparation
    mol_3d = Chem.AddHs(mol_std)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    embed_rc = AllChem.EmbedMolecule(mol_3d, params)
    if embed_rc != 0:
        return PreparedLigandRecord(
            original_smiles=smiles,
            canonical_smiles=canonical_smi,
            isomeric_smiles=isomeric_smi,
            standardized_smiles=cleaned.standardized_smiles,
            structure_hash=cleaned.structure_hash,
            assigned_chiral_centers=assigned_chiral,
            unassigned_chiral_centers=unassigned_chiral,
            conformer_3d_prepared=False,
            force_field_used="ETKDGv3",
            preparation_warnings=warnings + ["ETKDGv3 embedding returned non-zero status."],
            prep_status="CONFORMER_FAILED (ETKDGv3_EMBED_FAILED)",
        )

    geom_opt = False
    energy_kcal: Optional[float] = None
    ff_used = "ETKDGv3"
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            props = AllChem.MMFFGetMoleculeProperties(mol_3d)
            ff = AllChem.MMFFGetMoleculeForceField(mol_3d, props)
            if ff is not None:
                ff.Minimize(maxIts=500)
                energy_kcal = round(float(ff.CalcEnergy()), 4)
                geom_opt = True
                ff_used = "MMFF94/ETKDGv3"
        if not geom_opt:
            uff = AllChem.UFFGetMoleculeForceField(mol_3d)
            if uff is not None:
                uff.Minimize(maxIts=500)
                energy_kcal = round(float(uff.CalcEnergy()), 4)
                geom_opt = True
                ff_used = "UFF/ETKDGv3"
    except Exception as exc:
        warnings.append(f"Force-field minimization warning: {exc}")

    # Verify stereochemistry preservation after 3D embedding
    isomeric_3d = Chem.MolToSmiles(Chem.RemoveHs(mol_3d), isomericSmiles=True, canonical=True)
    stereo_ok = (isomeric_3d == isomeric_smi)
    if not stereo_ok:
        warnings.append(f"Isomeric SMILES changed after 3D prep: {isomeric_smi} -> {isomeric_3d}")

    # Prepare PDBQT via Meeko
    pdbqt_path_str: Optional[str] = None
    prep_id: Optional[str] = None
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        mk_prep = MoleculePreparation()
        mol_setups = mk_prep.prepare(mol_3d)
        pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
        if not is_ok:
            warnings.append(f"Meeko PDBQT writer warning: {err_msg}")
            return PreparedLigandRecord(
                original_smiles=smiles,
                canonical_smiles=canonical_smi,
                isomeric_smiles=isomeric_smi,
                standardized_smiles=cleaned.standardized_smiles,
                structure_hash=cleaned.structure_hash,
                stereochemistry_preserved=stereo_ok,
                assigned_chiral_centers=assigned_chiral,
                unassigned_chiral_centers=unassigned_chiral,
                conformer_3d_prepared=True,
                force_field_used=ff_used,
                geometry_optimized=geom_opt,
                conformer_energy_kcal_mol=energy_kcal,
                preparation_warnings=warnings,
                prep_status=f"FAILED_LIGAND_PDBQT ({err_msg})",
            )
        prep_id = hashlib.sha256(pdbqt_str.encode("utf-8")).hexdigest()[:16]
        if output_pdbqt_path is not None:
            output_pdbqt_path.parent.mkdir(parents=True, exist_ok=True)
            output_pdbqt_path.write_text(pdbqt_str, encoding="utf-8")
            pdbqt_path_str = str(output_pdbqt_path)
    except ImportError as exc:
        warnings.append(f"Meeko not installed; PDBQT skipped: {exc}")

    mapping = {
        "input_formula": rdMolDescriptors.CalcMolFormula(mol_orig) if mol_orig else None,
        "prepared_formula": rdMolDescriptors.CalcMolFormula(mol_std),
        "input_heavy_atoms": mol_orig.GetNumHeavyAtoms() if mol_orig else None,
        "prepared_heavy_atoms": mol_std.GetNumHeavyAtoms(),
        "prepared_formal_charge": Chem.GetFormalCharge(mol_std),
        "stereochemistry_preserved": stereo_ok,
    }

    return PreparedLigandRecord(
        original_smiles=smiles,
        canonical_smiles=canonical_smi,
        isomeric_smiles=isomeric_smi,
        standardized_smiles=cleaned.standardized_smiles,
        structure_hash=cleaned.structure_hash,
        stereochemistry_preserved=stereo_ok,
        assigned_chiral_centers=assigned_chiral,
        unassigned_chiral_centers=unassigned_chiral,
        conformer_3d_prepared=True,
        force_field_used=ff_used,
        geometry_optimized=geom_opt,
        conformer_energy_kcal_mol=energy_kcal,
        ligand_pdbqt_path=pdbqt_path_str,
        ligand_prep_id=prep_id,
        original_to_prepared_mapping=mapping,
        preparation_warnings=warnings,
        prep_status="LIGAND_READY",
    )
