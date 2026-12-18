"""
Phase 3 — Deterministic RDKit ETKDGv3 3D Conformer & Shape Descriptors.

Generates MMFF94-minimized (with UFF fallback) 3D conformers from SMILES and
computes 3D molecular shape, inertial, and surface descriptors.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Descriptors3D


class Conformer3DDescriptors(BaseModel):
    """Schema-validated 3D conformational descriptor summary."""

    smiles: str
    conformer_status: Literal["SUCCESS", "FAILED"]
    force_field_used: Literal["MMFF94", "UFF", "NONE"]
    n_atoms_with_h: int
    npr1: float
    npr2: float
    pmi1: float
    pmi2: float
    pmi3: float
    asphericity: float
    eccentricity: float
    inertial_shape_factor: float
    radius_of_gyration: float
    spherocity_index: float
    labute_asa: float
    error_message: str | None = None


def compute_3d_conformer_descriptors(
    smiles: str,
    *,
    random_seed: int = 42,
    max_iters: int = 200,
) -> Conformer3DDescriptors:
    """Generate a deterministic ETKDGv3 3D conformer and compute 3D shape descriptors."""
    if not smiles or not isinstance(smiles, str):
        raise ValueError("SMILES must be a non-empty string.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: '{smiles}'")

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid == -1:
        # Fallback to random coordinates if distance geometry fails on strained rings
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params)
    if cid == -1:
        return Conformer3DDescriptors(
            smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
            conformer_status="FAILED",
            force_field_used="NONE",
            n_atoms_with_h=mol_h.GetNumAtoms(),
            npr1=0.0,
            npr2=0.0,
            pmi1=0.0,
            pmi2=0.0,
            pmi3=0.0,
            asphericity=0.0,
            eccentricity=0.0,
            inertial_shape_factor=0.0,
            radius_of_gyration=0.0,
            spherocity_index=0.0,
            labute_asa=float(Descriptors.LabuteASA(mol)),
            error_message="ETKDGv3 3D embedding failed.",
        )

    ff_used: Literal["MMFF94", "UFF", "NONE"] = "NONE"
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=max_iters)
        ff_used = "MMFF94"
    else:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
        ff_used = "UFF"

    return Conformer3DDescriptors(
        smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
        conformer_status="SUCCESS",
        force_field_used=ff_used,
        n_atoms_with_h=mol_h.GetNumAtoms(),
        npr1=float(Descriptors3D.NPR1(mol_h)),
        npr2=float(Descriptors3D.NPR2(mol_h)),
        pmi1=float(Descriptors3D.PMI1(mol_h)),
        pmi2=float(Descriptors3D.PMI2(mol_h)),
        pmi3=float(Descriptors3D.PMI3(mol_h)),
        asphericity=float(Descriptors3D.Asphericity(mol_h)),
        eccentricity=float(Descriptors3D.Eccentricity(mol_h)),
        inertial_shape_factor=float(Descriptors3D.InertialShapeFactor(mol_h)),
        radius_of_gyration=float(Descriptors3D.RadiusOfGyration(mol_h)),
        spherocity_index=float(Descriptors3D.SpherocityIndex(mol_h)),
        labute_asa=float(Descriptors.LabuteASA(mol)),
    )
