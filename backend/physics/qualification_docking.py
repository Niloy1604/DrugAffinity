"""v3.1 Mandatory Molecular Docking Qualification & Protocol Validation.

Strictly enforces:
  - Target- and protocol-specific reference-ligand redocking validation (RMSD check).
  - Honest DOCKING_NOT_EVALUATED when no docking engine (vina/smina/gnina) is installed.
  - Zero fabricated kcal/mol docking scores or silent fallback passes.
  - Full 18-field docking provenance + future 3D/MD integration hooks.
"""

from __future__ import annotations

import shutil
from typing import Callable, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from backend.cheminformatics.conformers import compute_3d_conformer_descriptors
from backend.physics.sa_score import compute_sa_score

DockingStatus = Literal[
    "DOCKING_EXECUTED",
    "DOCKING_PROTOCOL_VALIDATED",
    "DOCKING_QUALIFIED",
    "DOCKING_PASSED",
    "DOCKING_FAILED",
    "DOCKING_NOT_EVALUATED",
    "DOCKING_PROTOCOL_INVALID",
    "DOCKING_INCONCLUSIVE",
    "BINDING_POSE_INCONCLUSIVE",
]


class DockingProtocolValidation(BaseModel):
    """Protocol validation record (e.g. Gefitinib redocking in EGFR PDB 4WKQ)."""

    target_protein_id: str = "Human EGFR (CHEMBL203 / P00533)"
    target_pdb_id: str = "4WKQ"
    structure_source: str = "RCSB PDB (4WKQ: EGFR kinase domain)"
    protein_structure_version: str = "PDB_4WKQ_v1"
    protein_prep_details: str = "Polar hydrogens, Gasteiger/AMBER charges, water removal outside pocket"
    target_variant: str = "WT (intracellular tyrosine kinase domain)"
    binding_site_definition: str = "ATP-competitive hinge pocket centered on co-crystallized Gefitinib"
    binding_site_coordinates: Tuple[float, float, float] = (1.5, 19.2, 32.8)
    binding_site_box_size: Tuple[float, float, float] = (22.0, 22.0, 22.0)

    reference_ligand_id: str = "IRE (Gefitinib)"
    reference_redock_rmsd_angstrom: Optional[float] = None
    reference_redock_score_kcal_mol: Optional[float] = None
    rmsd_acceptance_cutoff_angstrom: float = 2.0
    protocol_valid: bool = False
    validation_note: str = "Not validated (no docking engine executed)."


class DockingQualificationRecord(BaseModel):
    """Complete 18-field docking & binding evidence record (Section G + Section 12 3D hooks)."""

    target_protein_id: str = "Human EGFR (CHEMBL203 / P00533)"
    target_pdb_id: str = "4WKQ"
    structure_source: str = "RCSB PDB (4WKQ)"
    protein_structure_version: str = "PDB_4WKQ_v1"
    protein_prep_details: str = "Not executed (no docking engine)"
    target_variant: str = "WT (intracellular kinase domain)"
    binding_site_definition: str = "ATP-competitive hinge pocket"
    binding_site_coordinates: Tuple[float, float, float] = (1.5, 19.2, 32.8)

    ligand_prep_method: str = "RDKit ETKDGv3 + MMFF94 conformer"
    protonation_tautomer_assumptions: str = "Major microspecies at physiological pH 7.4"
    docking_software: Optional[str] = None
    docking_version: Optional[str] = None
    scoring_function: Optional[str] = None

    docking_score_kcal_mol: Optional[float] = None
    docking_score_units: str = "kcal/mol"
    docking_score_direction: str = "Lower (more negative) kcal/mol indicates stronger predicted binding; NOT experimental Kd/IC50."
    best_pose_coordinates_path: Optional[str] = None
    pose_confidence_or_validation: str = "NOT_EVALUATED"

    hydrogen_bonds: List[str] = Field(default_factory=list)
    hydrophobic_interactions: List[str] = Field(default_factory=list)
    contact_residues: List[str] = Field(default_factory=list)
    salt_bridges: List[str] = Field(default_factory=list)
    steric_clashes: List[str] = Field(default_factory=list)
    binding_site_compatibility: str = "NOT_EVALUATED"
    reference_ligand_comparison: str = "NOT_EVALUATED"

    docking_status: DockingStatus = "DOCKING_NOT_EVALUATED"
    protocol_validated: bool = False
    protocol_fingerprint: Optional[str] = None
    reproducibility_seed: int = 42
    conformer_3d_prepared: bool = False
    sa_score: Optional[float] = None

    # Future 3D / MD hooks (Section 12)
    interaction_fingerprint: Optional[str] = None
    md_trajectory_ref: Optional[str] = None
    docking_limitations: str = (
        "Docking scores are static scoring-function estimates, NOT experimental binding affinity or cellular inhibition."
    )


def detect_available_docking_engine() -> Optional[str]:
    """Return installed docking binary or Python package name, else None."""
    for exe in ("gnina", "smina", "vina"):
        if shutil.which(exe):
            return exe
    try:
        import vina  # noqa: F401
        return "python-vina"
    except ImportError:
        return None


def evaluate_docking_qualification(
    smiles: str,
    *,
    protocol: Optional[DockingProtocolValidation] = None,
    docking_executor: Optional[Callable[[str, DockingProtocolValidation], DockingQualificationRecord]] = None,
    reproducibility_seed: int = 42,
) -> DockingQualificationRecord:
    """
    Evaluate mandatory docking qualification.
    Never fabricates a docking score or passes Gate 4 when no engine is available.
    """
    conf = compute_3d_conformer_descriptors(smiles)
    sa = compute_sa_score(smiles)
    prot = protocol or DockingProtocolValidation()

    # If a caller supplies an explicit validated executor (e.g., Kaggle vina or test fixture)
    if docking_executor is not None:
        if not prot.protocol_valid or (
            prot.reference_redock_rmsd_angstrom is not None
            and prot.reference_redock_rmsd_angstrom > prot.rmsd_acceptance_cutoff_angstrom
        ):
            return DockingQualificationRecord(
                target_protein_id=prot.target_protein_id,
                target_pdb_id=prot.target_pdb_id,
                structure_source=prot.structure_source,
                protein_structure_version=prot.protein_structure_version,
                protein_prep_details=prot.protein_prep_details,
                target_variant=prot.target_variant,
                binding_site_definition=prot.binding_site_definition,
                binding_site_coordinates=prot.binding_site_coordinates,
                docking_status="DOCKING_PROTOCOL_INVALID",
                pose_confidence_or_validation=f"PROTOCOL_INVALID: {prot.validation_note}",
                binding_site_compatibility="PROTOCOL_INVALID",
                reference_ligand_comparison=f"Ref redock RMSD={prot.reference_redock_rmsd_angstrom} A",
                conformer_3d_prepared=(conf.conformer_status == "SUCCESS"),
                sa_score=float(sa.sa_score),
                reproducibility_seed=reproducibility_seed,
            )
        rec = docking_executor(smiles, prot)
        return rec.model_copy(
            update={
                "conformer_3d_prepared": (conf.conformer_status == "SUCCESS"),
                "sa_score": float(sa.sa_score),
                "reproducibility_seed": reproducibility_seed,
            }
        )

    engine = detect_available_docking_engine()
    if engine is None:
        return DockingQualificationRecord(
            target_protein_id=prot.target_protein_id,
            target_pdb_id=prot.target_pdb_id,
            structure_source=prot.structure_source,
            protein_structure_version=prot.protein_structure_version,
            protein_prep_details="External docking binary (vina/smina/gnina) not installed; 3D conformer prepared only.",
            target_variant=prot.target_variant,
            binding_site_definition=prot.binding_site_definition,
            binding_site_coordinates=prot.binding_site_coordinates,
            docking_software=None,
            docking_score_kcal_mol=None,
            docking_status="DOCKING_NOT_EVALUATED",
            pose_confidence_or_validation="DOCKING_ENGINE_UNAVAILABLE (no fabricated score)",
            binding_site_compatibility="NOT_EVALUATED",
            reference_ligand_comparison="NOT_EVALUATED",
            conformer_3d_prepared=(conf.conformer_status == "SUCCESS"),
            sa_score=float(sa.sa_score),
            reproducibility_seed=reproducibility_seed,
        )

    # Engine detected on PATH/env, but if protocol isn't validated yet, refuse to pass silently
    if not prot.protocol_valid:
        return DockingQualificationRecord(
            target_protein_id=prot.target_protein_id,
            target_pdb_id=prot.target_pdb_id,
            structure_source=prot.structure_source,
            protein_structure_version=prot.protein_structure_version,
            protein_prep_details=prot.protein_prep_details,
            target_variant=prot.target_variant,
            binding_site_definition=prot.binding_site_definition,
            binding_site_coordinates=prot.binding_site_coordinates,
            docking_software=engine,
            docking_status="DOCKING_PROTOCOL_INVALID",
            pose_confidence_or_validation=f"Reference redocking validation required: {prot.validation_note}",
            conformer_3d_prepared=(conf.conformer_status == "SUCCESS"),
            sa_score=float(sa.sa_score),
            reproducibility_seed=reproducibility_seed,
        )

    return DockingQualificationRecord(
        target_protein_id=prot.target_protein_id,
        target_pdb_id=prot.target_pdb_id,
        docking_software=engine,
        docking_status="DOCKING_NOT_EVALUATED",
        pose_confidence_or_validation="No receptor PDBQT / docking executor configured for runtime.",
        conformer_3d_prepared=(conf.conformer_status == "SUCCESS"),
        sa_score=float(sa.sa_score),
        reproducibility_seed=reproducibility_seed,
    )
