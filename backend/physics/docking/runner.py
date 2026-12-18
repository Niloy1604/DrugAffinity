"""Layer 1 — Target-Agnostic Docking Runner with Multi-Target Provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional
from pydantic import BaseModel

from backend.physics.docking.adapters import DockingEngineAdapter, VinaAdapter
from backend.physics.ligand_preparation import PreparedLigandRecord, prepare_ligand_for_docking
from backend.physics.protein_preparation import PreparedProteinRecord, prepare_protein_structure
from backend.physics.qualification_docking import DockingProtocolValidation, DockingQualificationRecord
from backend.targets.target_profile import TargetProfile


class MultiTargetDockingProvenance(BaseModel):
    target_id: str
    target_variant: str
    protein_structure_id: str
    binding_site_id: str
    docking_protocol_id: str
    prediction_model_id: str
    dataset_version: str
    evaluation_run_id: str
    protein_prep: Optional[PreparedProteinRecord] = None
    ligand_prep: Optional[PreparedLigandRecord] = None
    docking_record: DockingQualificationRecord


class TargetAgnosticDockingRunner:
    """
    Executes protein prep + ligand prep + docking for ANY TargetProfile
    without hardcoding target biology in the docking engine.
    """

    def __init__(self, *, adapter: Optional[DockingEngineAdapter] = None) -> None:
        self._adapter = adapter or VinaAdapter()

    def run_for_target(
        self,
        *,
        target_profile: TargetProfile,
        ligand_smiles: str,
        evaluation_run_id: str,
        structure_id: Optional[str] = None,
        binding_site_id: Optional[str] = None,
        pdb_path: Optional[Path] = None,
        receptor_pdbqt_path: Optional[Path] = None,
        retain_water_ids: Optional[List[str]] = None,
        output_dir: Optional[Path] = None,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        protocol: Optional[DockingProtocolValidation] = None,
        custom_executor: Optional[Callable[[str, DockingProtocolValidation], DockingQualificationRecord]] = None,
        seed: int = 42,
    ) -> MultiTargetDockingProvenance:
        struct = target_profile.get_structure(structure_id)
        site = target_profile.get_binding_site(binding_site_id)
        prot_rec = prepare_protein_structure(
            target_id=target_profile.target_id,
            structure=struct,
            binding_site=site,
            pdb_path=pdb_path,
            output_pdbqt_path=(output_dir / f"{struct.structure_id}_prepared.pdbqt") if output_dir else None,
            receptor_pdbqt_path=receptor_pdbqt_path,
            retain_water_ids=retain_water_ids,
        )
        lig_out = (output_dir / "ligand_prepared.pdbqt") if output_dir else None
        lig_rec = prepare_ligand_for_docking(ligand_smiles, output_pdbqt_path=lig_out, seed=seed)
        if lig_out and lig_rec.structure_hash and lig_rec.ligand_pdbqt_path:
            named_lig = output_dir / f"{lig_rec.structure_hash}_prepared.pdbqt"
            if named_lig != lig_out:
                named_lig.write_text(Path(lig_rec.ligand_pdbqt_path).read_text(encoding="utf-8"), encoding="utf-8")
                lig_rec.ligand_pdbqt_path = str(named_lig)

        val_rec = target_profile.validation_record
        prot_val = protocol or DockingProtocolValidation(
            target_protein_id=f"{target_profile.target_name} ({target_profile.chembl_id or target_profile.target_id})",
            target_pdb_id=struct.pdb_id,
            structure_source=struct.source,
            protein_structure_version=struct.structure_version,
            protein_prep_details=struct.default_prep_protocol,
            target_variant=struct.variant_id,
            binding_site_definition=site.description,
            binding_site_coordinates=site.center_xyz,
            binding_site_box_size=site.box_size_xyz,
            reference_ligand_id=site.reference_ligand_id or "UNSPECIFIED",
            rmsd_validation_cutoff_angstrom=site.rmsd_validation_cutoff_angstrom,
            protocol_valid=bool(val_rec and val_rec.redocking_passed),
            reference_redock_rmsd_angstrom=val_rec.redocking_rmsd_angstrom if val_rec else None,
            reference_redock_score_kcal_mol=val_rec.redocking_score_kcal_mol if val_rec else None,
        )

        if custom_executor is not None:
            if not prot_val.protocol_valid or (
                prot_val.reference_redock_rmsd_angstrom is not None
                and prot_val.reference_redock_rmsd_angstrom > prot_val.rmsd_validation_cutoff_angstrom
            ):
                d_rec = DockingQualificationRecord(
                    target_protein_id=prot_val.target_protein_id,
                    target_pdb_id=prot_val.target_pdb_id,
                    target_variant=struct.variant_id,
                    binding_site_definition=site.description,
                    binding_site_coordinates=site.center_xyz,
                    docking_status="DOCKING_PROTOCOL_INVALID",
                    pose_confidence_or_validation=f"Protocol invalid for {target_profile.target_id}",
                    conformer_3d_prepared=lig_rec.conformer_3d_prepared,
                    reproducibility_seed=seed,
                )
            else:
                d_rec = custom_executor(lig_rec.standardized_smiles or ligand_smiles, prot_val)
        else:
            d_rec = self._adapter.dock(
                protein=prot_rec,
                binding_site=site,
                ligand=lig_rec,
                protocol=prot_val,
                seed=seed,
                exhaustiveness=exhaustiveness,
                num_modes=num_modes,
                output_dir=output_dir,
            )

        return MultiTargetDockingProvenance(
            target_id=target_profile.target_id,
            target_variant=struct.variant_id,
            protein_structure_id=struct.structure_id,
            binding_site_id=site.binding_site_id,
            docking_protocol_id=target_profile.docking_protocol_id,
            prediction_model_id=target_profile.prediction_model_id,
            dataset_version=target_profile.dataset_version,
            evaluation_run_id=evaluation_run_id,
            protein_prep=prot_rec,
            ligand_prep=lig_rec,
            docking_record=d_rec,
        )
