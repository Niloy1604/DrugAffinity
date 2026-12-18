"""Layer 2 — Evidence-Backed Target Scientific Validation Record."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class TargetValidationRecord(BaseModel):
    """Structured scientific validation evidence for a biological target profile."""

    target_id: str
    protein_structure_id: str
    protein_structure_version: str
    pdb_id: str
    chain_id: str
    construct_description: str

    binding_site_id: str
    binding_site_center_xyz: Tuple[float, float, float]
    binding_site_box_size_xyz: Tuple[float, float, float]

    reference_ligand_id: str
    reference_ligand_name: str
    reference_ligand_smiles: str

    preparation_protocol: str
    preparation_protocol_version: str

    docking_engine: Optional[str] = None
    docking_engine_version: Optional[str] = None
    docking_parameters: Dict[str, Any] = Field(default_factory=dict)

    redocking_executed: bool = False
    redocking_score_kcal_mol: Optional[float] = None
    redocking_rmsd_angstrom: Optional[float] = None
    rmsd_method: str = "Symmetry-aware heavy-atom in-situ RMSD (no rigid-body alignment)"
    rmsd_cutoff_angstrom: float = 2.0
    redocking_passed: bool = False

    benchmark_dataset: str = "UNCURATED"
    benchmark_evaluation_summary: str = "No retrospective benchmark evaluated."

    known_limitations: List[str] = Field(default_factory=list)
    validation_date: Optional[str] = None
    provenance_artifact_path: Optional[str] = None
    acceptance_criteria_met: bool = False
