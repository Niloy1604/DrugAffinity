"""Layer 2 — Binding-Site Definitions for Multi-Target CADD."""

from __future__ import annotations

from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class BindingSiteDefinition(BaseModel):
    """Target-agnostic binding pocket definition and reference-ligand coordinates."""

    binding_site_id: str
    structure_id: str
    description: str
    center_xyz: Tuple[float, float, float]
    box_size_xyz: Tuple[float, float, float] = (22.0, 22.0, 22.0)
    key_residues: List[str] = Field(default_factory=list)
    reference_ligand_id: Optional[str] = None
    reference_ligand_name: Optional[str] = None
    reference_ligand_smiles: Optional[str] = None
    rmsd_validation_cutoff_angstrom: float = 2.0
