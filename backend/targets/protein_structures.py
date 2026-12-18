"""Layer 2 — Protein Structure Specifications for Multi-Target CADD."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class ProteinStructureSpec(BaseModel):
    """Target-agnostic protein structure & preparation specification."""

    structure_id: str
    pdb_id: str
    source: str = "RCSB PDB"
    structure_version: str
    resolution_angstrom: Optional[float] = None
    chains: List[str] = Field(default_factory=lambda: ["A"])
    domain_description: str
    variant_id: str = "WT"
    co_crystallized_ligand_id: Optional[str] = None
    default_prep_protocol: str = (
        "Retain target chain, add polar hydrogens at pH 7.4, assign Gasteiger/AMBER charges, remove bulk waters."
    )
