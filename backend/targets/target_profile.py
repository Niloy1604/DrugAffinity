"""Layer 2 — Target Profile Contract for Multi-Target DrugAffinity."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from backend.targets.binding_sites import BindingSiteDefinition
from backend.targets.protein_structures import ProteinStructureSpec
from backend.targets.validation_record import TargetValidationRecord


class TargetProfile(BaseModel):
    """Complete scientific and structural profile for a biological target."""

    # Biological identity
    target_id: str
    target_name: str
    chembl_id: Optional[str] = None
    uniprot_accession: Optional[str] = None
    organism: str = "Homo sapiens"
    target_family: str
    biological_function: str
    cellular_compartment: str

    # Structures, variants & binding sites
    protein_structures: List[ProteinStructureSpec] = Field(default_factory=list)
    binding_sites: List[BindingSiteDefinition] = Field(default_factory=list)
    known_variants: List[str] = Field(default_factory=lambda: ["WT"])
    default_structure_id: str
    default_binding_site_id: str

    # Potency / endpoint & benchmark
    potency_endpoint_name: str
    potency_units: str
    potency_direction: Literal["higher_is_more_potent", "lower_is_stronger"] = "higher_is_more_potent"
    potency_threshold: float
    potency_threshold_justification: str
    prediction_model_id: str
    dataset_version: str

    # AD, docking, safety & biological accessibility policies
    exclude_out_of_domain: bool = True
    docking_protocol_id: str
    require_docking_pass: bool = True
    required_mandatory_safety_endpoints: Tuple[str, ...] = ("hERG_channel_blockade",)
    max_herg_risk_probability: float = 0.70
    min_caco2_logPapp: float = -5.8
    max_sa_score: float = 4.5
    biological_access_requirement: str

    # Validation governance: derived from TargetValidationRecord (never blindly True)
    validation_record: Optional[TargetValidationRecord] = None
    is_scientifically_validated: bool = False
    validation_status_note: str = "UNVALIDATED_TARGET_PROFILE"

    def model_post_init(self, __context: object) -> None:
        if self.validation_record is not None:
            object.__setattr__(
                self,
                "is_scientifically_validated",
                bool(self.validation_record.acceptance_criteria_met),
            )
        elif self.is_scientifically_validated:
            # Governance guard: cannot claim validated without an evidence-backed validation_record
            object.__setattr__(self, "is_scientifically_validated", False)
            object.__setattr__(
                self,
                "validation_status_note",
                "UNVALIDATED_MISSING_VALIDATION_RECORD",
            )

    def get_structure(self, structure_id: Optional[str] = None) -> ProteinStructureSpec:
        sid = structure_id or self.default_structure_id
        for s in self.protein_structures:
            if s.structure_id == sid:
                return s
        raise KeyError(f"Structure '{sid}' not found for target '{self.target_id}'.")

    def get_binding_site(self, binding_site_id: Optional[str] = None) -> BindingSiteDefinition:
        bid = binding_site_id or self.default_binding_site_id
        for b in self.binding_sites:
            if b.binding_site_id == bid:
                return b
        raise KeyError(f"Binding site '{bid}' not found for target '{self.target_id}'.")
