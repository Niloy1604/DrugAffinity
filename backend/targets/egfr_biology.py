"""
Phase 4 — EGFR Kinase Structural Biology, Clinical Mutant Context & Mechanism Profiler.

Provides:
  - Curated EGFR crystal structure registry (WT, L858R, T790M, L858R/T790M, C797S)
    covering ATP-competitive DFG-in and allosteric C-helix-out conformations.
  - Covalent Cys797 warhead detection (acrylamide, chloroacetamide, etc.).
  - Resistance-mutation vulnerability & mechanism-of-action profiling without
    fabricating unvalidated mutant pIC50 predictions.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from rdkit import Chem

BindingSiteType = Literal["ATP_COMPETITIVE_REVERSIBLE", "COVALENT_CYS797", "ALLOSTERIC_C_HELIX_OUT"]


class EgfrCrystalStructureSpec(BaseModel):
    pdb_id: str
    variant: str
    conformation: str
    binding_site: str
    reference_ligand: str
    resolution_angstrom: float
    clinical_note: str


EGFR_CRYSTAL_STRUCTURES: Tuple[EgfrCrystalStructureSpec, ...] = (
    EgfrCrystalStructureSpec(
        pdb_id="4WKQ",
        variant="WT",
        conformation="Active (DFG-in, alphaC-helix-in)",
        binding_site="Orthosteric ATP-binding pocket",
        reference_ligand="Gefitinib",
        resolution_angstrom=1.85,
        clinical_note="Wild-type EGFR ATP pocket; 1st-gen reversible 4-anilinoquinazoline binding mode.",
    ),
    EgfrCrystalStructureSpec(
        pdb_id="1M17",
        variant="WT",
        conformation="Active (DFG-in, alphaC-helix-in)",
        binding_site="Orthosteric ATP-binding pocket",
        reference_ligand="Erlotinib",
        resolution_angstrom=2.60,
        clinical_note="Canonical WT EGFR kinase domain with hinge Met793 hydrogen bonding.",
    ),
    EgfrCrystalStructureSpec(
        pdb_id="2ITV",
        variant="L858R",
        conformation="Active (DFG-in, constitutively active A-loop)",
        binding_site="Orthosteric ATP-binding pocket",
        reference_ligand="AMP-PNP",
        resolution_angstrom=2.47,
        clinical_note="Activation-loop L858R mutation destabilizes inactive state and increases ATP Km.",
    ),
    EgfrCrystalStructureSpec(
        pdb_id="3W2Q",
        variant="T790M",
        conformation="Active (DFG-in)",
        binding_site="Orthosteric ATP-binding pocket (gatekeeper Met790)",
        reference_ligand="Hki-272 / Neratinib",
        resolution_angstrom=2.20,
        clinical_note="Gatekeeper T790M mutation introduces steric clash for 1st-gen quinazolines and increases ATP affinity.",
    ),
    EgfrCrystalStructureSpec(
        pdb_id="4ZAU",
        variant="T790M/L858R",
        conformation="Active (DFG-in, Cys797 covalent)",
        binding_site="Orthosteric ATP-binding pocket + Cys797 thiol",
        reference_ligand="Osimertinib (AZD9291)",
        resolution_angstrom=2.80,
        clinical_note="3rd-gen mutant-selective pyrimidine; covalent Michael addition to Cys797 overcomes T790M.",
    ),
    EgfrCrystalStructureSpec(
        pdb_id="5GNK",
        variant="T790M/L858R/C797S",
        conformation="Inactive (alphaC-helix-out)",
        binding_site="Allosteric pocket (non-ATP-competitive)",
        reference_ligand="EAI045",
        resolution_angstrom=2.80,
        clinical_note="C797S abolishes covalent Cys797 binding; allosteric C-helix-out binders bypass ATP/Cys797 resistance.",
    ),
)

# SMARTS patterns for irreversible Cys797 Michael acceptors / electrophilic warheads
_COVALENT_WARHEAD_SMARTS: Dict[str, str] = {
    "acrylamide_michael_acceptor": "[NX3][CX3](=[OX1])[CH1,CH0]=[CH2,CH1]",
    "chloroacetamide": "[NX3][CX3](=[OX1])[CH2][Cl]",
    "propynamide": "[NX3][CX3](=[OX1])[C]#[C]",
    "vinyl_sulfone": "[SX4](=[OX1])(=[OX1])[C]=[C]",
}

_QUINAZOLINE_SMARTS = "c1ccc2ncncc2c1"
_PYRIMIDINE_SMARTS = "c1cncnc1"


class EgfrBiologyProfile(BaseModel):
    """Variant-aware EGFR structural biology and resistance-mechanism profile."""

    standardized_smiles: str
    detected_covalent_warheads: List[str] = Field(default_factory=list)
    is_covalent_cys797_candidate: bool
    has_4_anilinoquinazoline_core: bool
    has_aminopyrimidine_core: bool
    predicted_binding_mode: BindingSiteType
    recommended_reference_pdbs: List[str] = Field(default_factory=list)
    resistance_risk_notes: List[str] = Field(default_factory=list)
    variant_specific_training_data_available: bool = False
    scientific_limitation_note: str = (
        "T001 EGFR (CHEMBL203) pools assays without mutant-level stratification; "
        "variant-specific pIC50 is not fabricated. Resistance notes reflect structural mechanism only."
    )


class EgfrBiologyProfiler:
    """Profile candidate SMILES against EGFR kinase structural & resistance biology."""

    def __init__(self) -> None:
        self._warhead_patterns = {
            name: Chem.MolFromSmarts(sma) for name, sma in _COVALENT_WARHEAD_SMARTS.items()
        }
        self._quinazoline = Chem.MolFromSmarts(_QUINAZOLINE_SMARTS)
        self._pyrimidine = Chem.MolFromSmarts(_PYRIMIDINE_SMARTS)

    def get_crystal_structures(self) -> List[EgfrCrystalStructureSpec]:
        return list(EGFR_CRYSTAL_STRUCTURES)

    def profile_smiles(self, smiles: str) -> EgfrBiologyProfile:
        if not smiles or not isinstance(smiles, str):
            raise ValueError("SMILES must be a non-empty string.")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES: '{smiles}'")

        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        warheads = [
            name
            for name, pat in self._warhead_patterns.items()
            if pat is not None and mol.HasSubstructMatch(pat)
        ]
        is_covalent = len(warheads) > 0
        has_quinazoline = bool(self._quinazoline and mol.HasSubstructMatch(self._quinazoline))
        has_pyrimidine = bool(self._pyrimidine and mol.HasSubstructMatch(self._pyrimidine))

        notes: List[str] = []
        if is_covalent:
            mode: BindingSiteType = "COVALENT_CYS797"
            pdbs = ["4ZAU", "3W2Q"]
            notes.append(
                f"Electrophilic warhead detected ({', '.join(warheads)}): irreversible Cys797 binding "
                "is vulnerable to C797S resistance mutation."
            )
            if has_pyrimidine and not has_quinazoline:
                notes.append(
                    "Aminopyrimidine + covalent warhead motif (3rd-gen-like): compatible with T790M/L858R."
                )
        else:
            mode = "ATP_COMPETITIVE_REVERSIBLE"
            pdbs = ["4WKQ", "1M17", "2ITV"]
            if has_quinazoline:
                notes.append(
                    "Quinazoline core without covalent warhead (1st-gen-like): susceptible to T790M "
                    "gatekeeper steric clash and increased ATP affinity."
                )
            else:
                notes.append(
                    "Non-covalent scaffold: evaluate 3D docking (Phase 8) against WT (4WKQ), "
                    "T790M (3W2Q), and allosteric C-helix-out (5GNK) pockets."
                )

        return EgfrBiologyProfile(
            standardized_smiles=can_smi,
            detected_covalent_warheads=warheads,
            is_covalent_cys797_candidate=is_covalent,
            has_4_anilinoquinazoline_core=has_quinazoline,
            has_aminopyrimidine_core=has_pyrimidine,
            predicted_binding_mode=mode,
            recommended_reference_pdbs=pdbs,
            resistance_risk_notes=notes,
        )
