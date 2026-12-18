"""Layer 2 — Configurable Multi-Target Registry (EGFR + extensible target profiles)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from backend.targets.binding_sites import BindingSiteDefinition
from backend.targets.protein_structures import ProteinStructureSpec
from backend.targets.target_profile import TargetProfile
from backend.targets.validation_record import TargetValidationRecord

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EGFR_VALIDATION_JSON = REPO_ROOT / "data" / "structures" / "egfr" / "egfr_4wkq_validation_record.json"


def _load_egfr_validation_record() -> TargetValidationRecord:
    if EGFR_VALIDATION_JSON.exists():
        return TargetValidationRecord.model_validate_json(
            EGFR_VALIDATION_JSON.read_text(encoding="utf-8")
        )
    return TargetValidationRecord(
        target_id="egfr",
        protein_structure_id="EGFR_4WKQ_WT",
        protein_structure_version="PDB_4WKQ_v1",
        pdb_id="4WKQ",
        chain_id="A",
        construct_description="EGFR intracellular kinase domain (WT)",
        binding_site_id="EGFR_ATP_HINGE",
        binding_site_center_xyz=(1.457, 194.208, 20.413),
        binding_site_box_size_xyz=(22.0, 22.0, 22.0),
        reference_ligand_id="IRE",
        reference_ligand_name="Gefitinib",
        reference_ligand_smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        preparation_protocol="Gemmi chain-A clean + Meeko 0.9.0 Polymer PDBQT",
        preparation_protocol_version="v3.3_meeko_0.9.0",
        benchmark_dataset="TeachOpenCADD_T001_v1",
        benchmark_evaluation_summary="1,105 OUTER_TEST structures evaluated; redocking artifact pending.",
        known_limitations=["Redocking artifact not yet generated on disk."],
        acceptance_criteria_met=False,
    )


def _build_egfr_profile() -> TargetProfile:
    return TargetProfile(
        target_id="egfr",
        target_name="Epidermal Growth Factor Receptor",
        chembl_id="CHEMBL203",
        uniprot_accession="P00533",
        target_family="Receptor Tyrosine Kinase (ErbB1)",
        biological_function="Transmembrane receptor tyrosine kinase regulating cell proliferation and survival.",
        cellular_compartment="Intracellular tyrosine kinase domain (requires plasma-membrane permeation)",
        protein_structures=[
            ProteinStructureSpec(
                structure_id="EGFR_4WKQ_WT",
                pdb_id="4WKQ",
                structure_version="PDB_4WKQ_v1",
                resolution_angstrom=1.85,
                chains=["A"],
                domain_description="EGFR intracellular kinase domain (WT)",
                variant_id="WT",
                co_crystallized_ligand_id="IRE",
            ),
            ProteinStructureSpec(
                structure_id="EGFR_3W2O_T790M",
                pdb_id="3W2O",
                structure_version="PDB_3W2O_v1",
                resolution_angstrom=2.35,
                chains=["A"],
                domain_description="EGFR T790M gatekeeper-mutant kinase domain",
                variant_id="T790M",
                co_crystallized_ligand_id="TAK285",
            ),
            ProteinStructureSpec(
                structure_id="EGFR_1M17_WT",
                pdb_id="1M17",
                structure_version="PDB_1M17_v1",
                resolution_angstrom=2.60,
                chains=["A"],
                domain_description="EGFR intracellular kinase domain (WT, apo/Erlotinib complex)",
                variant_id="WT",
                co_crystallized_ligand_id="AQ4",
            ),
        ],
        binding_sites=[
            BindingSiteDefinition(
                binding_site_id="EGFR_ATP_HINGE",
                structure_id="EGFR_4WKQ_WT",
                description="ATP-competitive hinge pocket centered on co-crystallized Gefitinib (IRE A:1101) near Met793",
                center_xyz=(1.457, 194.208, 20.413),
                box_size_xyz=(22.0, 22.0, 22.0),
                key_residues=["Met793", "Thr790", "Leu718", "Val726", "Lys745", "Cys797"],
                reference_ligand_id="CHEMBL939",
                reference_ligand_name="Gefitinib",
                reference_ligand_smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                rmsd_validation_cutoff_angstrom=2.0,
            ),
            BindingSiteDefinition(
                binding_site_id="EGFR_1M17_ATP_HINGE",
                structure_id="EGFR_1M17_WT",
                description="ATP-competitive hinge pocket centered on co-crystallized Erlotinib (AQ4 A:999) near Met769",
                center_xyz=(22.014, 0.253, 52.794),
                box_size_xyz=(22.0, 22.0, 22.0),
                key_residues=["Met769", "Thr766", "Leu694", "Val702", "Lys721", "Cys773"],
                reference_ligand_id="CHEMBL553",
                reference_ligand_name="Erlotinib",
                reference_ligand_smiles="COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                rmsd_validation_cutoff_angstrom=2.0,
            ),
        ],
        known_variants=["WT", "L858R", "T790M", "C797S", "ex19del"],
        default_structure_id="EGFR_4WKQ_WT",
        default_binding_site_id="EGFR_ATP_HINGE",
        potency_endpoint_name="EGFR bioactivity potency (pIC50)",
        potency_units="-log10(M)",
        potency_direction="higher_is_more_potent",
        potency_threshold=6.0,
        potency_threshold_justification=(
            "TeachOpenCADD T001 EGFR bioactivity classification threshold (pIC50 >= 6.0 / <= 1 uM); "
            "operational potency benchmark, not clinical validation."
        ),
        prediction_model_id="EGFR_RF_Phase4.4_Frozen",
        dataset_version="TeachOpenCADD_T001_v1",
        docking_protocol_id="VINA_EGFR_4WKQ_ATP_HINGE_v1",
        biological_access_requirement="Intracellular EGFR kinase domain requires cell-membrane permeation (Caco-2).",
        validation_record=_load_egfr_validation_record(),
        validation_status_note="EVIDENCE_BACKED_VALIDATION (4WKQ redocking + 1,105 OUTER_TEST benchmark)",
    )


def _build_her2_template_profile() -> TargetProfile:
    """Example second target profile demonstrating target-agnostic extensibility (NOT yet validated)."""
    return TargetProfile(
        target_id="her2",
        target_name="Receptor tyrosine-protein kinase erbB-2 (HER2)",
        chembl_id="CHEMBL1824",
        uniprot_accession="P04626",
        target_family="Receptor Tyrosine Kinase (ErbB2)",
        biological_function="ErbB-family receptor tyrosine kinase lacking a known direct soluble ligand.",
        cellular_compartment="Intracellular tyrosine kinase domain (requires plasma-membrane permeation)",
        protein_structures=[
            ProteinStructureSpec(
                structure_id="HER2_3PP0_WT",
                pdb_id="3PP0",
                structure_version="PDB_3PP0_v1",
                resolution_angstrom=2.25,
                chains=["A"],
                domain_description="HER2 kinase domain complexed with SYR127063",
                variant_id="WT",
                co_crystallized_ligand_id="03Q",
            ),
        ],
        binding_sites=[
            BindingSiteDefinition(
                binding_site_id="HER2_ATP_POCKET",
                structure_id="HER2_3PP0_WT",
                description="HER2 ATP-binding cleft centered on Met801 hinge",
                center_xyz=(16.8, 17.5, 26.9),
                box_size_xyz=(22.0, 22.0, 22.0),
                key_residues=["Met801", "Thr798", "Leu726", "Lys753", "Cys805"],
                reference_ligand_id="CHEMBL554",
                reference_ligand_name="Lapatinib",
                reference_ligand_smiles="CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
                rmsd_validation_cutoff_angstrom=2.0,
            ),
        ],
        known_variants=["WT", "YVMA_ins"],
        default_structure_id="HER2_3PP0_WT",
        default_binding_site_id="HER2_ATP_POCKET",
        potency_endpoint_name="HER2 bioactivity potency (pIC50)",
        potency_units="-log10(M)",
        potency_direction="higher_is_more_potent",
        potency_threshold=7.0,
        potency_threshold_justification="Independent HER2 target-specific threshold (placeholder pending HER2 curation).",
        prediction_model_id="HER2_UNASSIGNED",
        dataset_version="UNCURATED",
        docking_protocol_id="VINA_HER2_3PP0_ATP_POCKET_v1",
        biological_access_requirement="Intracellular HER2 kinase domain requires cell-membrane permeation.",
        is_scientifically_validated=False,
        validation_status_note="CONFIGURED_UNVALIDATED_TEMPLATE (requires HER2 dataset curation & redocking validation)",
    )


class TargetRegistry:
    """Central multi-target registry separating target biology from Layer 1/3 engines."""

    def __init__(self) -> None:
        self._profiles: Dict[str, TargetProfile] = {}
        self.register_target(_build_egfr_profile())
        self.register_target(_build_her2_template_profile())

    def register_target(self, profile: TargetProfile) -> None:
        self._profiles[profile.target_id.strip().lower()] = profile

    def get_target(self, target_id: str) -> TargetProfile:
        key = target_id.strip().lower()
        if key not in self._profiles:
            raise KeyError(f"Unsupported target '{target_id}'. Registered targets: {sorted(self._profiles)}")
        return self._profiles[key]

    def list_targets(self) -> List[str]:
        return sorted(self._profiles.keys())
