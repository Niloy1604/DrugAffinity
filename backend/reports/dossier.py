"""Mandatory Scientific Evidence Dossier for Ranked & Generated Candidates (v3.0.0).

Provides Sections A-F for every ranked candidate:
  A. Chemical Identity & 2D Structure Depiction
  B. Molecular Fingerprints & Similarity Provenance (distinct from structure_hash)
  C. Target Potency / Affinity Estimate (with explicit computational-only label)
  D. Toxicity & ADMET Endpoint Matrix (missing = NOT_EVALUATED, never safe)
  E. Chemical Quality, Structural Alerts & Synthetic Accessibility
  F. Provenance & Reproducibility
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors

from backend.assessment.models import MultiDimensionalAssessmentResult
from backend.assessment.registry import get_operational_status
from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.physics.qualification_docking import DockingQualificationRecord
from backend.physics.sa_score import compute_sa_score
from backend.screening.models import ProvisionalCandidate
from backend.screening.qualification import (
    BiologicalAccessibilityAssessment,
    CandidateQualificationRecord,
    GateResult,
    SynthesisFeasibilityAssessment,
    evaluate_candidate_8_gates,
)
from backend.screening.selection import ShortlistCandidateEntry


class ChemicalIdentitySection(BaseModel):
    candidate_id: str
    structure_hash: str
    canonical_smiles: str
    isomeric_smiles: str
    molecular_formula: str
    molecular_weight_da: float
    rendered_2d_png_path: Optional[str] = None
    rendered_2d_svg_path: Optional[str] = None
    depiction_status: str = "PENDING"


class FingerprintEvidenceSection(BaseModel):
    fingerprint_family: str = "Morgan (ECFP4)"
    fingerprint_implementation: str = "RDKit MorganFingerprintGenerator (backend.cheminformatics.fingerprints)"
    radius: int = 2
    n_bits: int = 2048
    include_chirality: bool = True
    on_bit_count: int
    on_bit_indices: List[int] = Field(default_factory=list)
    fingerprint_bitstring: str
    fingerprint_bitstring_sha256: str
    structure_hash_note: str = "structure_hash is a canonical-SMILES SHA-256 identifier, NOT a molecular fingerprint."
    similarity_method: str = "Tanimoto (Jaccard)"
    max_similarity_to_training: float
    training_reference_dataset: str = "EGFR TeachOpenCADD T001 OUTER_TRAIN"
    max_similarity_to_existing_library: Optional[float] = None
    existing_library_reference: str = "Supplied existing screening library"


class TargetPotencySection(BaseModel):
    target_name: str = "Human EGFR (CHEMBL203)"
    exact_endpoint: str = "EGFR bioactivity potency (pIC50)"
    predicted_pic50: float
    pic50_unit_convention: str = "-log10(IC50 in mol/L)"
    predicted_ic50_M: float
    predicted_ic50_uM: float
    predicted_ic50_nM: float
    prediction_model_name: str = "Frozen Phase 4.4 RandomForestRegressor"
    prediction_model_version: str = "v3.0.0-phase4.4-frozen"
    ad_status: str
    calibration_status: str
    prediction_uncertainty: str = "UNCERTAINTY_NOT_ESTIMATED"
    evidence_label: Literal["COMPUTATIONAL_PREDICTION_ONLY"] = "COMPUTATIONAL_PREDICTION_ONLY"
    experimental_disclaimer: str = "Predicted pIC50/IC50 is a computational estimate, NEVER experimentally measured affinity."


class EndpointEvidenceRow(BaseModel):
    endpoint_id: str
    category: str
    value: Optional[float] = None
    unit: str
    model_or_source: str
    evidence_status: str


class ChemicalQualitySection(BaseModel):
    pains_alerts: List[str] = Field(default_factory=list)
    brenk_alerts: List[str] = Field(default_factory=list)
    reactive_functional_group_alerts: List[str] = Field(default_factory=list)
    sa_score: Optional[float] = None
    sa_category: Optional[str] = None
    missing_endpoint_count: int = 0
    missing_endpoints: List[str] = Field(default_factory=list)
    ad_and_evidence_limitations: str


class ProvenanceSection(BaseModel):
    candidate_origin: str
    generator_model: Optional[str] = None
    generator_version: Optional[str] = None
    generation_run_id: Optional[str] = None
    dataset_reference_version: str = "TeachOpenCADD_T001_v1 + TDC_External_Plan6.1"
    prediction_timestamp_utc: str
    evidence_type: Literal["COMPUTATIONAL_PREDICTION_ONLY"] = "COMPUTATIONAL_PREDICTION_ONLY"
    reproducibility_seed: int = 42
    novel_vs_t001: Optional[bool] = None
    novel_vs_existing_library: Optional[bool] = None


class QualificationDecisionSection(BaseModel):
    """Section J: 8-gate qualification decision, rationale & future experimental roadmap."""

    gates: List[GateResult] = Field(default_factory=list)
    all_mandatory_gates_passed: bool = False
    failed_gates: List[str] = Field(default_factory=list)
    final_qualification_status: Literal["QUALIFIED", "NOT_QUALIFIED"] = "NOT_QUALIFIED"
    lifecycle_status: str = "PRECLINICAL_EVIDENCE_INCOMPLETE"
    ranking_position: Optional[int] = None
    ranking_rationale: str = ""
    experimental_validation_roadmap: List[str] = Field(
        default_factory=lambda: [
            "Chemical synthesis and analytical characterization (NMR/LC-MS)",
            "Biochemical EGFR inhibition assay (IC50)",
            "Cellular permeability & target-engagement assays",
            "Cytotoxicity, kinase selectivity & experimental ADMET",
        ]
    )


class CandidateEvidenceDossier(BaseModel):
    """Complete A-J scientific evidence dossier for a ranked/evaluated candidate."""

    shortlist_rank: int
    identity: ChemicalIdentitySection
    fingerprints: FingerprintEvidenceSection
    target_potency: TargetPotencySection
    toxicity_and_admet: List[EndpointEvidenceRow] = Field(default_factory=list)
    chemical_quality: ChemicalQualitySection
    provenance: ProvenanceSection
    # v3.1 Sections G-J
    docking_and_binding: Optional[DockingQualificationRecord] = None
    biological_accessibility: Optional[BiologicalAccessibilityAssessment] = None
    synthesis_feasibility: Optional[SynthesisFeasibilityAssessment] = None
    qualification_decision: Optional[QualificationDecisionSection] = None
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"


_FP_GEN = MorganFingerprintGenerator(
    config=FingerprintConfig(
        radius=2,
        n_bits=2048,
        include_chirality=True,
        use_bond_types=True,
        include_ring_membership=True,
    )
)


def build_candidate_evidence_dossier(
    *,
    entry: ShortlistCandidateEntry,
    candidate: ProvisionalCandidate,
    assessment: Optional[MultiDimensionalAssessmentResult],
    existing_library_smiles: Sequence[str] = (),
    png_path: Optional[str] = None,
    svg_path: Optional[str] = None,
    depiction_status: str = "SUCCESS",
    reproducibility_seed: int = 42,
    qualification: Optional[CandidateQualificationRecord] = None,
) -> CandidateEvidenceDossier:
    """Construct complete Sections A-F dossier for one ranked candidate."""
    mol = Chem.MolFromSmiles(candidate.standardized_smiles)
    if mol is not None:
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mw = float(Descriptors.MolWt(mol))
    else:
        can_smi = candidate.standardized_smiles
        iso_smi = candidate.standardized_smiles
        formula = "INVALID_SMILES"
        mw = 0.0

    bv = _FP_GEN.generate_bitvect(candidate.standardized_smiles)
    bit_str = bv.ToBitString()
    on_indices = list(bv.GetOnBits())
    fp_sha = hashlib.sha256(bit_str.encode("ascii")).hexdigest()
    on_bits = len(on_indices)

    max_sim_train = max(0.0, min(1.0, 1.0 - float(candidate.ad_distance)))
    max_sim_existing: Optional[float] = None
    if existing_library_smiles:
        sims = []
        for ex_smi in existing_library_smiles:
            try:
                ex_bv = _FP_GEN.generate_bitvect(ex_smi)
                sims.append(float(DataStructs.TanimotoSimilarity(bv, ex_bv)))
            except Exception:
                continue
        if sims:
            max_sim_existing = max(sims)

    pic50 = float(entry.predicted_pIC50)
    ic50_m = 10.0 ** (-pic50)
    ic50_um = ic50_m * 1e6
    ic50_nm = ic50_m * 1e9

    ep_rows: List[EndpointEvidenceRow] = []
    missing_eps: List[str] = []
    pains: List[str] = []
    brenk: List[str] = []
    if assessment is not None:
        pains = list(assessment.molecular_properties.pains_alerts)
        brenk = list(assessment.molecular_properties.brenk_alerts)
        all_eps = (
            list(assessment.mandatory_toxicity)
            + list(assessment.admet_developability.endpoints)
            + list(assessment.tox21_pathway_alerts)
        )
        for ep in all_eps:
            val = ep.predicted_probability if ep.predicted_probability is not None else ep.predicted_value
            if val is None and ep.experimental_records:
                val = ep.experimental_records[0].experimental_value
            if ep.status in ("NOT_EVALUATED", "EXPERIMENTAL_LOOKUP_ONLY", "OUT_OF_DOMAIN"):
                missing_eps.append(ep.endpoint_id)
            ep_rows.append(
                EndpointEvidenceRow(
                    endpoint_id=ep.endpoint_id,
                    category=ep.category,
                    value=val,
                    unit=ep.units or ("probability [0,1]" if ep.predicted_probability is not None else "native"),
                    model_or_source=get_operational_status(ep.endpoint_id),
                    evidence_status=ep.status,
                )
            )
    else:
        missing_eps.append("ALL_ADMET_TOX_ENDPOINTS")

    sa_val: Optional[float] = None
    sa_cat: Optional[str] = None
    try:
        sa_res = compute_sa_score(candidate.standardized_smiles)
        sa_val = float(sa_res.sa_score)
        sa_cat = sa_res.category
    except Exception:
        pass

    gp = entry.generated_provenance
    now_iso = datetime.now(timezone.utc).isoformat()
    limitations = (
        f"AD={entry.ad_status}; missing/non-predictive endpoints={len(missing_eps)}; "
        "missing toxicity/ADMET results are NOT_EVALUATED and never indicate safety."
    )
    qual = qualification or evaluate_candidate_8_gates(
        candidate=candidate,
        origin=entry.candidate_origin,
        assessment=assessment,
    )
    qual_decision = QualificationDecisionSection(
        gates=qual.gates,
        all_mandatory_gates_passed=qual.all_mandatory_gates_passed,
        failed_gates=qual.failed_gates,
        final_qualification_status=qual.final_qualification_status,
        lifecycle_status=qual.lifecycle_status,
        ranking_position=qual.ranking_position,
        ranking_rationale=qual.ranking_rationale,
    )

    return CandidateEvidenceDossier(
        shortlist_rank=entry.shortlist_rank,
        identity=ChemicalIdentitySection(
            candidate_id=entry.primary_compound_id or entry.structure_hash[:12],
            structure_hash=entry.structure_hash,
            canonical_smiles=can_smi,
            isomeric_smiles=iso_smi,
            molecular_formula=formula,
            molecular_weight_da=round(mw, 3),
            rendered_2d_png_path=png_path,
            rendered_2d_svg_path=svg_path,
            depiction_status=depiction_status,
        ),
        fingerprints=FingerprintEvidenceSection(
            on_bit_count=on_bits,
            on_bit_indices=on_indices,
            fingerprint_bitstring=bit_str,
            fingerprint_bitstring_sha256=fp_sha,
            max_similarity_to_training=round(max_sim_train, 4),
            max_similarity_to_existing_library=round(max_sim_existing, 4) if max_sim_existing is not None else None,
        ),
        target_potency=TargetPotencySection(
            predicted_pic50=round(pic50, 4),
            predicted_ic50_M=ic50_m,
            predicted_ic50_uM=ic50_um,
            predicted_ic50_nM=ic50_nm,
            ad_status=entry.ad_status,
            calibration_status=entry.activity_probability_status,
            prediction_uncertainty=entry.prediction_uncertainty,
        ),
        toxicity_and_admet=ep_rows,
        chemical_quality=ChemicalQualitySection(
            pains_alerts=pains,
            brenk_alerts=brenk,
            reactive_functional_group_alerts=list(brenk),
            sa_score=round(sa_val, 3) if sa_val is not None else None,
            sa_category=sa_cat,
            missing_endpoint_count=len(missing_eps),
            missing_endpoints=missing_eps,
            ad_and_evidence_limitations=limitations,
        ),
        provenance=ProvenanceSection(
            candidate_origin=entry.candidate_origin,
            generator_model=gp.generator_model if gp else None,
            generator_version=gp.generator_version if gp else None,
            generation_run_id=gp.generation_run_id if gp else None,
            prediction_timestamp_utc=gp.generation_timestamp_utc if gp else now_iso,
            reproducibility_seed=reproducibility_seed,
            novel_vs_t001=gp.novel_vs_t001 if gp else None,
            novel_vs_existing_library=gp.novel_vs_existing_library if gp else None,
        ),
        docking_and_binding=qual.docking,
        biological_accessibility=qual.biological_accessibility,
        synthesis_feasibility=qual.synthesis_feasibility,
        qualification_decision=qual_decision,
    )
