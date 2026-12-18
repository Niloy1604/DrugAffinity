"""
Phase 7 — Extended ADMET, CYP450 Liability Heuristics, Metabolic Soft-Spots,
and Mechanistic Tox21 Pathway Grouping.

Preserves strict separation between:
  - Calibrated / experimental endpoints
  - Structural & physicochemical heuristics (CYP / metabolic soft-spots)
  - In-vitro Tox21 pathway signals (grouped into NR vs. SR mechanistic panels,
    never labeled as confirmed clinical toxicity)
"""

from __future__ import annotations

from typing import Dict, List, Literal, Sequence

from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

from backend.assessment.models import EndpointAssessmentRecord

_CYP_SMARTS: Dict[str, str] = {
    "heme_coordinating_azole": "[nX2]1[c,n][c,n][c,n][c,n]1",
    "tertiary_aliphatic_amine": "[NX3;H0;!$(NC=O)]([CX4])[CX4]",
    "furan_thiophene_reactive": "[o,s]1cccc1",
}

_SOFT_SPOT_SMARTS: Dict[str, str] = {
    "benzylic_methyl_or_methylene": "[c][CH2,CH3]",
    "aryl_methoxy_o_demethylation": "[c][OX2][CH3]",
    "ester_hydrolysis_site": "[CX3](=[OX1])[OX2][C]",
    "n_methyl_dealkylation": "[NX3][CH3]",
}


class ExtendedAdmetProfile(BaseModel):
    standardized_smiles: str
    evidence_tier: Literal["PHYSICOCHEMICAL_STRUCTURAL_HEURISTIC"] = "PHYSICOCHEMICAL_STRUCTURAL_HEURISTIC"
    cyp_inhibition_alerts: List[str] = Field(default_factory=list)
    metabolic_soft_spots: List[str] = Field(default_factory=list)
    off_target_lipophilicity_flag: bool = False
    mechanistic_tox21_summary: Dict[str, List[str]] = Field(default_factory=dict)
    clinical_toxicity_disclaimer: str = (
        "CYP/metabolic flags are structural heuristics and Tox21 panels are in-vitro pathway "
        "signals; neither constitutes confirmed clinical or in-vivo toxicity."
    )


class ExtendedAdmetProfiler:
    """Computes Phase 7 CYP, metabolic soft-spot, and mechanistic Tox21 grouping."""

    def __init__(self) -> None:
        self._cyp_pats = {k: Chem.MolFromSmarts(v) for k, v in _CYP_SMARTS.items()}
        self._soft_pats = {k: Chem.MolFromSmarts(v) for k, v in _SOFT_SPOT_SMARTS.items()}

    def profile(
        self,
        smiles: str,
        *,
        tox21_records: Sequence[EndpointAssessmentRecord] = (),
    ) -> ExtendedAdmetProfile:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES: '{smiles}'")

        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        clogp = float(Crippen.MolLogP(mol))
        mw = float(Descriptors.MolWt(mol))

        cyp_alerts = [
            k for k, pat in self._cyp_pats.items() if pat is not None and mol.HasSubstructMatch(pat)
        ]
        if clogp > 3.5 and mw > 350:
            cyp_alerts.append("high_lipophilicity_cyp3a4_risk")

        soft_spots = [
            k for k, pat in self._soft_pats.items() if pat is not None and mol.HasSubstructMatch(pat)
        ]

        nr_signals: List[str] = []
        sr_signals: List[str] = []
        for rec in tox21_records:
            if rec.predicted_probability is not None and rec.predicted_probability >= 0.5:
                tag = f"{rec.endpoint_id}(p={rec.predicted_probability:.3f})"
                if "_NR-" in rec.endpoint_id:
                    nr_signals.append(tag)
                elif "_SR-" in rec.endpoint_id:
                    sr_signals.append(tag)

        return ExtendedAdmetProfile(
            standardized_smiles=can_smi,
            cyp_inhibition_alerts=cyp_alerts,
            metabolic_soft_spots=soft_spots,
            off_target_lipophilicity_flag=(clogp > 4.0),
            mechanistic_tox21_summary={
                "nuclear_receptor_in_vitro": nr_signals,
                "stress_response_in_vitro": sr_signals,
            },
        )
