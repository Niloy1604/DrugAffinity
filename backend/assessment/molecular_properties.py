"""RDKit Physicochemical Descriptors & Structural Alerts (Stage 6.3.4, Plan 6.3 v2.0.8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdMolDescriptors


@dataclass(frozen=True)
class MolecularPropertiesResult:
    """
    Physicochemical descriptors (with explicit units) and PAINS/Brenk structural alerts.
    Tagged as PHYSICOCHEMICAL_HEURISTIC — never experimental toxicity or safety evidence.
    """

    standardized_smiles: str
    mw_da: float
    clogp: float
    tpsa_angstrom2: float
    hbd: int
    hba: int
    rotatable_bonds: int
    heavy_atoms: int
    ring_count: int
    aromatic_rings: int
    fraction_csp3: float
    qed: float
    lipinski_ro5_violations: int
    veber_violations: int
    pains_alerts: Tuple[str, ...]
    brenk_alerts: Tuple[str, ...]
    evidence_tier: str = "PHYSICOCHEMICAL_HEURISTIC"
    interpretation_note: str = (
        "Physicochemical heuristics and RDKit PAINS/Brenk structural alerts only; "
        "NOT experimental toxicity, in vivo safety, or target efficacy."
    )


def _build_filter_catalog(catalog_enum: FilterCatalog.FilterCatalogParams.FilterCatalogs) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(catalog_enum)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG = _build_filter_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CATALOG = _build_filter_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)


def compute_molecular_properties(standardized_smiles: str) -> MolecularPropertiesResult:
    """Compute RDKit physicochemical descriptors and PAINS/Brenk alerts for a valid SMILES."""
    mol = Chem.MolFromSmiles(standardized_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for descriptor calculation: {standardized_smiles!r}")

    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    heavy = int(mol.GetNumHeavyAtoms())
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_val = float(QED.qed(mol))

    ro5_violations = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_violations = int(rotb > 10) + int(tpsa > 140.0)

    pains = tuple(sorted({entry.GetDescription() for entry in _PAINS_CATALOG.GetMatches(mol)}))
    brenk = tuple(sorted({entry.GetDescription() for entry in _BRENK_CATALOG.GetMatches(mol)}))

    return MolecularPropertiesResult(
        standardized_smiles=standardized_smiles,
        mw_da=mw,
        clogp=clogp,
        tpsa_angstrom2=tpsa,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rotb,
        heavy_atoms=heavy,
        ring_count=rings,
        aromatic_rings=arom_rings,
        fraction_csp3=fsp3,
        qed=qed_val,
        lipinski_ro5_violations=ro5_violations,
        veber_violations=veber_violations,
        pains_alerts=pains,
        brenk_alerts=brenk,
    )
