"""Layer 1 — Target-Agnostic Protein Preparation (Gemmi + Meeko PDBQT)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from backend.targets.binding_sites import BindingSiteDefinition
from backend.targets.protein_structures import ProteinStructureSpec

METALS = {"NA", "MG", "ZN", "CA", "FE", "MN", "K", "CU", "CO", "NI"}


class PreparedProteinRecord(BaseModel):
    target_id: str
    structure_id: str
    pdb_id: str
    variant_id: str
    construct_description: str = ""
    chains_available: List[str] = Field(default_factory=list)
    chains_retained: List[str] = Field(default_factory=list)
    residue_count: int = 0
    missing_residues_gaps: List[str] = Field(default_factory=list)
    missing_heavy_atom_residues: List[str] = Field(default_factory=list)
    alternate_locations_detected: List[str] = Field(default_factory=list)
    altloc_resolution_policy: str = "Retain conformer A (default_altloc='A')"
    hydrogen_placement_method: str = "Meeko 0.9.0 polar hydrogens at pH 7.4"
    protonation_assumption: str = "Standard physiological pH 7.4 residue protonation states"
    charges_and_atom_types: str = "Gasteiger partial charges + AutoDock4 atom types (Meeko)"
    waters_removed_count: int = 0
    waters_retained: List[str] = Field(default_factory=list)
    cofactors_or_ligands_removed: List[str] = Field(default_factory=list)
    metal_ions_detected: List[str] = Field(default_factory=list)
    modified_residues_handled: List[str] = Field(default_factory=list)
    mutations_noted: List[str] = Field(default_factory=list)
    binding_site_residue_mapping: Dict[str, str] = Field(default_factory=dict)
    preparation_warnings: List[str] = Field(default_factory=list)
    preparation_failures: List[str] = Field(default_factory=list)
    prep_protocol: str
    source_pdb_path: Optional[str] = None
    receptor_file_path: Optional[str] = None
    preparation_id: Optional[str] = None
    prep_status: str


def _parse_res_num(label: str) -> Optional[int]:
    m = re.search(r"(\d+)", label)
    return int(m.group(1)) if m else None


def prepare_protein_structure(
    *,
    target_id: str,
    structure: ProteinStructureSpec,
    binding_site: Optional[BindingSiteDefinition] = None,
    pdb_path: Optional[Path] = None,
    output_pdbqt_path: Optional[Path] = None,
    receptor_pdbqt_path: Optional[Path] = None,
    retain_water_ids: Optional[List[str]] = None,
) -> PreparedProteinRecord:
    """
    Prepare or validate a receptor structure for any biological target.
    Preserves the original PDB file untouched and records all crystallographic anomalies.
    """
    if receptor_pdbqt_path is not None and receptor_pdbqt_path.exists() and pdb_path is None:
        raw = receptor_pdbqt_path.read_text(encoding="utf-8", errors="ignore")
        prep_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_retained=list(structure.chains),
            prep_protocol=structure.default_prep_protocol,
            receptor_file_path=str(receptor_pdbqt_path),
            preparation_id=prep_id,
            prep_status="RECEPTOR_READY",
        )

    if pdb_path is None:
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_retained=list(structure.chains),
            prep_protocol=structure.default_prep_protocol,
            prep_status="RECEPTOR_SPEC_ONLY_NO_PDBQT_ON_DISK",
        )

    if not pdb_path.exists():
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_retained=list(structure.chains),
            prep_protocol=structure.default_prep_protocol,
            source_pdb_path=str(pdb_path),
            preparation_failures=[f"Source PDB file not found: {pdb_path}"],
            prep_status="FAILED_INVALID_PROTEIN",
        )

    try:
        import gemmi
        from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates
    except ImportError as exc:
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_retained=list(structure.chains),
            prep_protocol=structure.default_prep_protocol,
            source_pdb_path=str(pdb_path),
            preparation_failures=[f"Missing protein preparation dependency: {exc}"],
            prep_status="FAILED_MISSING_DEPENDENCY",
        )

    try:
        st = gemmi.read_structure(str(pdb_path))
        if len(st) == 0:
            raise ValueError("PDB structure contains 0 models.")
        model = st[0]
    except Exception as exc:
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_retained=list(structure.chains),
            prep_protocol=structure.default_prep_protocol,
            source_pdb_path=str(pdb_path),
            preparation_failures=[f"Failed to parse PDB: {exc}"],
            prep_status="FAILED_INVALID_PROTEIN",
        )

    chains_available = [c.name for c in model]
    chains_retained = [c for c in structure.chains if c in chains_available]
    if not chains_retained:
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_available=chains_available,
            chains_retained=[],
            prep_protocol=structure.default_prep_protocol,
            source_pdb_path=str(pdb_path),
            preparation_failures=[f"Requested chains {structure.chains} not found in {chains_available}"],
            prep_status="FAILED_INVALID_PROTEIN",
        )

    # Remove non-target chains
    for cname in list(chains_available):
        if cname not in chains_retained:
            model.remove_chain(cname)

    waters_removed = 0
    waters_retained_labels: List[str] = []
    retained_water_lines: List[str] = []
    retain_set = {str(w).strip() for w in (retain_water_ids or [])}
    ligands_removed: List[str] = []
    metals_detected: List[str] = []
    altlocs_detected: List[str] = []
    modified_handled: List[str] = []
    warnings: List[str] = []
    gaps: List[str] = []
    res_present: Dict[int, str] = {}

    for ch in model:
        prev_num: Optional[int] = None
        for r in ch:
            if r.name == "HOH":
                w_num = str(r.seqid.num)
                if w_num in retain_set:
                    for a in r:
                        if a.element.name == "O" and a.altloc in ("\x00", "A"):
                            waters_retained_labels.append(f"{ch.name}:HOH:{w_num}")
                            retained_water_lines.append(
                                f"HETATM{99000 + len(retained_water_lines):5d}  O   HOH {ch.name:1s}{r.seqid.num:4d}    "
                                f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}  1.00  0.00    -0.412 OA"
                            )
                            break
                else:
                    waters_removed += 1
                continue
            if r.het_flag == "H":
                if r.name in METALS:
                    metals_detected.append(f"{ch.name}:{r.name}:{r.seqid.num}")
                elif r.name == "CSX":
                    # Oxidized Cys797 in EGFR 4WKQ -> standardize to CYS for rigid receptor prep, record warning
                    r.name = "CYS"
                    r.het_flag = "A"
                    for idx in range(len(r) - 1, -1, -1):
                        if r[idx].name == "OD":
                            del r[idx]
                    modified_handled.append(f"{ch.name}:CSX:{r.seqid.num}->CYS(removed OD)")
                    warnings.append(
                        f"Modified residue {ch.name}:CSX:{r.seqid.num} standardized to CYS (OD atom removed for Vina)."
                    )
                else:
                    ligands_removed.append(f"{ch.name}:{r.name}:{r.seqid.num}")
                    continue

            res_present[r.seqid.num] = r.name
            if prev_num is not None and r.seqid.num - prev_num > 1:
                gaps.append(f"{ch.name}:{prev_num + 1}-{r.seqid.num - 1}")
            prev_num = r.seqid.num
            if any(a.altloc != "\x00" for a in r):
                altlocs_detected.append(f"{ch.name}:{r.name}:{r.seqid.num}")

    st.remove_ligands_and_waters()
    pdb_clean = st.make_pdb_string()

    try:
        chem_templates = ResidueChemTemplates.create_from_defaults()
        mk_prep = MoleculePreparation()
        poly = Polymer.from_pdb_string(
            pdb_clean,
            chem_templates=chem_templates,
            mk_prep=mk_prep,
            allow_bad_res=True,
            default_altloc="A",
        )
        pdbqt_str, _flex = PDBQTWriterLegacy.write_from_polymer(poly)
    except Exception as exc:
        return PreparedProteinRecord(
            target_id=target_id,
            structure_id=structure.structure_id,
            pdb_id=structure.pdb_id,
            variant_id=structure.variant_id,
            construct_description=structure.domain_description,
            chains_available=chains_available,
            chains_retained=chains_retained,
            prep_protocol=structure.default_prep_protocol,
            source_pdb_path=str(pdb_path),
            preparation_failures=[f"Meeko PDBQT conversion failed: {exc}"],
            prep_status="FAILED_INVALID_PROTEIN",
        )

    ignored_monomers = sorted(poly.get_ignored_monomers().keys())
    if ignored_monomers:
        warnings.append(
            f"Ignored {len(ignored_monomers)} residues with incomplete heavy atoms: {ignored_monomers}"
        )
    if gaps:
        warnings.append(f"Sequence numbering gaps detected: {gaps}")
    if altlocs_detected:
        warnings.append(f"Alternate locations resolved using altloc 'A': {altlocs_detected}")
    if metals_detected:
        warnings.append(f"Metal ions stripped during receptor preparation: {metals_detected}")

    site_mapping: Dict[str, str] = {}
    if binding_site is not None:
        for kres in binding_site.key_residues:
            rnum = _parse_res_num(kres)
            if rnum is None:
                site_mapping[kres] = "UNPARSED"
            elif any(ign.endswith(f":{rnum}") for ign in ignored_monomers):
                site_mapping[kres] = "IGNORED_INCOMPLETE_SIDECHAIN"
            elif rnum in res_present:
                site_mapping[kres] = f"PRESENT ({res_present[rnum]} {rnum})"
            else:
                site_mapping[kres] = "MISSING_IN_STRUCTURE"

    if retained_water_lines:
        pdbqt_str = pdbqt_str.rstrip() + "\n" + "\n".join(retained_water_lines) + "\n"
        warnings.append(f"Retained conserved crystallographic waters in receptor PDBQT: {waters_retained_labels}")

    out_path = output_pdbqt_path or (pdb_path.parent / f"{structure.structure_id}_prepared.pdbqt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pdbqt_str, encoding="utf-8")
    prep_id = hashlib.sha256(pdbqt_str.encode("utf-8")).hexdigest()[:16]

    return PreparedProteinRecord(
        target_id=target_id,
        structure_id=structure.structure_id,
        pdb_id=structure.pdb_id,
        variant_id=structure.variant_id,
        construct_description=structure.domain_description,
        chains_available=chains_available,
        chains_retained=chains_retained,
        residue_count=len(poly.get_valid_monomers()),
        missing_residues_gaps=gaps,
        missing_heavy_atom_residues=ignored_monomers,
        alternate_locations_detected=altlocs_detected,
        waters_removed_count=waters_removed,
        waters_retained=waters_retained_labels,
        cofactors_or_ligands_removed=ligands_removed,
        metal_ions_detected=metals_detected,
        modified_residues_handled=modified_handled,
        mutations_noted=[f"Variant={structure.variant_id}"] + modified_handled,
        binding_site_residue_mapping=site_mapping,
        preparation_warnings=warnings,
        prep_protocol=structure.default_prep_protocol,
        source_pdb_path=str(pdb_path),
        receptor_file_path=str(out_path),
        preparation_id=prep_id,
        prep_status="RECEPTOR_READY",
    )
