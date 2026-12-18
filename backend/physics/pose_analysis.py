"""Layer 1 — Pose RMSD Calculation & Chemically Informed 3D Protein-Ligand Interaction Analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from pydantic import BaseModel, Field
from rdkit import Chem


class PoseRmsdResult(BaseModel):
    rmsd_angstrom: Optional[float] = None
    mapped_heavy_atoms: int = 0
    symmetry_permutations_checked: int = 0
    method: str = "Symmetry-aware heavy-atom in-situ RMSD via RDKit substructure isomorphism (no rigid-body alignment)"
    limitations: str = (
        "Evaluates heavy-atom placement in the fixed receptor frame against crystal coordinates; "
        "ignores hydrogens and depends on crystal ligand occupancy/altloc."
    )
    status: str = "NOT_EVALUATED"


class HydrogenBondDetail(BaseModel):
    donor: str
    acceptor: str
    distance_angstrom: float
    angle_deg: Optional[float] = None
    classification_rationale: str


class InteractionAnalysisResult(BaseModel):
    hydrogen_bonds: List[str] = Field(default_factory=list)
    hydrogen_bond_details: List[HydrogenBondDetail] = Field(default_factory=list)
    rejected_polar_contacts: List[str] = Field(default_factory=list)
    hydrophobic_interactions: List[str] = Field(default_factory=list)
    salt_bridges: List[str] = Field(default_factory=list)
    steric_clashes: List[str] = Field(default_factory=list)
    contact_residues: List[str] = Field(default_factory=list)
    key_binding_site_contacts: List[str] = Field(default_factory=list)
    binding_site_compatibility: str = "NOT_EVALUATED"


def classify_protein_atom_hbond_role(resname: str, atom_name: str) -> Tuple[bool, bool]:
    """Return (is_donor, is_acceptor) for a standard protein or crystal-water atom."""
    res = resname.strip().upper()
    an = atom_name.strip().upper()
    if res == "HOH":
        return (an == "O", an == "O")
    if an == "N":
        return (res != "PRO", False)
    if an in ("O", "OXT"):
        return (False, True)
    if res == "ARG" and an in ("NE", "NH1", "NH2"):
        return (True, False)
    if res == "ASN":
        if an == "ND2":
            return (True, False)
        if an == "OD1":
            return (False, True)
    if res == "GLN":
        if an == "NE2":
            return (True, False)
        if an == "OE1":
            return (False, True)
    if res == "ASP" and an in ("OD1", "OD2"):
        return (False, True)
    if res == "GLU" and an in ("OE1", "OE2"):
        return (False, True)
    if res == "LYS" and an == "NZ":
        return (True, False)
    if res == "SER" and an == "OG":
        return (True, True)
    if res == "THR" and an == "OG1":
        return (True, True)
    if res == "TYR" and an == "OH":
        return (True, True)
    if res == "TRP" and an == "NE1":
        return (True, False)
    if res in ("HIS", "HID", "HIE", "HIP") and an in ("ND1", "NE2"):
        return (True, True)
    if res == "CYS" and an == "SG":
        return (True, True)
    if res == "MET" and an == "SD":
        return (False, True)
    return (False, False)


def _compute_dha_angle_deg(
    d_xyz: Tuple[float, float, float],
    h_xyz: Tuple[float, float, float],
    a_xyz: Tuple[float, float, float],
) -> float:
    v1 = (d_xyz[0] - h_xyz[0], d_xyz[1] - h_xyz[1], d_xyz[2] - h_xyz[2])
    v2 = (a_xyz[0] - h_xyz[0], a_xyz[1] - h_xyz[1], a_xyz[2] - h_xyz[2])
    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def evaluate_hbond_pair(
    *,
    donor_label: str,
    donor_is_donor: bool,
    donor_xyz: Tuple[float, float, float],
    donor_h_coords: Sequence[Tuple[float, float, float]],
    acceptor_label: str,
    acceptor_is_acceptor: bool,
    acceptor_xyz: Tuple[float, float, float],
    max_dist_angstrom: float = 3.5,
    min_angle_deg: float = 120.0,
) -> Tuple[bool, Optional[float], str]:
    """
    Validate a candidate D-H...A hydrogen bond chemically and geometrically.
    Rejects acceptor-acceptor pairs and bent (< 120 deg) contacts.
    """
    dist = math.dist(donor_xyz, acceptor_xyz)
    if dist > max_dist_angstrom:
        return False, None, f"Distance {dist:.2f} A > {max_dist_angstrom:.2f} A"
    if not donor_is_donor or not acceptor_is_acceptor:
        return False, None, (
            f"Invalid donor/acceptor role ({donor_label} donor={donor_is_donor}, "
            f"{acceptor_label} acceptor={acceptor_is_acceptor})"
        )
    if donor_h_coords:
        best_angle = max(_compute_dha_angle_deg(donor_xyz, h_xyz, acceptor_xyz) for h_xyz in donor_h_coords)
        if best_angle < min_angle_deg:
            return False, round(best_angle, 1), f"D-H...A angle {best_angle:.1f} deg < {min_angle_deg:.1f} deg"
        return True, round(best_angle, 1), f"Valid D-H...A (dist={dist:.2f} A, angle={best_angle:.1f} deg)"
    return True, None, f"Valid donor/acceptor pair (dist={dist:.2f} A; explicit H absent)"


def _parse_pdbqt_model1_all_atoms(
    pdbqt_path: Path,
) -> Tuple[List[Tuple[str, str, Tuple[float, float, float]]], List[Tuple[str, Tuple[float, float, float]]]]:
    """Return (heavy_atoms, polar_H_atoms) in MODEL 1 of a PDBQT."""
    heavy: List[Tuple[str, str, Tuple[float, float, float]]] = []
    polar_hs: List[Tuple[str, Tuple[float, float, float]]] = []
    in_model_1 = False
    saw_model = False
    for line in pdbqt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MODEL"):
            saw_model = True
            parts = line.split()
            in_model_1 = (len(parts) >= 2 and parts[1] == "1")
            continue
        if line.startswith("ENDMDL") and saw_model and in_model_1:
            break
        if saw_model and not in_model_1:
            continue
        if line.startswith(("ATOM", "HETATM")):
            aname = line[12:16].strip()
            ad_type = line[76:79].strip() if len(line) >= 77 else ""
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if ad_type in ("HD", "HS") or (ad_type == "H" and aname.startswith("H")):
                if ad_type in ("HD", "HS"):
                    polar_hs.append((aname, (x, y, z)))
                continue
            if ad_type == "H" or aname.startswith("H"):
                continue
            heavy.append((aname, ad_type, (x, y, z)))
    return heavy, polar_hs


def _ad_type_to_element(ad_type: str, atom_name: str) -> str:
    t = ad_type.upper()
    if t in ("C", "A"):
        return "C"
    if t in ("N", "NA", "NS"):
        return "N"
    if t in ("O", "OA", "OS"):
        return "O"
    if t in ("S", "SA"):
        return "S"
    if t in ("F", "CL", "BR", "I", "P"):
        return t
    ch = atom_name[:1].upper()
    return ch if ch in ("C", "N", "O", "S", "P", "F", "B", "I") else "C"


def compute_reference_pose_rmsd(
    *,
    docked_pdbqt_path: Path,
    reference_pdb_path: Path,
    reference_resname: str,
    reference_chain: str = "A",
    reference_smiles: Optional[str] = None,
    conformer_index: int = 0,
) -> PoseRmsdResult:
    """
    Compute symmetry-aware heavy-atom in-situ RMSD between docked pose and
    co-crystallized reference ligand in the PDB structure.
    """
    try:
        import gemmi
        from meeko import PDBQTMolecule, RDKitMolCreate
    except ImportError as exc:
        return PoseRmsdResult(status=f"MISSING_DEPENDENCY: {exc}")

    if not docked_pdbqt_path.exists() or not reference_pdb_path.exists():
        return PoseRmsdResult(status="MISSING_INPUT_FILE")

    st = gemmi.read_structure(str(reference_pdb_path))
    ref_coords_by_name: List[Tuple[str, str, Tuple[float, float, float]]] = []
    for ch in st[0]:
        if ch.name != reference_chain:
            continue
        for r in ch:
            if r.name == reference_resname:
                for a in r:
                    if a.element.name != "H" and a.altloc in ("\x00", "A"):
                        ref_coords_by_name.append((a.name, a.element.name, (a.pos.x, a.pos.y, a.pos.z)))
                break
        if ref_coords_by_name:
            break

    if not ref_coords_by_name:
        return PoseRmsdResult(status=f"REFERENCE_LIGAND_{reference_resname}_NOT_FOUND_IN_PDB")

    pmol = PDBQTMolecule.from_file(str(docked_pdbqt_path))
    docked_mols = RDKitMolCreate.from_pdbqt_mol(pmol)
    if not docked_mols or docked_mols[0] is None:
        return PoseRmsdResult(status="FAILED_TO_PARSE_DOCKED_POSE")
    docked_mol = Chem.RemoveHs(docked_mols[0])
    if conformer_index >= docked_mol.GetNumConformers():
        return PoseRmsdResult(status=f"CONFORMER_INDEX_OUT_OF_RANGE ({conformer_index})")
    docked_conf = docked_mol.GetConformer(conformer_index)

    pdb_lines = []
    for i, (aname, elem, (x, y, z)) in enumerate(ref_coords_by_name, start=1):
        pdb_lines.append(
            f"HETATM{i:5d} {aname:<4s} {reference_resname:>3s} {reference_chain:1s}   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
        )
    pdb_lines.append("END")
    ref_mol = Chem.MolFromPDBBlock("\n".join(pdb_lines), sanitize=False, removeHs=True)
    if ref_mol is None:
        return PoseRmsdResult(status="FAILED_TO_BUILD_REF_MOL")
    try:
        Chem.SanitizeMol(ref_mol)
    except Exception:
        if reference_smiles:
            tmpl = Chem.MolFromSmiles(reference_smiles)
            if tmpl is not None:
                try:
                    from rdkit.Chem import AllChem

                    ref_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, ref_mol)
                except Exception:
                    pass

    ref_conf = ref_mol.GetConformer(0)
    matches = ref_mol.GetSubstructMatches(docked_mol, uniquify=False, useChirality=False)
    if not matches:
        rw = Chem.RWMol(docked_mol)
        for bond in rw.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        for atom in rw.GetAtoms():
            atom.SetIsAromatic(False)
        matches = ref_mol.GetSubstructMatches(rw.GetMol(), uniquify=False, useChirality=False)

    if not matches:
        return PoseRmsdResult(
            status=f"ATOM_MAPPING_FAILED (docked={docked_mol.GetNumAtoms()}, ref={ref_mol.GetNumAtoms()})"
        )

    best_rmsd = float("inf")
    n_atoms = docked_mol.GetNumAtoms()
    for match in matches:
        sq_sum = 0.0
        for d_idx, r_idx in enumerate(match):
            dp = docked_conf.GetAtomPosition(d_idx)
            rp = ref_conf.GetAtomPosition(r_idx)
            sq_sum += (dp.x - rp.x) ** 2 + (dp.y - rp.y) ** 2 + (dp.z - rp.z) ** 2
        rmsd = math.sqrt(sq_sum / n_atoms)
        if rmsd < best_rmsd:
            best_rmsd = rmsd

    return PoseRmsdResult(
        rmsd_angstrom=round(best_rmsd, 4),
        mapped_heavy_atoms=n_atoms,
        symmetry_permutations_checked=len(matches),
        status="COMPUTED",
    )


def analyze_protein_ligand_interactions(
    *,
    docked_pdbqt_path: Path,
    receptor_pdbqt_path: Path,
    key_residues: Sequence[str] = (),
) -> InteractionAnalysisResult:
    """
    Compute chemically informed 3D protein-ligand contacts:
    - Conventional H-bonds require valid donor + acceptor roles, D...A <= 3.5 A, and D-H...A >= 120 deg.
    - Hydrophobic contacts: C...C <= 4.0 A.
    - Salt bridges: charged Lys/Arg/His N vs Glu/Asp O <= 4.0 A.
    - Steric clashes: heavy-atom distance < 2.2 A.
    """
    if not docked_pdbqt_path.exists() or not receptor_pdbqt_path.exists():
        return InteractionAnalysisResult(binding_site_compatibility="NOT_EVALUATED")

    lig_atoms, lig_polar_hs = _parse_pdbqt_model1_all_atoms(docked_pdbqt_path)
    if not lig_atoms:
        return InteractionAnalysisResult(binding_site_compatibility="NO_LIGAND_ATOMS")

    # Map attached polar HD coordinates to each ligand heavy atom
    lig_h_map: List[List[Tuple[float, float, float]]] = []
    for _laname, _lad, lxyz in lig_atoms:
        attached = [hxyz for _, hxyz in lig_polar_hs if math.dist(lxyz, hxyz) <= 1.25]
        lig_h_map.append(attached)

    # Parse receptor heavy atoms and polar HD atoms
    rec_atoms: List[Tuple[str, str, str, str, str, Tuple[float, float, float]]] = []
    rec_polar_hs: List[Tuple[float, float, float]] = []
    for line in receptor_pdbqt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            aname = line[12:16].strip()
            resname = line[17:20].strip()
            resnum = line[22:26].strip()
            ad_type = line[76:79].strip() if len(line) >= 77 else ""
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if ad_type in ("HD", "HS"):
                rec_polar_hs.append((x, y, z))
                continue
            if ad_type == "H" or aname.startswith("H"):
                continue
            elem = _ad_type_to_element(ad_type, aname)
            res_label = f"{resname.capitalize()}{resnum}"
            rec_atoms.append((res_label, resname, aname, elem, ad_type, (x, y, z)))

    hbonds: List[str] = []
    hbond_details: List[HydrogenBondDetail] = []
    rejected_polar: List[str] = []
    hydrophobic: List[str] = []
    salt_bridges: List[str] = []
    clashes: List[str] = []
    contacts: Dict[str, float] = {}

    polar_elems = {"N", "O", "S"}
    charged_pos_res = ("Lys", "Arg", "His")
    charged_neg_res = ("Asp", "Glu")

    for l_idx, (laname, lad, lxyz) in enumerate(lig_atoms):
        lelem = _ad_type_to_element(lad, laname)
        l_hs = lig_h_map[l_idx]
        lig_is_donor = (lelem in polar_elems and len(l_hs) > 0)
        lig_is_acceptor = lad.upper() in ("NA", "NS", "OA", "OS", "SA")
        lig_label = f"LIG:{laname}"

        for rlabel, rres, raname, relem, _rad, rxyz in rec_atoms:
            dist2 = (lxyz[0] - rxyz[0]) ** 2 + (lxyz[1] - rxyz[1]) ** 2 + (lxyz[2] - rxyz[2]) ** 2
            if dist2 > 20.25:  # 4.5^2
                continue
            dist = math.sqrt(dist2)
            if rlabel not in contacts or dist < contacts[rlabel]:
                contacts[rlabel] = dist
            if dist < 2.2:
                clashes.append(f"{rlabel}:{raname}--{laname} ({dist:.2f} A)")

            if dist <= 3.5 and lelem in polar_elems and relem in polar_elems:
                prot_is_donor, prot_is_acceptor = classify_protein_atom_hbond_role(rres, raname)
                prot_label = f"{rlabel}:{raname}"
                matched_hb = False
                # Direction 1: Protein donor -> Ligand acceptor
                if prot_is_donor and lig_is_acceptor:
                    p_hs = [hxyz for hxyz in rec_polar_hs if math.dist(rxyz, hxyz) <= 1.25]
                    ok, ang, rat = evaluate_hbond_pair(
                        donor_label=prot_label,
                        donor_is_donor=True,
                        donor_xyz=rxyz,
                        donor_h_coords=p_hs,
                        acceptor_label=lig_label,
                        acceptor_is_acceptor=True,
                        acceptor_xyz=lxyz,
                    )
                    if ok:
                        matched_hb = True
                        ang_txt = f", angle={ang:.1f} deg" if ang is not None else ""
                        hbonds.append(f"{prot_label} (donor)--{laname} (acceptor) ({dist:.2f} A{ang_txt})")
                        hbond_details.append(
                            HydrogenBondDetail(
                                donor=prot_label,
                                acceptor=lig_label,
                                distance_angstrom=round(dist, 2),
                                angle_deg=ang,
                                classification_rationale=rat,
                            )
                        )
                    else:
                        rejected_polar.append(f"{prot_label}--{lig_label}: {rat}")

                # Direction 2: Ligand donor -> Protein acceptor
                if not matched_hb and lig_is_donor and prot_is_acceptor:
                    ok, ang, rat = evaluate_hbond_pair(
                        donor_label=lig_label,
                        donor_is_donor=True,
                        donor_xyz=lxyz,
                        donor_h_coords=l_hs,
                        acceptor_label=prot_label,
                        acceptor_is_acceptor=True,
                        acceptor_xyz=rxyz,
                    )
                    if ok:
                        matched_hb = True
                        ang_txt = f", angle={ang:.1f} deg" if ang is not None else ""
                        hbonds.append(f"{laname} (donor)--{prot_label} (acceptor) ({dist:.2f} A{ang_txt})")
                        hbond_details.append(
                            HydrogenBondDetail(
                                donor=lig_label,
                                acceptor=prot_label,
                                distance_angstrom=round(dist, 2),
                                angle_deg=ang,
                                classification_rationale=rat,
                            )
                        )
                    else:
                        rejected_polar.append(f"{lig_label}--{prot_label}: {rat}")

                if not matched_hb and not ((prot_is_donor and lig_is_acceptor) or (lig_is_donor and prot_is_acceptor)):
                    rejected_polar.append(
                        f"{prot_label}--{lig_label} ({dist:.2f} A): invalid donor/acceptor pair "
                        f"(prot_d={prot_is_donor}/a={prot_is_acceptor}, lig_d={lig_is_donor}/a={lig_is_acceptor})"
                    )

            if dist <= 4.0 and lelem == "C" and relem == "C":
                if len(hydrophobic) < 25:
                    hydrophobic.append(f"{rlabel}:{raname}--{laname} ({dist:.2f} A)")
            if dist <= 4.0 and (
                (rlabel.startswith(charged_pos_res) and relem == "N" and lelem == "O")
                or (rlabel.startswith(charged_neg_res) and relem == "O" and lelem == "N")
            ):
                salt_bridges.append(f"{rlabel}:{raname}--{laname} ({dist:.2f} A)")

    sorted_contacts = [k for k, _ in sorted(contacts.items(), key=lambda kv: kv[1])]
    key_lower = {k.lower(): k for k in key_residues}
    key_hits = [r for r in sorted_contacts if r.lower() in key_lower]

    compat = "COMPATIBLE"
    if len(clashes) > 3:
        compat = "STERIC_CLASH_WARNING"
    elif not sorted_contacts:
        compat = "NO_POCKET_CONTACTS"

    return InteractionAnalysisResult(
        hydrogen_bonds=hbonds[:15],
        hydrogen_bond_details=hbond_details[:15],
        rejected_polar_contacts=rejected_polar[:15],
        hydrophobic_interactions=hydrophobic[:15],
        salt_bridges=salt_bridges[:10],
        steric_clashes=clashes[:10],
        contact_residues=sorted_contacts[:20],
        key_binding_site_contacts=key_hits,
        binding_site_compatibility=compat,
    )
