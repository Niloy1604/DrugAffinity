"""Layer 1 — Modular Docking Engine Adapters (Vina, GNINA, Smina)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

from backend.physics.ligand_preparation import PreparedLigandRecord
from backend.physics.pose_analysis import analyze_protein_ligand_interactions
from backend.physics.protein_preparation import PreparedProteinRecord
from backend.physics.qualification_docking import DockingProtocolValidation, DockingQualificationRecord
from backend.targets.binding_sites import BindingSiteDefinition


def _find_binary(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    venv_bin = Path(sys.executable).parent / (f"{name}.exe" if sys.platform == "win32" else name)
    if venv_bin.exists():
        return str(venv_bin)
    return None


def _parse_vina_top_score(out_pdbqt: Path) -> Optional[float]:
    if not out_pdbqt.exists():
        return None
    for line in out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    return float(parts[3])
                except ValueError:
                    pass
    return None


class DockingEngineAdapter(ABC):
    """Abstract adapter so DrugAffinity never depends on a single docking engine."""

    engine_name: str
    scoring_function: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the underlying binary/package is installed."""

    def get_version(self) -> Optional[str]:
        return None

    @abstractmethod
    def dock(
        self,
        *,
        protein: PreparedProteinRecord,
        binding_site: BindingSiteDefinition,
        ligand: PreparedLigandRecord,
        protocol: DockingProtocolValidation,
        seed: int = 42,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        output_dir: Optional[Path] = None,
    ) -> DockingQualificationRecord:
        """Execute docking or honestly report DOCKING_NOT_EVALUATED / DOCKING_FAILED."""


class VinaAdapter(DockingEngineAdapter):
    engine_name = "vina"
    scoring_function = "AutoDock Vina"

    def _exe(self) -> Optional[str]:
        return _find_binary("vina")

    def is_available(self) -> bool:
        if self._exe() is not None:
            return True
        try:
            import vina  # noqa: F401
            return True
        except ImportError:
            return False

    def get_version(self) -> Optional[str]:
        exe = self._exe()
        if not exe:
            return None
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
            return (proc.stdout or proc.stderr).strip() or None
        except Exception:
            return None

    def dock(
        self,
        *,
        protein: PreparedProteinRecord,
        binding_site: BindingSiteDefinition,
        ligand: PreparedLigandRecord,
        protocol: DockingProtocolValidation,
        seed: int = 42,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        output_dir: Optional[Path] = None,
    ) -> DockingQualificationRecord:
        exe = self._exe()
        version = self.get_version()

        if exe is None:
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=None,
                docking_version=None,
                scoring_function=None,
                docking_status="DOCKING_NOT_EVALUATED",
                pose_confidence_or_validation="AutoDock Vina binary not installed on PATH or .venv/Scripts.",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )

        if protein.prep_status != "RECEPTOR_READY" or not protein.receptor_file_path:
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=self.engine_name,
                docking_version=version,
                scoring_function=self.scoring_function,
                docking_status="DOCKING_NOT_EVALUATED",
                pose_confidence_or_validation=f"Receptor not ready: {protein.prep_status}",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )

        if ligand.prep_status != "LIGAND_READY" or not ligand.ligand_pdbqt_path:
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=self.engine_name,
                docking_version=version,
                scoring_function=self.scoring_function,
                docking_status="DOCKING_FAILED",
                pose_confidence_or_validation=f"Ligand preparation invalid: {ligand.prep_status}",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )

        work_dir = output_dir or Path(tempfile.mkdtemp(prefix="drugaffinity_vina_"))
        work_dir.mkdir(parents=True, exist_ok=True)
        lig_tag = ligand.structure_hash or "ligand"
        out_pdbqt = work_dir / f"{protein.structure_id}_{lig_tag}_vina_out.pdbqt"

        cx, cy, cz = binding_site.center_xyz
        sx, sy, sz = binding_site.box_size_xyz
        cmd = [
            exe,
            "--receptor", str(protein.receptor_file_path),
            "--ligand", str(ligand.ligand_pdbqt_path),
            "--center_x", f"{cx:.3f}",
            "--center_y", f"{cy:.3f}",
            "--center_z", f"{cz:.3f}",
            "--size_x", f"{sx:.3f}",
            "--size_y", f"{sy:.3f}",
            "--size_z", f"{sz:.3f}",
            "--exhaustiveness", str(int(exhaustiveness)),
            "--num_modes", str(int(num_modes)),
            "--seed", str(int(seed)),
            "--out", str(out_pdbqt),
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except Exception as exc:
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=self.engine_name,
                docking_version=version,
                scoring_function=self.scoring_function,
                docking_status="DOCKING_FAILED",
                pose_confidence_or_validation=f"Vina subprocess error: {exc}",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )

        log_path = work_dir / f"{protein.structure_id}_{lig_tag}_vina.log"
        log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")

        score = _parse_vina_top_score(out_pdbqt)
        if proc.returncode != 0 or score is None:
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=self.engine_name,
                docking_version=version,
                scoring_function=self.scoring_function,
                docking_status="DOCKING_FAILED",
                pose_confidence_or_validation=(
                    f"Vina exited with code {proc.returncode}; see log {log_path}"
                ),
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )

        interactions = analyze_protein_ligand_interactions(
            docked_pdbqt_path=out_pdbqt,
            receptor_pdbqt_path=Path(protein.receptor_file_path),
            key_residues=binding_site.key_residues,
        )
        fp_payload = {
            "target_id": protein.target_id,
            "structure_id": protein.structure_id,
            "protein_prep_id": protein.preparation_id,
            "waters_retained": protein.waters_retained,
            "ligand_prep_id": ligand.ligand_prep_id,
            "binding_site_id": binding_site.binding_site_id,
            "center_xyz": binding_site.center_xyz,
            "box_size_xyz": binding_site.box_size_xyz,
            "engine": self.engine_name,
            "version": version,
            "scoring_function": self.scoring_function,
            "exhaustiveness": exhaustiveness,
            "num_modes": num_modes,
            "seed": seed,
        }
        proto_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        if interactions.binding_site_compatibility == "STERIC_CLASH_WARNING":
            status = "DOCKING_INCONCLUSIVE"
        elif interactions.binding_site_compatibility == "NO_POCKET_CONTACTS":
            status = "DOCKING_FAILED"
        elif protocol.protocol_valid:
            status = "DOCKING_QUALIFIED"
        else:
            status = "DOCKING_EXECUTED"

        return DockingQualificationRecord(
            target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
            target_pdb_id=protein.pdb_id,
            structure_source=protein.prep_status,
            protein_structure_version=protocol.protein_structure_version,
            protein_prep_details=f"{protein.prep_protocol} [prep_id={protein.preparation_id}]",
            target_variant=protein.variant_id,
            binding_site_definition=binding_site.description,
            binding_site_coordinates=binding_site.center_xyz,
            ligand_prep_method=f"{ligand.force_field_used} + Meeko PDBQT [prep_id={ligand.ligand_prep_id}]",
            protonation_tautomer_assumptions=ligand.protonation_assumption,
            docking_software=self.engine_name,
            docking_version=version,
            scoring_function=self.scoring_function,
            docking_score_kcal_mol=score,
            best_pose_coordinates_path=str(out_pdbqt),
            pose_confidence_or_validation=(
                f"Vina executed (exhaustiveness={exhaustiveness}, num_modes={num_modes}, seed={seed}, "
                f"protocol_validated={protocol.protocol_valid}); "
                f"key_contacts={interactions.key_binding_site_contacts}; log={log_path}"
            ),
            hydrogen_bonds=interactions.hydrogen_bonds,
            hydrophobic_interactions=interactions.hydrophobic_interactions,
            contact_residues=interactions.contact_residues,
            salt_bridges=interactions.salt_bridges,
            steric_clashes=interactions.steric_clashes,
            binding_site_compatibility=interactions.binding_site_compatibility,
            reference_ligand_comparison=(
                f"Docked to {binding_site.binding_site_id} (ref={binding_site.reference_ligand_name})"
            ),
            docking_status=status,
            protocol_validated=protocol.protocol_valid,
            protocol_fingerprint=proto_fp,
            reproducibility_seed=seed,
            conformer_3d_prepared=ligand.conformer_3d_prepared,
        )


class GninaAdapter(DockingEngineAdapter):
    engine_name = "gnina"
    scoring_function = "GNINA CNNscore + Vina"

    def is_available(self) -> bool:
        return _find_binary("gnina") is not None

    def get_version(self) -> Optional[str]:
        exe = _find_binary("gnina")
        if not exe:
            return None
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
            return (proc.stdout or proc.stderr).strip() or None
        except Exception:
            return None

    def dock(
        self,
        *,
        protein: PreparedProteinRecord,
        binding_site: BindingSiteDefinition,
        ligand: PreparedLigandRecord,
        protocol: DockingProtocolValidation,
        seed: int = 42,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        output_dir: Optional[Path] = None,
    ) -> DockingQualificationRecord:
        if not self.is_available():
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=None,
                scoring_function=None,
                docking_status="DOCKING_NOT_EVALUATED",
                pose_confidence_or_validation="GNINA binary not installed on PATH; scores are never substituted from Vina.",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )
        return DockingQualificationRecord(
            target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
            target_pdb_id=protein.pdb_id,
            structure_source=protein.prep_status,
            protein_structure_version=protocol.protein_structure_version,
            protein_prep_details=protein.prep_protocol,
            target_variant=protein.variant_id,
            binding_site_definition=binding_site.description,
            binding_site_coordinates=binding_site.center_xyz,
            docking_software=self.engine_name,
            docking_version=self.get_version(),
            scoring_function=self.scoring_function,
            docking_status="DOCKING_NOT_EVALUATED",
            pose_confidence_or_validation="GNINA detected; CLI execution not invoked in this run.",
            conformer_3d_prepared=ligand.conformer_3d_prepared,
            reproducibility_seed=seed,
        )


class SminaAdapter(DockingEngineAdapter):
    engine_name = "smina"
    scoring_function = "Smina Vinardo"

    def is_available(self) -> bool:
        return _find_binary("smina") is not None

    def get_version(self) -> Optional[str]:
        exe = _find_binary("smina")
        if not exe:
            return None
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
            return (proc.stdout or proc.stderr).strip() or None
        except Exception:
            return None

    def dock(
        self,
        *,
        protein: PreparedProteinRecord,
        binding_site: BindingSiteDefinition,
        ligand: PreparedLigandRecord,
        protocol: DockingProtocolValidation,
        seed: int = 42,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        output_dir: Optional[Path] = None,
    ) -> DockingQualificationRecord:
        if not self.is_available():
            return DockingQualificationRecord(
                target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
                target_pdb_id=protein.pdb_id,
                structure_source=protein.prep_status,
                protein_structure_version=protocol.protein_structure_version,
                protein_prep_details=protein.prep_protocol,
                target_variant=protein.variant_id,
                binding_site_definition=binding_site.description,
                binding_site_coordinates=binding_site.center_xyz,
                docking_software=None,
                scoring_function=None,
                docking_status="DOCKING_NOT_EVALUATED",
                pose_confidence_or_validation="Smina binary not installed on PATH; scores are never substituted from Vina.",
                conformer_3d_prepared=ligand.conformer_3d_prepared,
                reproducibility_seed=seed,
            )
        return DockingQualificationRecord(
            target_protein_id=f"{protein.target_id.upper()} ({protein.pdb_id})",
            target_pdb_id=protein.pdb_id,
            structure_source=protein.prep_status,
            protein_structure_version=protocol.protein_structure_version,
            protein_prep_details=protein.prep_protocol,
            target_variant=protein.variant_id,
            binding_site_definition=binding_site.description,
            binding_site_coordinates=binding_site.center_xyz,
            docking_software=self.engine_name,
            docking_version=self.get_version(),
            scoring_function=self.scoring_function,
            docking_status="DOCKING_NOT_EVALUATED",
            pose_confidence_or_validation="Smina detected; CLI execution not invoked in this run.",
            conformer_3d_prepared=ligand.conformer_3d_prepared,
            reproducibility_seed=seed,
        )
