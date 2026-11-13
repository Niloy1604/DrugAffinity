"""
Pre-Test Freeze Manifest & Git Provenance Verification Protocol.

Enforces the approved Plan 4.4 auditable scientific provenance and workflow-control
safeguards prior to outer test-set access:
1. Centralized EVALUATION_CRITICAL_PATHS list.
2. Two-stage Git provenance checks (H_code and H_approval).
3. Six-Point Provenance Verification Gate.
4. Pre-Test Freeze Manifest generation and SHA-256 hashing.
"""

import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# Centralized list of all evaluation-critical paths
EVALUATION_CRITICAL_PATHS: List[str] = [
    ".gsd/PLAN-4.4.md",
    "backend/ml/",
    "backend/cheminformatics/",
    "backend/preprocessing/",
    "backend/datasets/",
    "backend/core/",
    "tests/",
    "scripts/",
    "requirements.txt",
    "pytest.ini",
    "VERSION",
]

# Canonical registered expected artifact baseline hashes
APPROVED_ARTIFACT_HASHES: Dict[str, str] = {
    "data/raw/egfr/EGFR_compounds.csv": "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016",
    "data/processed/egfr/EGFR_compounds_standardized.csv": "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792",
    "data/fingerprints/egfr/EGFR_compounds_fingerprints.csv": "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702",
    "data/fingerprints/egfr/EGFR_compounds_record_map.csv": "3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402",
    "data/ml/egfr/scaffold_split_indices.json": "5fc7e2ba8bf10a01e1ba78058f12b393f88d9b7c165721d20c1aa0736e73d10e",
}


def _find_repo_root() -> Path:
    cwd = Path.cwd()
    for parent in [cwd] + list(cwd.parents):
        if (parent / "backend").exists() and (parent / "data").exists():
            return parent
    return cwd


def compute_file_sha256(filepath: Union[str, Path]) -> str:
    """
    Compute cryptographic SHA-256 hash of a file.
    """
    p = Path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"Target file for SHA-256 not found: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_git_command(
    args: List[str],
    cwd: Optional[Path] = None,
) -> Tuple[int, str, str]:
    """
    Execute a Git command safely via subprocess and capture output.
    """
    repo = cwd or _find_repo_root()
    cmd = ["git"] + args
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


def verify_git_commit_exists(
    commit_hash: str,
    cwd: Optional[Path] = None,
) -> bool:
    """
    Verify that a commit hash exists in local Git history.
    """
    clean_hash = commit_hash.strip()
    if not clean_hash:
        return False
    ret, _, _ = run_git_command(["cat-file", "-e", f"{clean_hash}^{{commit}}"], cwd=cwd)
    return ret == 0


def verify_git_commit_ancestor(
    ancestor_hash: str,
    descendant_hash: str,
    cwd: Optional[Path] = None,
) -> bool:
    """
    Verify that descendant_hash descends from ancestor_hash in Git history.
    """
    ret, _, _ = run_git_command(
        ["merge-base", "--is-ancestor", ancestor_hash.strip(), descendant_hash.strip()],
        cwd=cwd,
    )
    return ret == 0


def get_git_head_commit(cwd: Optional[Path] = None) -> str:
    """Retrieve the current Git HEAD commit hash."""
    ret, out, _ = run_git_command(["rev-parse", "HEAD"], cwd=cwd)
    if ret != 0 or not out:
        raise RuntimeError("Failed to resolve Git HEAD commit hash")
    return out.strip()


def verify_git_paths_diff_clean(
    commit_a: str,
    commit_b: str,
    paths: Optional[List[str]] = None,
    cwd: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    """
    Verify that zero tracked files in specified paths changed between commit_a and commit_b.

    Returns:
        (is_clean, changed_files_list)
    """
    target_paths = paths or EVALUATION_CRITICAL_PATHS
    args = ["diff", "--name-only", commit_a.strip(), commit_b.strip(), "--"] + target_paths
    ret, out, _ = run_git_command(args, cwd=cwd)
    if ret != 0:
        return False, [f"Git diff error between {commit_a} and {commit_b}"]
    changed = [line.strip() for line in out.splitlines() if line.strip()]
    return len(changed) == 0, changed


def verify_git_working_tree_clean(
    paths: Optional[List[str]] = None,
    cwd: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    """
    Verify that no staged, unstaged, or untracked changes exist in the specified paths.

    Returns:
        (is_clean, uncommitted_files_list)
    """
    target_paths = paths or EVALUATION_CRITICAL_PATHS
    args = ["status", "--porcelain", "--"] + target_paths
    ret, out, _ = run_git_command(args, cwd=cwd)
    if ret != 0:
        return False, ["Git status error"]
    uncommitted = [line.strip() for line in out.splitlines() if line.strip()]
    return len(uncommitted) == 0, uncommitted


def verify_six_point_provenance(
    code_commit_hash: str,
    approval_commit_hash: str,
    manifest_path: Union[str, Path],
    expected_manifest_sha256: str,
    cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute the Six-Point Provenance Verification Gate.

    Checks:
    (1) Frozen source-code commit H_code exists.
    (2) Approval commit H_approval descends from H_code.
    (3) Zero evaluation-critical tracked files changed between H_code and H_approval.
    (4) Zero evaluation-critical tracked files changed between H_code and current HEAD.
    (5) Zero staged, unstaged, or untracked changes exist in evaluation-critical paths.
    (6) Manifest SHA-256 and referenced artifact hashes match approved disk state.

    Returns:
        Dictionary summarizing the verification outcome for each check.
    """
    repo = cwd or _find_repo_root()
    results: Dict[str, Any] = {
        "check_1_code_commit_exists": False,
        "check_2_approval_descends_from_code": False,
        "check_3_clean_diff_code_vs_approval": False,
        "check_4_clean_diff_code_vs_head": False,
        "check_5_clean_working_tree": False,
        "check_6_manifest_and_artifacts_match": False,
        "details": {},
        "all_passed": False,
    }

    # Check 1: H_code exists
    c1 = verify_git_commit_exists(code_commit_hash, cwd=repo)
    results["check_1_code_commit_exists"] = c1
    results["details"]["code_commit"] = code_commit_hash

    # Check 2: H_approval descends from H_code
    c2 = verify_git_commit_ancestor(code_commit_hash, approval_commit_hash, cwd=repo)
    results["check_2_approval_descends_from_code"] = c2
    results["details"]["approval_commit"] = approval_commit_hash

    # Check 3: Diff H_code vs H_approval across critical paths
    c3, diff_3 = verify_git_paths_diff_clean(code_commit_hash, approval_commit_hash, cwd=repo)
    results["check_3_clean_diff_code_vs_approval"] = c3
    results["details"]["changed_code_vs_approval"] = diff_3

    # Check 4: Diff H_code vs HEAD across critical paths
    head = get_git_head_commit(cwd=repo)
    c4, diff_4 = verify_git_paths_diff_clean(code_commit_hash, head, cwd=repo)
    results["check_4_clean_diff_code_vs_head"] = c4
    results["details"]["head_commit"] = head
    results["details"]["changed_code_vs_head"] = diff_4

    # Check 5: Working tree status across critical paths
    c5, uncommitted = verify_git_working_tree_clean(cwd=repo)
    results["check_5_clean_working_tree"] = c5
    results["details"]["uncommitted_critical_files"] = uncommitted

    # Check 6: Manifest SHA-256 and artifact hashes
    m_path = Path(manifest_path)
    c6 = False
    artifact_mismatches = []
    if m_path.exists():
        actual_m_sha = compute_file_sha256(m_path)
        if actual_m_sha.lower() == expected_manifest_sha256.strip().lower():
            # Check referenced artifacts
            for rel_path, exp_hash in APPROVED_ARTIFACT_HASHES.items():
                target_f = repo / rel_path
                if not target_f.exists():
                    artifact_mismatches.append(f"Missing file: {rel_path}")
                else:
                    act_hash = compute_file_sha256(target_f)
                    if act_hash.lower() != exp_hash.lower():
                        artifact_mismatches.append(f"Mismatch in {rel_path}: expected {exp_hash}, got {act_hash}")
            c6 = len(artifact_mismatches) == 0
        else:
            artifact_mismatches.append(
                f"Manifest hash mismatch: expected {expected_manifest_sha256}, got {actual_m_sha}"
            )
    else:
        artifact_mismatches.append(f"Manifest file not found: {m_path}")

    results["check_6_manifest_and_artifacts_match"] = c6
    results["details"]["artifact_mismatches"] = artifact_mismatches

    results["all_passed"] = c1 and c2 and c3 and c4 and c5 and c6
    return results


class PreTestFreezeManifestBuilder:
    """
    Builder for assembling and serializing the Pre-Test Freeze Manifest.
    """

    def __init__(
        self,
        code_commit_hash: str,
        applicability_domain_d90: float,
        applicability_domain_d99: float,
        target_id: str = "egfr",
        repo_root: Optional[Path] = None,
    ) -> None:
        self.code_commit_hash = code_commit_hash.strip()
        self.ad_d90 = float(applicability_domain_d90)
        self.ad_d99 = float(applicability_domain_d99)
        self.target_id = target_id.strip().lower()
        self.repo_root = repo_root or _find_repo_root()

    def build(self) -> Dict[str, Any]:
        """
        Assemble the pre-test freeze manifest dictionary.
        """
        import sklearn
        import rdkit
        import numpy

        # Compute empirical SHA-256 hashes of disk artifacts
        artifact_hashes: Dict[str, str] = {}
        for rel_path in APPROVED_ARTIFACT_HASHES.keys():
            full_p = self.repo_root / rel_path
            artifact_hashes[rel_path] = compute_file_sha256(full_p)

        manifest = {
            "manifest_version": "1.3.4",
            "target": self.target_id,
            "target_uniprot": "P00533",
            "target_chembl": "CHEMBL203",
            "source_code_commit": self.code_commit_hash,
            "evaluation_critical_paths": EVALUATION_CRITICAL_PATHS,
            "artifact_checksums": artifact_hashes,
            "model_specification": {
                "model_class": "sklearn.ensemble.RandomForestRegressor",
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "max_features": 1.0,
                    "criterion": "squared_error",
                    "random_state": 42,
                    "n_jobs": -1,
                },
                "random_state": 42,
            },
            "training_population": {
                "n_records": 4432,
                "n_unique_structures": 4423,
                "total_structure_weight": 4423.0,
                "duplicate_weighting_policy": "w=1.0 for singletons, w=0.5 for duplicates",
            },
            "fingerprint_configuration": {
                "algorithm": "Morgan",
                "radius": 2,
                "n_bits": 2048,
                "include_chirality": True,
                "generator": "rdFingerprintGenerator.GetMorganGenerator",
            },
            "applicability_domain": {
                "metric": "nearest_neighbor_tanimoto_complement",
                "calibration_population": "4423 unique training structures (self-similarity excluded)",
                "d90_threshold": self.ad_d90,
                "d99_threshold": self.ad_d99,
                "boundaries": {
                    "IN_DOMAIN": f"distance <= {self.ad_d90:.4f}",
                    "BORDERLINE": f"{self.ad_d90:.4f} < distance <= {self.ad_d99:.4f}",
                    "OUT_OF_DOMAIN": f"distance > {self.ad_d99:.4f}",
                },
            },
            "operational_potency_tiers": {
                "weak": {"pic50_range": "< 6.0", "ic50_range": "> 1000 nM", "interval": "(-inf, 6.0)"},
                "intermediate": {"pic50_range": "[6.0, 8.0)", "ic50_range": "10 nM < IC50 <= 1000 nM", "interval": "[6.0, 8.0)"},
                "high": {"pic50_range": ">= 8.0", "ic50_range": "<= 10 nM", "interval": "[8.0, inf)"},
            },
            "bootstrap_configuration": {
                "n_replicates": 1000,
                "resampling_unit": "intact Bemis-Murcko scaffold clusters",
                "confidence_level": 0.95,
                "minimum_valid_proportion": 0.95,
                "metrics_with_ci": ["mae_w", "rmse_w", "r2_w", "spearman_rho_s"],
            },
            "software_environment": {
                "python_version": sys.version.split()[0],
                "sklearn_version": sklearn.__version__,
                "rdkit_version": rdkit.__version__,
                "numpy_version": numpy.__version__,
            },
        }
        return manifest

    def save(
        self,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, str]:
        """
        Build and write manifest to JSON, returning (path, sha256_hash).
        """
        dest = Path(output_path) if output_path else self.repo_root / "data" / "ml" / self.target_id / "pre_test_freeze_manifest.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        manifest_data = self.build()

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, sort_keys=True)

        sha = compute_file_sha256(dest)
        return dest, sha
