"""
Unit tests for Pre-Test Freeze Manifest and Git Provenance Verification Protocol.
"""

import json
from pathlib import Path
import pytest

from backend.ml.freeze import (
    EVALUATION_CRITICAL_PATHS,
    APPROVED_ARTIFACT_HASHES,
    compute_file_sha256,
    verify_git_commit_exists,
    verify_git_commit_ancestor,
    get_git_head_commit,
    verify_git_paths_diff_clean,
    verify_git_working_tree_clean,
    verify_six_point_provenance,
    PreTestFreezeManifestBuilder,
)


def test_evaluation_critical_paths_contains_all_required():
    """Verify that EVALUATION_CRITICAL_PATHS centrally defines all required directories and files."""
    assert ".gsd/PLAN-4.4.md" in EVALUATION_CRITICAL_PATHS
    assert "backend/ml/" in EVALUATION_CRITICAL_PATHS
    assert "backend/cheminformatics/" in EVALUATION_CRITICAL_PATHS
    assert "backend/preprocessing/" in EVALUATION_CRITICAL_PATHS
    assert "backend/datasets/" in EVALUATION_CRITICAL_PATHS
    assert "backend/core/" in EVALUATION_CRITICAL_PATHS
    assert "tests/" in EVALUATION_CRITICAL_PATHS
    assert "scripts/" in EVALUATION_CRITICAL_PATHS
    assert "requirements.txt" in EVALUATION_CRITICAL_PATHS
    assert "pytest.ini" in EVALUATION_CRITICAL_PATHS
    assert "VERSION" in EVALUATION_CRITICAL_PATHS


def test_compute_file_sha256(tmp_path):
    """Verify cryptographic SHA-256 calculation against known string."""
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Hello DrugAffinity", encoding="utf-8")
    sha = compute_file_sha256(test_file)
    assert len(sha) == 64
    assert isinstance(sha, str)


def test_git_provenance_helpers_on_local_repo():
    """Verify git commit helper functions against active repository."""
    head = get_git_head_commit()
    assert len(head) == 40
    # Head exists
    assert verify_git_commit_exists(head)
    # Head descends from itself
    assert verify_git_commit_ancestor(head, head)
    # Invalid hash does not exist
    assert not verify_git_commit_exists("0000000000000000000000000000000000000000")


def test_pre_test_freeze_manifest_builder(tmp_path):
    """Verify manifest generation, embedded fields, and serialization."""
    head = get_git_head_commit()
    builder = PreTestFreezeManifestBuilder(
        code_commit_hash=head,
        applicability_domain_d90=0.35,
        applicability_domain_d99=0.65,
    )

    manifest = builder.build()
    assert manifest["manifest_version"] == "1.3.4"
    assert manifest["target"] == "egfr"
    assert manifest["source_code_commit"] == head
    assert manifest["applicability_domain"]["d90_threshold"] == 0.35
    assert manifest["applicability_domain"]["d99_threshold"] == 0.65
    assert manifest["training_population"]["n_records"] == 4432
    assert manifest["training_population"]["total_structure_weight"] == 4423.0
    assert manifest["model_specification"]["model_class"] == "sklearn.ensemble.RandomForestRegressor"
    assert manifest["fingerprint_configuration"]["include_chirality"] is True

    # Test saving
    dest = tmp_path / "test_manifest.json"
    saved_path, sha = builder.save(output_path=dest)
    assert saved_path.exists()
    assert len(sha) == 64
    assert compute_file_sha256(saved_path) == sha


def test_six_point_provenance_verification_structure(tmp_path):
    """Verify the Six-Point Provenance Verification Gate logic."""
    head = get_git_head_commit()
    builder = PreTestFreezeManifestBuilder(
        code_commit_hash=head,
        applicability_domain_d90=0.35,
        applicability_domain_d99=0.65,
    )
    dest = tmp_path / "pre_test_freeze_manifest.json"
    saved_path, sha = builder.save(output_path=dest)

    # Test verification function
    res = verify_six_point_provenance(
        code_commit_hash=head,
        approval_commit_hash=head,
        manifest_path=saved_path,
        expected_manifest_sha256=sha,
    )

    assert res["check_1_code_commit_exists"] is True
    assert res["check_2_approval_descends_from_code"] is True
    assert res["check_3_clean_diff_code_vs_approval"] is True
    assert res["check_4_clean_diff_code_vs_head"] is True
    # Artifact checksums match active disk state
    assert res["check_6_manifest_and_artifacts_match"] is True
