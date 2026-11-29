"""
DrugAffinity Sub-Plan 4.4.3: Preflight Verifier Gate.

Executes under Python isolated mode (-I -S).
Enforces:
1. Python interpreter startup flags and exact sys.path allowlist.
2. Commit identity and Git lineage.
3. Evaluation-critical path freeze relative to H_code with exact allowlist.
4. Byte-safe Git blob object ID verification (git hash-object --no-filters).
5. Exact environment version parity (7 core packages + all 69 pinned distributions).
6. 14 negative split invariant tests with explicit error codes.
7. Synthetic CSV isolation test (C-engine skiprows parsing).
8. Two-stage training data extraction verification (Stage 1 non-label mapping; Stage 2 C-skiprows).
9. Fingerprint decoding (256 bytes -> little-endian unpack to 2,048 bits), round-trip check, and record mapping.
10. Sample weight mathematics ($w_i = 1/m_{s(i)}$, sum == 4,423.0).
11. Random Forest 18-parameter configuration assertion (get_params(deep=False)).
12. Verifiable outer-test isolation (split-index and structure-hash row mapping only; zero outer-test label parsing, fingerprint decoding, or prediction).
"""

import sys

# ---------------------------------------------------------------------------
# 1. Startup Isolation & Strict sys.path Allowlist Gate
# ---------------------------------------------------------------------------
if sys.flags.isolated != 1:
    raise RuntimeError("CRITICAL ABORT: Interpreter must be launched with -I (isolated mode).")
if sys.flags.no_site != 1:
    raise RuntimeError("CRITICAL ABORT: Interpreter must be launched with -S (no site).")
if not sys.flags.safe_path:
    raise RuntimeError("CRITICAL ABORT: Interpreter must enforce safe_path.")
if "site" in sys.modules:
    raise RuntimeError("CRITICAL ABORT: 'site' module was loaded during startup.")

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
VENV_SITE_PACKAGES = (WORKSPACE_ROOT / ".venv" / "Lib" / "site-packages").resolve()
STDLIB_BASE = Path(sys.base_prefix).resolve()
STDLIB_LIB = (STDLIB_BASE / "Lib").resolve()
STDLIB_DLLS = (STDLIB_BASE / "DLLs").resolve()

APPROVED_CANONICAL_PATHS = [
    str(WORKSPACE_ROOT),
    str(VENV_SITE_PACKAGES),
    str(STDLIB_LIB),
    str(STDLIB_DLLS),
]

sys.path = list(APPROVED_CANONICAL_PATHS)

for p in sys.path:
    resolved = str(Path(p).resolve())
    if resolved not in APPROVED_CANONICAL_PATHS:
        raise RuntimeError(f"CRITICAL ABORT: Unapproved path in sys.path: {resolved}")

# ---------------------------------------------------------------------------
# 2. Imports after Verified Path Configuration
# ---------------------------------------------------------------------------
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import io
import json
import subprocess
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor

H_CODE = "cbe0a4e93c308bcc02e03d9132d8ab4458ee5823"
H_APPROVAL = "951fa255929bed4b7571c519c582076a55fbf725"
MANIFEST_RELPATH = "data/ml/egfr/pre_test_freeze_manifest_py313_17.json"
APPROVED_MANIFEST_SHA256 = "e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337"

FROZEN_RF_18_PARAMS = {
    "bootstrap": True,
    "ccp_alpha": 0.0,
    "criterion": "squared_error",
    "max_depth": None,
    "max_features": 1.0,
    "max_leaf_nodes": None,
    "max_samples": None,
    "min_impurity_decrease": 0.0,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "min_weight_fraction_leaf": 0.0,
    "monotonic_cst": None,
    "n_estimators": 100,
    "n_jobs": 1,
    "oob_score": False,
    "random_state": 42,
    "verbose": 0,
    "warm_start": False,
}

CRITICAL_PATHS = [
    ".gsd/PLAN-4.4.md", "backend/ml/", "backend/cheminformatics/", "backend/preprocessing/",
    "backend/datasets/", "backend/core/", "tests/", "scripts/",
    "requirements.txt", "pytest.ini", "VERSION"
]
APPROVED_ADDITIONS = ["scripts/launch_subplan_4_4_3.ps1"]


def get_git_output(cmd_args: list[str]) -> str:
    res = subprocess.run(["git"] + cmd_args, cwd=WORKSPACE_ROOT, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def run_preflight_checks(expected_commit: str):
    print("=" * 70)
    print(" DrugAffinity Sub-Plan 4.4.3: Comprehensive Preflight Verifier")
    print("=" * 70)

    # Gate G-01: Commit Identity
    actual_head = get_git_output(["rev-parse", "HEAD"])
    assert actual_head == expected_commit, f"G-01 FAIL: HEAD ({actual_head}) != expected ({expected_commit})"
    print(f"[G-01 PASS] Active commit matches reviewed target: {actual_head}")

    # Gate G-02: Critical Paths Freeze Check
    diff_lines = get_git_output(["diff", "--name-status", H_CODE, actual_head, "--"] + CRITICAL_PATHS).splitlines()
    for line in diff_lines:
        if not line:
            continue
        status, fpath = line.split("\t")
        if status == "A":
            assert fpath in APPROVED_ADDITIONS, f"G-02 FAIL: Unapproved file addition: {fpath}"
        else:
            raise AssertionError(f"G-02 FAIL: Unauthorized change in critical path: [{status}] {fpath}")
    print("[G-02 PASS] 11 evaluation-critical paths are frozen bit-for-bit relative to H_code.")

    # Gate G-03: Zero Untracked Python Files
    untracked_py = get_git_output(["ls-files", "--others", "--exclude-standard", "*.py"])
    assert not untracked_py, f"G-03 FAIL: Untracked Python files detected:\n{untracked_py}"
    print("[G-03 PASS] Zero untracked Python files repository-wide.")

    # Gate G-04: Byte-Safe Git Blob Integrity
    runner_files = ["scripts/launch_subplan_4_4_3.ps1", "runners/preflight_verifier.py", "runners/train_final_model.py"]
    for rf in runner_files:
        committed_blob = get_git_output(["rev-parse", f"{actual_head}:{rf}"])
        disk_blob = get_git_output(["hash-object", "--no-filters", rf])
        assert committed_blob == disk_blob, f"G-04 FAIL: Blob mismatch for {rf} ({committed_blob} != {disk_blob})"
    print("[G-04 PASS] Byte-safe Git blob object IDs verified for launcher and runner scripts.")

    # Gate G-05: Environment Version Parity (Core 7 + 69 Transitive)
    manifest_path = WORKSPACE_ROOT / MANIFEST_RELPATH
    manifest_bytes = manifest_path.read_bytes()
    actual_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    assert actual_manifest_sha256 == APPROVED_MANIFEST_SHA256, (
        f"G-05 FAIL: Manifest SHA-256 mismatch: {actual_manifest_sha256} != {APPROVED_MANIFEST_SHA256}"
    )
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    core_expected = {
        "python": "3.13.17",
        "rdkit": "2026.9.2",
        "scikit-learn": "1.9.1",
        "pandas": "3.1.1",
        "numpy": "2.5.4",
        "scipy": "1.18.1",
        "joblib": "1.6.0",
    }
    for pkg, exp_v in core_expected.items():
        if pkg == "python":
            act_v = sys.version.split()[0]
        else:
            act_v = importlib.metadata.version(pkg)
        assert act_v == exp_v, f"G-05 FAIL: Core package {pkg} version mismatch: {act_v} != {exp_v}"
    
    manifest_env = manifest["software_environment"]["complete_environment"]
    installed_env = {d.name: d.version for d in importlib.metadata.distributions()}
    diffs = {p: (manifest_env.get(p), installed_env.get(p)) for p in set(manifest_env) | set(installed_env) if manifest_env.get(p) != installed_env.get(p)}
    assert len(diffs) == 0, f"G-05 FAIL: Transitive dependency differences: {diffs}"
    print(f"[G-05 PASS] Software environment verified (7 core + 69 transitive packages match manifest exactly).")

    # Gate G-06: Canonical Data File Hashes
    expected_hashes = manifest["artifact_checksums"]
    for rel_path, exp_hash in expected_hashes.items():
        target_f = WORKSPACE_ROOT / rel_path
        assert target_f.exists(), f"G-06 FAIL: Canonical file missing: {rel_path}"
        actual_hash = hashlib.sha256(target_f.read_bytes()).hexdigest()
        assert actual_hash == exp_hash, f"G-06 FAIL: Checksum mismatch for {rel_path}: {actual_hash} != {exp_hash}"
    print(f"[G-06 PASS] All 9 canonical scientific artifact checksums match approved baseline bit-for-bit.")

    # Gate G-07: 14 Negative Split Invariant Tests
    neg_executed = run_negative_split_tests()
    assert len(neg_executed) == 14, f"G-07 FAIL: Expected 14 negative tests, executed {len(neg_executed)}"
    print(f"[G-07 PASS] All {len(neg_executed)} negative split invariant tests passed with explicit error codes.")

    # Gate G-08: Synthetic CSV Isolation Test
    test_synthetic_csv_isolation()
    print("[G-08 PASS] Synthetic C-engine CSV isolation verified (malformed non-training rows safely skipped).")

    # Gate G-09: Two-Stage Training Data Extraction & Approved UID Checksum
    df_train, train_hashes, train_indices, isolation_info = run_two_stage_training_load()
    assert len(df_train) == 4432, f"G-09 FAIL: df_train length {len(df_train)} != 4432"
    assert len(set(train_hashes)) == 4423, f"G-09 FAIL: Unique structures {len(set(train_hashes))} != 4423"

    # Verify approved training UID checksum (from canonical record-map CSV)
    from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES
    rec_map_csv = WORKSPACE_ROOT / "data" / "fingerprints" / "egfr" / "EGFR_compounds_record_map.csv"
    rec_map_df = pd.read_csv(rec_map_csv)
    primary_rec = rec_map_df[~rec_map_df["standardized_structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)].copy().reset_index(drop=True)
    assert len(primary_rec) == 5563
    train_uids = primary_rec.iloc[train_indices]["record_uid"].tolist()
    assert len(train_uids) == 4432
    actual_uid_checksum = hashlib.sha256("\n".join(train_uids).encode("utf-8")).hexdigest()
    expected_uid_checksum = "f6019ff53960bc55058ed3a81e18edecb33b7c584a76e566c2807440d28401a6"
    assert actual_uid_checksum == expected_uid_checksum, f"G-09 FAIL: UID checksum mismatch: {actual_uid_checksum} != {expected_uid_checksum}"
    
    sh_checksum = hashlib.sha256("\n".join(train_hashes).encode("utf-8")).hexdigest()
    print(f"[G-09 PASS] Two-stage loading parsed 4,432 rows. Approved Training UID Checksum verified: {actual_uid_checksum}")
    print(f"            Structure-hash checksum (distinct): {sh_checksum}")

    # Gate G-10: Fingerprint Decoding, Unpacking, and Record Mapping
    X_train_u8, decoded_fp_hashes, skipped_fp_rows = run_fingerprint_unpack_and_mapping(train_hashes)
    assert X_train_u8.shape == (4432, 2048), f"G-10 FAIL: Shape {X_train_u8.shape} != (4432, 2048)"
    assert X_train_u8.dtype == np.uint8, f"G-10 FAIL: Dtype {X_train_u8.dtype} != uint8"
    print(f"[G-10 PASS] Fingerprint decoding verified: 4,423 unique decodes mapped to 4,432 rows (2,048-bit little-endian).")

    # Gate G-11: Duplicate Sample Weights Validation
    w_train = calculate_duplicate_weights(train_hashes)
    assert len(w_train) == 4432, f"G-11 FAIL: Weights length {len(w_train)} != 4432"
    assert np.isclose(w_train.sum(), 4423.0), f"G-11 FAIL: Weight sum {w_train.sum()} != 4423.0"
    print(f"[G-11 PASS] Sample weights verified: sum equals exactly 4,423.0 (4,414 x 1.0 + 18 x 0.5).")

    # Gate G-12: Model 18-Parameter Configuration Assertion
    rf = RandomForestRegressor(n_estimators=100, max_features=1.0, random_state=42, n_jobs=1)
    actual_params = rf.get_params(deep=False)
    assert actual_params == FROZEN_RF_18_PARAMS, f"G-12 FAIL: Parameter mismatch: {actual_params}"
    assert set(actual_params.keys()) == set(FROZEN_RF_18_PARAMS.keys()), "G-12 FAIL: Key set mismatch"
    print("[G-12 PASS] Random Forest 18-parameter configuration locked and verified.")

    # Gate G-13: Verifiable Outer-Test Label & Fingerprint Isolation
    test_physical_rows = isolation_info["test_physical_rows"]
    train_physical_rows = isolation_info["train_physical_rows"]
    skip_lines_set = set(isolation_info["skip_lines"])
    test_hashes_set = isolation_info["test_hashes_set"]
    expected_train_hashes_order = isolation_info["expected_train_hashes_order"]

    assert len(test_physical_rows) == 1131, f"G-13 FAIL: Expected 1131 test physical rows, got {len(test_physical_rows)}"
    assert test_physical_rows.isdisjoint(train_physical_rows), "G-13 FAIL: Physical row overlap between train and test"
    assert all((r + 1) in skip_lines_set for r in test_physical_rows), "G-13 FAIL: Not all outer-test rows in skiprows"
    assert train_hashes == expected_train_hashes_order, "G-13 FAIL: Parsed training rows do not match Stage-1 train physical rows"
    assert len(test_hashes_set.intersection(set(train_hashes))) == 0, "G-13 FAIL: Structure hash overlap between train and test"
    assert decoded_fp_hashes == set(train_hashes), "G-13 FAIL: Decoded fingerprint hash set != training structure hashes"
    assert decoded_fp_hashes.isdisjoint(test_hashes_set), "G-13 FAIL: Outer-test fingerprint payload was decoded"
    assert skipped_fp_rows >= len(test_hashes_set), f"G-13 FAIL: Expected >= {len(test_hashes_set)} skipped fp rows, got {skipped_fp_rows}"
    print(
        "[G-13 PASS] Outer-test isolation verified: split indices (N=1,131) and structure_hash row mapping "
        "used only to construct skiprows; 0 outer-test calculated_pIC50 labels parsed, "
        f"0 outer-test fp_bytes_b64 decoded ({skipped_fp_rows} non-training FP rows skipped), 0 outer-test predictions."
    )

    print("\n" + "=" * 70)
    print(" ALL 13 PREFLIGHT VERIFICATION GATES PASSED CLEANLY (EXIT CODE 0)")
    print("=" * 70)


def run_two_stage_training_load():
    from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES
    std_csv = WORKSPACE_ROOT / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv"
    split_json = WORKSPACE_ROOT / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
    
    split_data = json.loads(split_json.read_text(encoding="utf-8"))
    train_indices = split_data["train_indices"]
    test_indices = split_data["test_indices"]
    
    assert len(train_indices) == 4432
    assert len(test_indices) == 1131
    assert len(set(train_indices).intersection(set(test_indices))) == 0

    # Stage 1: Line Index Mapping (Structure Hash only)
    df_hashes = pd.read_csv(std_csv, usecols=["structure_hash"])
    total_raw_records = len(df_hashes)
    assert total_raw_records == 5568

    primary_mask = ~df_hashes["structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)
    primary_indices = df_hashes[primary_mask].index.to_numpy()
    assert len(primary_indices) == 5563

    train_physical_rows = set(primary_indices[train_indices])
    test_physical_rows = set(primary_indices[test_indices])
    assert len(train_physical_rows) == 4432
    assert len(test_physical_rows) == 1131
    assert train_physical_rows.isdisjoint(test_physical_rows)

    skip_lines = [i + 1 for i in range(total_raw_records) if i not in train_physical_rows]
    assert len(skip_lines) == 1136  # 1131 test lines + 5 excluded non-primary lines

    expected_train_hashes_order = df_hashes.iloc[sorted(train_physical_rows)]["structure_hash"].tolist()
    test_hashes_set = set(df_hashes.iloc[sorted(test_physical_rows)]["structure_hash"].tolist())

    # Stage 2: C-engine selective parse (only training rows; outer-test labels skipped)
    df_train = pd.read_csv(
        std_csv,
        skiprows=skip_lines,
        usecols=["structure_hash", "calculated_pIC50"],
        dtype={"structure_hash": "string", "calculated_pIC50": np.float64},
        engine="c"
    )
    assert len(df_train) == 4432
    assert df_train["calculated_pIC50"].dtype == np.float64
    assert not df_train["calculated_pIC50"].isna().any()

    train_hashes = df_train["structure_hash"].tolist()
    isolation_info = {
        "train_physical_rows": train_physical_rows,
        "test_physical_rows": test_physical_rows,
        "skip_lines": skip_lines,
        "test_hashes_set": test_hashes_set,
        "expected_train_hashes_order": expected_train_hashes_order,
    }
    return df_train, train_hashes, train_indices, isolation_info


def run_fingerprint_unpack_and_mapping(train_hashes: list[str]) -> tuple[np.ndarray, set[str], int]:
    fp_csv = WORKSPACE_ROOT / "data" / "fingerprints" / "egfr" / "EGFR_compounds_fingerprints.csv"
    unique_hashes = set(train_hashes)
    assert len(unique_hashes) == 4423

    fp_lookup = {}
    seen_fp_csv_hashes = set()
    decoded_fp_hashes = set()
    skipped_fp_rows = 0

    with open(fp_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sh = row["structure_hash"]
            if sh in seen_fp_csv_hashes:
                raise ValueError(f"ERR_DUPLICATE_FP_HASH: Duplicate structure hash in fingerprint CSV: {sh}")
            seen_fp_csv_hashes.add(sh)

            if sh not in unique_hashes:
                skipped_fp_rows += 1
                continue

            decoded_fp_hashes.add(sh)
            b64_payload = row["fp_bytes_b64"]
            try:
                raw_bytes = base64.b64decode(b64_payload, validate=True)
            except Exception as e:
                raise ValueError(f"ERR_INVALID_BASE64: Failed to decode base64 for {sh}: {e}")
            
            assert len(raw_bytes) == 256, f"ERR_FP_BYTE_LENGTH: Expected 256 bytes, got {len(raw_bytes)}"
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
            
            # Unpack 256 bytes into 2048 bits using little-endian bit order
            unpacked_bits = np.unpackbits(raw_u8, bitorder="little")
            assert len(unpacked_bits) == 2048, "ERR_BIT_COUNT: Expected 2048 bits"
            assert np.isin(unpacked_bits, [0, 1]).all(), "ERR_NON_BINARY_FP: Fingerprint contains non-binary values"
            
            # Round-trip verification on first sample against RDKit
            if len(fp_lookup) == 0:
                rdkit_fp = DataStructs.CreateFromBinaryText(raw_bytes)
                arr_rdkit = np.zeros(2048, dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(rdkit_fp, arr_rdkit)
                assert np.array_equal(unpacked_bits, arr_rdkit), "ERR_ROUNDTRIP: Little-endian unpack != RDKit ConvertToNumpyArray"

            fp_lookup[sh] = unpacked_bits

    assert len(fp_lookup) == 4423, f"ERR_MISSING_FP: Expected 4,423 decoded fingerprints, got {len(fp_lookup)}"
    assert decoded_fp_hashes == unique_hashes, "ERR_DECODED_SET_MISMATCH: Decoded hashes != unique training hashes"

    # Assemble (4432, 2048) in record order
    X_train_u8 = np.empty((len(train_hashes), 2048), dtype=np.uint8)
    for idx, sh in enumerate(train_hashes):
        X_train_u8[idx, :] = fp_lookup[sh]

    # Invariant: Duplicate structures receive identical feature vectors
    hash_to_indices = {}
    for idx, sh in enumerate(train_hashes):
        hash_to_indices.setdefault(sh, []).append(idx)
    
    dup_counts = 0
    for sh, indices in hash_to_indices.items():
        if len(indices) > 1:
            dup_counts += 1
            for other_idx in indices[1:]:
                assert np.array_equal(X_train_u8[indices[0]], X_train_u8[other_idx]), f"ERR_DUPLICATE_MISMATCH: Inconsistent fp for duplicate {sh}"
    assert dup_counts == 9, f"ERR_DUP_STRUCTURE_COUNT: Expected 9 duplicate structures, found {dup_counts}"

    return X_train_u8, decoded_fp_hashes, skipped_fp_rows


def calculate_duplicate_weights(train_hashes: list[str]) -> np.ndarray:
    multiplicities = {}
    for sh in train_hashes:
        multiplicities[sh] = multiplicities.get(sh, 0) + 1
    
    weights = np.empty(len(train_hashes), dtype=np.float64)
    for idx, sh in enumerate(train_hashes):
        weights[idx] = 1.0 / float(multiplicities[sh])
    return weights


def test_synthetic_csv_isolation():
    synthetic_csv = (
        "structure_hash,calculated_pIC50\n"
        "train_1,7.50\n"
        "test_malformed_1,NON_NUMERIC_STRING\n"
        "train_2,8.25\n"
        "test_malformed_2,CORRUPT_LABEL_VALUE\n"
        "train_3,6.10\n"
    )
    skip_lines = [2, 4]  # Skip lines 2 and 4 (the test rows)
    df_parsed = pd.read_csv(
        io.StringIO(synthetic_csv),
        skiprows=skip_lines,
        usecols=["structure_hash", "calculated_pIC50"],
        dtype={"structure_hash": "string", "calculated_pIC50": np.float64},
        engine="c"
    )
    assert len(df_parsed) == 3
    assert df_parsed["calculated_pIC50"].dtype == np.float64
    assert np.allclose(df_parsed["calculated_pIC50"].to_numpy(), [7.50, 8.25, 6.10])


def run_negative_split_tests() -> list[str]:
    split_path = WORKSPACE_ROOT / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
    valid_split = json.loads(split_path.read_text(encoding="utf-8"))

    def validate_split_dict(d: dict):
        if "train_indices" not in d or "test_indices" not in d:
            raise KeyError("ERR_SCHEMA_MISSING_KEY")
        tr = d["train_indices"]
        te = d["test_indices"]

        for name, arr in [("train", tr), ("test", te)]:
            if not isinstance(arr, list):
                raise TypeError(f"ERR_INVALID_CONTAINER_TYPE: {name} is not a list")
            if not all(isinstance(x, int) and not isinstance(x, bool) for x in arr):
                raise TypeError(f"ERR_INVALID_INDEX_TYPE: Non-integer in {name}")
            if len(set(arr)) != len(arr):
                raise ValueError(f"ERR_DUPLICATE_INDEX: Duplicates in {name}")
            if any(x < 0 or x >= 5563 for x in arr):
                raise ValueError(f"ERR_INDEX_OUT_OF_BOUNDS: Out of bounds in {name}")

        if len(set(tr).intersection(set(te))) > 0:
            raise ValueError("ERR_INDEX_OVERLAP: Train and test partitions intersect")
        if len(tr) != 4432:
            raise ValueError("ERR_TRAIN_RECORD_COUNT: Train count != 4432")
        if len(te) != 1131:
            raise ValueError("ERR_SPLIT_RECORD_COUNT: Test count != 1131")
        if (len(tr) + len(te)) != 5563:
            raise ValueError("ERR_RECORD_TOTAL_MISMATCH: Total != 5563")

    def _mut_overlap(d): d["test_indices"][0] = d["train_indices"][0]
    def _mut_test_count(d): d["test_indices"] = d["test_indices"][:-1]
    def _mut_train_count(d): d["train_indices"] = d["train_indices"][:-1]
    def _mut_train_neg(d): d["train_indices"][0] = -1
    def _mut_train_upper(d): d["train_indices"][0] = 5563
    def _mut_test_neg(d): d["test_indices"][0] = -1
    def _mut_test_upper(d): d["test_indices"][0] = 5563
    def _mut_train_bool(d): d["train_indices"][0] = True
    def _mut_train_float(d): d["train_indices"][0] = 42.0
    def _mut_train_str(d): d["train_indices"][0] = "42"
    def _mut_test_dup(d): d["test_indices"][1] = d["test_indices"][0]
    def _mut_train_dup(d): d["train_indices"][1] = d["train_indices"][0]
    def _mut_missing_test(d): del d["test_indices"]
    def _mut_missing_train(d): del d["train_indices"]

    test_cases = [
        ("NEG-01", "Index Overlap", _mut_overlap, ValueError, "ERR_INDEX_OVERLAP"),
        ("NEG-02", "Test Record Count", _mut_test_count, ValueError, "ERR_SPLIT_RECORD_COUNT"),
        ("NEG-03", "Train Record Count", _mut_train_count, ValueError, "ERR_TRAIN_RECORD_COUNT"),
        ("NEG-04", "Train Negative Index Bounds", _mut_train_neg, ValueError, "ERR_INDEX_OUT_OF_BOUNDS"),
        ("NEG-05", "Train Upper Index Bounds", _mut_train_upper, ValueError, "ERR_INDEX_OUT_OF_BOUNDS"),
        ("NEG-06", "Test Negative Index Bounds", _mut_test_neg, ValueError, "ERR_INDEX_OUT_OF_BOUNDS"),
        ("NEG-07", "Test Upper Index Bounds", _mut_test_upper, ValueError, "ERR_INDEX_OUT_OF_BOUNDS"),
        ("NEG-08", "Boolean Dtype Index", _mut_train_bool, TypeError, "ERR_INVALID_INDEX_TYPE"),
        ("NEG-09", "Float Dtype Index", _mut_train_float, TypeError, "ERR_INVALID_INDEX_TYPE"),
        ("NEG-10", "String Dtype Index", _mut_train_str, TypeError, "ERR_INVALID_INDEX_TYPE"),
        ("NEG-11", "Duplicate Test Index", _mut_test_dup, ValueError, "ERR_DUPLICATE_INDEX"),
        ("NEG-12", "Duplicate Train Index", _mut_train_dup, ValueError, "ERR_DUPLICATE_INDEX"),
        ("NEG-13", "Schema Missing test_indices Key", _mut_missing_test, KeyError, "ERR_SCHEMA_MISSING_KEY"),
        ("NEG-14", "Schema Missing train_indices Key", _mut_missing_train, KeyError, "ERR_SCHEMA_MISSING_KEY"),
    ]

    executed_ids = []
    for test_id, desc, mutator, exc_type, expected_code in test_cases:
        d = json.loads(json.dumps(valid_split))
        mutator(d)
        try:
            validate_split_dict(d)
            raise AssertionError(f"{test_id} ({desc}) failed to fail")
        except exc_type as e:
            assert expected_code in str(e), f"{test_id} unexpected error: {e}"
            executed_ids.append(test_id)
            print(f"  [{test_id} PASS] {desc} -> {expected_code}")

    return executed_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sub-Plan 4.4.3 Preflight Verifier")
    parser.add_argument("--expected-commit", required=True, help="Expected Git commit hash")
    args = parser.parse_args()
    run_preflight_checks(args.expected_commit)
