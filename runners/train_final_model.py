"""
DrugAffinity Sub-Plan 4.4.3: Deterministic Final Model Training Runner.

Executes under Python isolated mode (-I -S).
Enforces:
1. Python interpreter startup flags and exact sys.path allowlist.
2. Commit identity and byte-safe Git blob object ID verification.
3. Independent two-pass dataset reconstruction from disk.
4. Raw buffer hashing of X_train_uint8, X_train_rf, y_train, and w_train.
5. Dual Random Forest fits (100 estimators, max_features=1.0, random_state=42, n_jobs=1).
6. Bit-for-bit Cython tree structure comparison across all 100 estimators.
7. Canonical model serialization to models/final_rf_model.joblib.
8. Reload verification and training-slice prediction parity.
9. Writing of comprehensive model metadata sidecar models/final_rf_model.meta.json.
10. Verifiable outer-test isolation (split-index and structure-hash row mapping only; zero outer-test label parsing, fingerprint decoding, or prediction).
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
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor

H_CODE = "cbe0a4e93c308bcc02e03d9132d8ab4458ee5823"
H_APPROVAL = "951fa255929bed4b7571c519c582076a55fbf725"
APPROVED_MANIFEST_SHA256 = "1de99b95a6d2e809d98e22acda3249aca94cbce77c34425dcf426d060d9adb8a"
APPROVED_UID_CHECKSUM = "f6019ff53960bc55058ed3a81e18edecb33b7c584a76e566c2807440d28401a6"

MANIFEST_RELPATH = "data/ml/egfr/pre_test_freeze_manifest_py313_17.json"
STD_CSV_RELPATH = "data/processed/egfr/EGFR_compounds_standardized.csv"
FP_CSV_RELPATH = "data/fingerprints/egfr/EGFR_compounds_fingerprints.csv"
SPLIT_JSON_RELPATH = "data/ml/egfr/scaffold_split_indices.json"
REC_MAP_CSV_RELPATH = "data/fingerprints/egfr/EGFR_compounds_record_map.csv"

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


def get_git_output(cmd_args: list[str]) -> str:
    res = subprocess.run(["git"] + cmd_args, cwd=WORKSPACE_ROOT, capture_output=True, text=True, check=True)
    return res.stdout.strip()


class InputFileLockManager:
    """Acquires shared read-only OS locks (FILE_SHARE_READ on Windows) to prevent
    external modification, truncation, deletion, or replacement of training inputs."""

    def __init__(self, paths: list[Path]):
        self.paths = paths
        self._handles: list[int] = []

    def _close_handles(self):
        if self._handles and os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            for handle in self._handles:
                kernel32.CloseHandle(handle)
            self._handles.clear()

    def __enter__(self):
        if os.name != "nt" or sys.platform != "win32":
            raise RuntimeError(
                f"CRITICAL ABORT: InputFileLockManager requires Windows (got os.name={os.name!r}, sys.platform={sys.platform!r})."
            )

        kernel32 = ctypes.windll.kernel32
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x00000080
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        kernel32.CreateFileW.argtypes = [
            ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
        ]
        kernel32.CreateFileW.restype = ctypes.c_void_p

        try:
            for p in self.paths:
                handle = kernel32.CreateFileW(
                    str(p), GENERIC_READ, FILE_SHARE_READ, None,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None
                )
                if handle == INVALID_HANDLE_VALUE or handle is None:
                    raise OSError(f"CRITICAL ABORT: Failed to acquire FILE_SHARE_READ lock on {p}")
                self._handles.append(handle)
        except Exception:
            self._close_handles()
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._close_handles()


def run_preflight_guard(expected_commit: str, actual_head: str):
    """Fail-closed guard: verify preflight_verifier.py blob and run it under -I -S."""
    assert actual_head == expected_commit, f"HEAD ({actual_head}) != expected ({expected_commit})"
    preflight_rel = "runners/preflight_verifier.py"
    preflight_path = WORKSPACE_ROOT / preflight_rel
    assert preflight_path.exists(), f"CRITICAL ABORT: Missing preflight verifier: {preflight_rel}"

    preflight_blob = get_git_output(["hash-object", "--no-filters", preflight_rel])
    expected_preflight_blob = get_git_output(["rev-parse", f"{actual_head}:{preflight_rel}"])
    assert preflight_blob == expected_preflight_blob, (
        f"CRITICAL ABORT: Preflight verifier blob mismatch ({preflight_blob} != {expected_preflight_blob})"
    )

    print(f"\n[PREFLIGHT GUARD] Verified preflight blob ({preflight_blob}); executing isolated preflight (-I -S)...")
    proc = subprocess.run(
        [sys.executable, "-I", "-S", str(preflight_path), "--expected-commit", expected_commit],
        cwd=WORKSPACE_ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CRITICAL ABORT: Preflight verifier failed with exit code {proc.returncode}; "
            "aborting training before data loading or model fitting."
        )
    print("[PASS] Fail-closed preflight guard passed (exit code 0).")


def verify_input_sha256(rel_path: str, expected_sha256: str) -> str:
    """Verify SHA-256 of a consumed input file immediately before loading it."""
    target = WORKSPACE_ROOT / rel_path
    assert target.exists(), f"CRITICAL ABORT: Missing required input file: {rel_path}"
    actual_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    assert actual_sha256 == expected_sha256, (
        f"CRITICAL ABORT: SHA-256 mismatch for {rel_path}: "
        f"actual={actual_sha256} != approved={expected_sha256}"
    )
    return actual_sha256


def verify_freeze_manifest() -> tuple[dict, str]:
    """Verify the freeze manifest SHA-256 against the approved hash before parsing."""
    actual_sha256 = verify_input_sha256(MANIFEST_RELPATH, APPROVED_MANIFEST_SHA256)
    manifest_path = WORKSPACE_ROOT / MANIFEST_RELPATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "artifact_checksums" in manifest, "CRITICAL ABORT: Manifest missing artifact_checksums"
    return manifest, actual_sha256


def assert_array_spec(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    expected_dtype,
    expected_byteorder: str,
    name: str,
):
    """Enforce shape, dtype, byte order, and C-contiguity invariants on training arrays."""
    assert sys.byteorder == "little", f"CRITICAL ABORT: Unsupported host byte order {sys.byteorder}"
    assert arr.shape == expected_shape, f"{name} shape {arr.shape} != {expected_shape}"
    assert arr.dtype == np.dtype(expected_dtype), f"{name} dtype {arr.dtype} != {np.dtype(expected_dtype)}"
    assert arr.dtype.byteorder == expected_byteorder, (
        f"{name} byteorder {arr.dtype.byteorder!r} != {expected_byteorder!r}"
    )
    assert arr.flags["C_CONTIGUOUS"], f"{name} is not C-contiguous"


def assert_trees_identical(rf_a: RandomForestRegressor, rf_b: RandomForestRegressor, comparison_label: str):
    """Compare all 8 Cython tree structure attributes across all 100 estimators."""
    assert len(rf_a.estimators_) == 100, f"{comparison_label}: rf_a estimator count != 100"
    assert len(rf_b.estimators_) == 100, f"{comparison_label}: rf_b estimator count != 100"
    for k in range(100):
        t_a = rf_a.estimators_[k].tree_
        t_b = rf_b.estimators_[k].tree_
        assert np.array_equal(t_a.children_left, t_b.children_left), f"{comparison_label}: Tree {k} children_left mismatch"
        assert np.array_equal(t_a.children_right, t_b.children_right), f"{comparison_label}: Tree {k} children_right mismatch"
        assert np.array_equal(t_a.feature, t_b.feature), f"{comparison_label}: Tree {k} feature mismatch"
        assert np.array_equal(t_a.threshold, t_b.threshold), f"{comparison_label}: Tree {k} threshold mismatch"
        assert np.array_equal(t_a.value, t_b.value), f"{comparison_label}: Tree {k} value mismatch"
        assert np.array_equal(t_a.n_node_samples, t_b.n_node_samples), f"{comparison_label}: Tree {k} n_node_samples mismatch"
        assert np.array_equal(t_a.weighted_n_node_samples, t_b.weighted_n_node_samples), (
            f"{comparison_label}: Tree {k} weighted_n_node_samples mismatch"
        )
        assert np.array_equal(t_a.impurity, t_b.impurity), f"{comparison_label}: Tree {k} impurity mismatch"


def load_training_data_from_disk(pass_num: int, approved_checksums: dict[str, str]):
    print(f"\n[PASS {pass_num}] Independent Data Reconstruction from Disk...")
    from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES
    std_csv = WORKSPACE_ROOT / STD_CSV_RELPATH
    fp_csv = WORKSPACE_ROOT / FP_CSV_RELPATH
    split_json = WORKSPACE_ROOT / SPLIT_JSON_RELPATH
    rec_map_csv = WORKSPACE_ROOT / REC_MAP_CSV_RELPATH

    # Verify split JSON immediately before loading
    verify_input_sha256(SPLIT_JSON_RELPATH, approved_checksums[SPLIT_JSON_RELPATH])
    split_data = json.loads(split_json.read_text(encoding="utf-8"))
    train_indices = split_data["train_indices"]
    test_indices = split_data["test_indices"]

    assert len(train_indices) == 4432
    assert len(test_indices) == 1131
    assert len(set(train_indices).intersection(set(test_indices))) == 0

    # Verify standardized CSV immediately before Stage 1 & Stage 2 reads
    verify_input_sha256(STD_CSV_RELPATH, approved_checksums[STD_CSV_RELPATH])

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
    assert all((r + 1) in set(skip_lines) for r in test_physical_rows)

    expected_train_hashes_order = df_hashes.iloc[sorted(train_physical_rows)]["structure_hash"].tolist()
    test_hashes_set = set(df_hashes.iloc[sorted(test_physical_rows)]["structure_hash"].tolist())

    # Stage 2: C-engine selective parse (skips all 1,131 outer-test lines and 5 excluded lines)
    df_train = pd.read_csv(
        std_csv,
        skiprows=skip_lines,
        usecols=["structure_hash", "calculated_pIC50"],
        dtype={"structure_hash": "string", "calculated_pIC50": np.float64},
        engine="c"
    )
    assert len(df_train) == 4432
    assert df_train["calculated_pIC50"].dtype == np.float64
    y_train = np.ascontiguousarray(df_train["calculated_pIC50"].to_numpy(dtype=np.float64))

    train_hashes = df_train["structure_hash"].tolist()
    assert train_hashes == expected_train_hashes_order
    unique_hashes = set(train_hashes)
    assert len(unique_hashes) == 4423
    assert unique_hashes.isdisjoint(test_hashes_set)

    # Calculate duplicate sample weights: w_i = 1 / m_s
    multiplicities = {}
    for sh in train_hashes:
        multiplicities[sh] = multiplicities.get(sh, 0) + 1

    w_train = np.empty(len(train_hashes), dtype=np.float64)
    for idx, sh in enumerate(train_hashes):
        w_train[idx] = 1.0 / float(multiplicities[sh])
    w_train = np.ascontiguousarray(w_train)
    assert np.isclose(w_train.sum(), 4423.0)

    # Verify fingerprint CSV immediately before loading
    verify_input_sha256(FP_CSV_RELPATH, approved_checksums[FP_CSV_RELPATH])

    # Decode unique training fingerprints (256 bytes -> 2048 bits little-endian)
    fp_lookup = {}
    seen_fp_hashes = set()
    decoded_fp_hashes = set()
    skipped_fp_rows = 0
    with open(fp_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sh = row["structure_hash"]
            assert sh not in seen_fp_hashes, f"Duplicate hash in FP CSV: {sh}"
            seen_fp_hashes.add(sh)

            if sh not in unique_hashes:
                skipped_fp_rows += 1
                continue

            decoded_fp_hashes.add(sh)
            raw_bytes = base64.b64decode(row["fp_bytes_b64"], validate=True)
            assert len(raw_bytes) == 256
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
            unpacked_bits = np.unpackbits(raw_u8, bitorder="little")
            assert len(unpacked_bits) == 2048
            assert np.isin(unpacked_bits, [0, 1]).all()
            fp_lookup[sh] = unpacked_bits

    assert len(fp_lookup) == 4423
    assert decoded_fp_hashes == unique_hashes
    assert decoded_fp_hashes.isdisjoint(test_hashes_set)
    assert skipped_fp_rows >= len(test_hashes_set)

    # Assemble X_train_uint8 in exact training record order
    X_train_u8 = np.empty((4432, 2048), dtype=np.uint8, order="C")
    for idx, sh in enumerate(train_hashes):
        X_train_u8[idx, :] = fp_lookup[sh]

    # Convert to C-contiguous float32 for Scikit-Learn tree builder
    X_train_rf = np.ascontiguousarray(X_train_u8.astype(np.float32, order="C"))

    # Strengthened array assertions: shape, dtype, byte order, C-contiguity
    assert_array_spec(X_train_u8, (4432, 2048), np.uint8, "|", "X_train_uint8")
    assert_array_spec(X_train_rf, (4432, 2048), np.float32, "=", "X_train_rf")
    assert_array_spec(y_train, (4432,), np.float64, "=", "y_train")
    assert_array_spec(w_train, (4432,), np.float64, "=", "w_train")

    # Compute raw memory buffer hashes
    h_x_u8 = hashlib.sha256(X_train_u8.tobytes()).hexdigest()
    h_x_rf = hashlib.sha256(X_train_rf.tobytes()).hexdigest()
    h_y = hashlib.sha256(y_train.tobytes()).hexdigest()
    h_w = hashlib.sha256(w_train.tobytes()).hexdigest()

    # Verify record-map CSV immediately before loading
    verify_input_sha256(REC_MAP_CSV_RELPATH, approved_checksums[REC_MAP_CSV_RELPATH])
    rec_map_df = pd.read_csv(rec_map_csv)
    primary_rec = rec_map_df[~rec_map_df["standardized_structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)].copy().reset_index(drop=True)
    assert len(primary_rec) == 5563
    train_uids = primary_rec.iloc[train_indices]["record_uid"].tolist()
    assert len(train_uids) == 4432
    h_uid = hashlib.sha256("\n".join(train_uids).encode("utf-8")).hexdigest()
    assert h_uid == APPROVED_UID_CHECKSUM, f"UID checksum mismatch: {h_uid}"

    # Separate structure-hash checksum (distinct from record UID checksum)
    h_sh = hashlib.sha256("\n".join(train_hashes).encode("utf-8")).hexdigest()

    print(f"[PASS {pass_num}] Input SHA-256 verified for split JSON, standardized CSV, fingerprint CSV, and record-map CSV.")
    print(f"[PASS {pass_num}] X_train_uint8 SHA-256 : {h_x_u8} ({X_train_u8.nbytes} bytes)")
    print(f"[PASS {pass_num}] X_train_rf    SHA-256 : {h_x_rf} ({X_train_rf.nbytes} bytes)")
    print(f"[PASS {pass_num}] y_train       SHA-256 : {h_y} ({y_train.nbytes} bytes)")
    print(f"[PASS {pass_num}] w_train       SHA-256 : {h_w} ({w_train.nbytes} bytes)")
    print(f"[PASS {pass_num}] Record UID   SHA-256 : {h_uid} (matches approved baseline)")
    print(f"[PASS {pass_num}] Struct Hash  SHA-256 : {h_sh} (distinct structure-hash checksum)")
    print(
        f"[PASS {pass_num}] Outer-test isolation: {len(test_physical_rows)} test rows skipped in Stage 2; "
        f"{skipped_fp_rows} non-training FP rows skipped (0 test labels parsed, 0 test FPs decoded)."
    )

    return {
        "X_u8": X_train_u8,
        "X_rf": X_train_rf,
        "y": y_train,
        "w": w_train,
        "hashes": train_hashes,
        "h_x_u8": h_x_u8,
        "h_x_rf": h_x_rf,
        "h_y": h_y,
        "h_w": h_w,
        "h_uid": h_uid,
        "h_sh": h_sh,
    }


def execute_final_training(expected_commit: str):
    print("=" * 70)
    print(" DrugAffinity Sub-Plan 4.4.3: Final Model Training Execution")
    print("=" * 70)

    # 1. Commit and Blob Pre-check + Fail-Closed Preflight Guard
    actual_head = get_git_output(["rev-parse", "HEAD"])
    assert actual_head == expected_commit, f"HEAD ({actual_head}) != expected ({expected_commit})"
    
    runner_blob = get_git_output(["hash-object", "--no-filters", "runners/train_final_model.py"])
    expected_runner_blob = get_git_output(["rev-parse", f"{actual_head}:runners/train_final_model.py"])
    assert runner_blob == expected_runner_blob, "Self-blob verification failed"

    run_preflight_guard(expected_commit, actual_head)

    # 2. Freeze Manifest Verification & Shared-Read Input Locking
    manifest, actual_manifest_sha256 = verify_freeze_manifest()
    approved_checksums = manifest["artifact_checksums"]
    print(f"[PASS] Freeze manifest SHA-256 verified against approved baseline: {actual_manifest_sha256}")

    input_paths = [
        WORKSPACE_ROOT / MANIFEST_RELPATH,
        WORKSPACE_ROOT / STD_CSV_RELPATH,
        WORKSPACE_ROOT / FP_CSV_RELPATH,
        WORKSPACE_ROOT / SPLIT_JSON_RELPATH,
        WORKSPACE_ROOT / REC_MAP_CSV_RELPATH,
    ]

    with InputFileLockManager(input_paths):
        print("[PASS] Shared-read locks (FILE_SHARE_READ) active on all 5 training input files.")

        # 3. Independent Two-Pass Loading (every file SHA-256 verified immediately before each load)
        load1 = load_training_data_from_disk(pass_num=1, approved_checksums=approved_checksums)
        load2 = load_training_data_from_disk(pass_num=2, approved_checksums=approved_checksums)

        print("\nVerifying bit-for-bit identity across independent disk loads...")
        assert load1["h_x_u8"] == load2["h_x_u8"], "X_uint8 buffer hash mismatch between loads"
        assert load1["h_x_rf"] == load2["h_x_rf"], "X_rf buffer hash mismatch between loads"
        assert load1["h_y"] == load2["h_y"], "y buffer hash mismatch between loads"
        assert load1["h_w"] == load2["h_w"], "w buffer hash mismatch between loads"
        assert load1["h_uid"] == load2["h_uid"], "Record UID checksum mismatch between loads"
        assert load1["h_sh"] == load2["h_sh"], "Structure hash checksum mismatch between loads"

        for key, label in [("X_u8", "X_train_uint8"), ("X_rf", "X_train_rf"), ("y", "y_train"), ("w", "w_train")]:
            assert load1[key].shape == load2[key].shape, f"{label} shape mismatch between loads"
            assert load1[key].dtype == load2[key].dtype, f"{label} dtype mismatch between loads"
            assert load1[key].flags["C_CONTIGUOUS"] and load2[key].flags["C_CONTIGUOUS"], f"{label} contiguity mismatch"
            assert load1[key].tobytes() == load2[key].tobytes(), f"{label} raw byte buffer mismatch between loads"
            assert np.array_equal(load1[key], load2[key]), f"{label} array contents not equal"
        print("[PASS] Independent disk reload verified bit-for-bit identical (shape, dtype, byteorder, C-contiguity, buffers, hashes).")

        # 4. Model Fitting — Run 1 (Canonical Model)
        print("\nFitting Canonical Model (Run 1)...")
        rf1 = RandomForestRegressor(**FROZEN_RF_18_PARAMS)
        assert rf1.get_params(deep=False) == FROZEN_RF_18_PARAMS
        rf1.fit(load1["X_rf"], load1["y"], sample_weight=load1["w"])
        print("[PASS] Run 1 fit complete (100 trees).")

        # 5. Model Fitting — Run 2 (Determinism Verification)
        print("\nFitting Verification Model (Run 2)...")
        rf2 = RandomForestRegressor(**FROZEN_RF_18_PARAMS)
        rf2.fit(load2["X_rf"], load2["y"], sample_weight=load2["w"])
        print("[PASS] Run 2 fit complete (100 trees).")

    # 6. Deep Cython Tree Attribute Comparison across all 100 Estimators (all 8 attributes)
    print("\nComparing all 100 Cython tree structures bit-for-bit between Run 1 and Run 2...")
    assert_trees_identical(rf1, rf2, "DualFit")
    print("[PASS] All 100 trees (all 8 attributes) are bit-for-bit identical between independent fits.")

    # 7. Model Serialization
    models_dir = WORKSPACE_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_artifact_path = models_dir / "final_rf_model.joblib"

    print(f"\nSerializing canonical model to {model_artifact_path}...")
    joblib.dump(rf1, model_artifact_path, compress=3)
    artifact_bytes = model_artifact_path.read_bytes()
    artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    print(f"[PASS] Model serialized successfully. File size: {len(artifact_bytes)} bytes")
    print(f"[PASS] Model Artifact SHA-256: {artifact_sha256}")

    # 8. Reload Verification (all 8 tree attributes across all 100 estimators)
    print("\nReloading model artifact for reload parity check...")
    rf_reloaded = joblib.load(model_artifact_path)
    assert rf_reloaded.get_params(deep=False) == FROZEN_RF_18_PARAMS
    assert_trees_identical(rf1, rf_reloaded, "ReloadParity")

    # Training-only prediction probe (20 samples)
    probe_orig = rf1.predict(load1["X_rf"][:20])
    probe_reloaded = rf_reloaded.predict(load1["X_rf"][:20])
    assert np.array_equal(probe_orig, probe_reloaded), "Prediction mismatch between original and reloaded model"
    print("[PASS] Reload parity verified bit-for-bit across all 100 trees (all 8 attributes) and training prediction probes.")

    # 9. Model Metadata Sidecar Generation
    meta_path = models_dir / "final_rf_model.meta.json"
    metadata = {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "RandomForestRegressor",
        "model_artifact": "models/final_rf_model.joblib",
        "model_artifact_sha256": artifact_sha256,
        "model_artifact_size_bytes": len(artifact_bytes),
        "target": "EGFR",
        "chembl_target_id": "CHEMBL203",
        "uniprot_id": "P00533",
        "hyperparameters": FROZEN_RF_18_PARAMS,
        "training_counts": {
            "n_training_records": 4432,
            "n_unique_structures": 4423,
            "n_singleton_structures": 4414,
            "n_duplicate_structures": 9,
            "total_sample_weight": 4423.0
        },
        "training_array_hashes": {
            "training_records_uid_checksum": load1["h_uid"],
            "training_structure_hashes_checksum": load1["h_sh"],
            "X_train_uint8_sha256": load1["h_x_u8"],
            "X_train_rf_float32_sha256": load1["h_x_rf"],
            "y_train_float64_sha256": load1["h_y"],
            "w_train_float64_sha256": load1["h_w"]
        },
        "fingerprint_configuration": {
            "type": "Morgan",
            "radius": 2,
            "n_bits": 2048,
            "bit_ordering": "little",
            "source_column": "fp_bytes_b64"
        },
        "dataset_and_split_references": {
            "standardized_csv_path": STD_CSV_RELPATH,
            "standardized_csv_sha256": approved_checksums[STD_CSV_RELPATH],
            "fingerprint_csv_path": FP_CSV_RELPATH,
            "fingerprint_csv_sha256": approved_checksums[FP_CSV_RELPATH],
            "split_indices_path": SPLIT_JSON_RELPATH,
            "split_indices_sha256": approved_checksums[SPLIT_JSON_RELPATH],
            "record_map_csv_path": REC_MAP_CSV_RELPATH,
            "record_map_csv_sha256": approved_checksums[REC_MAP_CSV_RELPATH]
        },
        "environment_reference": {
            "manifest_path": MANIFEST_RELPATH,
            "manifest_sha256": actual_manifest_sha256,
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "rdkit_version": "2026.9.2",
            "scipy_version": scipy.__version__,
            "joblib_version": joblib.__version__
        },
        "reproducibility": {
            "dual_fit_verified": True,
            "trees_compared": 100,
            "tree_attributes_compared": [
                "children_left",
                "children_right",
                "feature",
                "threshold",
                "value",
                "n_node_samples",
                "weighted_n_node_samples",
                "impurity",
            ],
            "tree_attributes_parity": True,
            "reload_prediction_parity_verified": True
        },
        "outer_test_isolation_statement": (
            "Split indices (N=1,131) and structure_hash row mapping were used only to construct skiprows "
            "exclusions; zero outer-test calculated_pIC50 labels were parsed, zero outer-test fp_bytes_b64 "
            "payloads were decoded, and zero outer-test predictions or test-derived summaries were generated. "
            "Outer-test evaluation is deferred entirely to Sub-Plan 4.4.4."
        )
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[PASS] Model metadata sidecar written to {meta_path}")

    print("\n" + "=" * 70)
    print(" SUB-PLAN 4.4.3 FINAL MODEL TRAINING COMPLETE AND VERIFIED (EXIT CODE 0)")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sub-Plan 4.4.3 Training Runner")
    parser.add_argument("--expected-commit", required=True, help="Expected Git commit hash")
    args = parser.parse_args()
    execute_final_training(args.expected_commit)
