"""
DrugAffinity Sub-Plan 4.4.4: Held-Out Scaffold Outer-Test Evaluation Runner.

Executes under Python isolated mode (-I -S).
Strictly read-only with respect to the frozen model, hyperparameters,
scaffold split, dataset, and applicability-domain thresholds.
Never calls .fit() on the final model.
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
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import subprocess
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from backend.ml.dataset import EXCLUDED_STRUCTURE_HASHES
from backend.ml.domain import ApplicabilityDomain, compute_ensemble_disagreement
from backend.ml.evaluation import (
    assign_potency_tier,
    compute_residual_diagnostics,
    compute_scaffold_bootstrap_confidence_intervals,
    compute_weighted_metrics,
)
from backend.ml.scaffold import extract_bemis_murcko_scaffold

H_CODE = "cbe0a4e93c308bcc02e03d9132d8ab4458ee5823"
MANIFEST_RELPATH = "data/ml/egfr/pre_test_freeze_manifest_py313_17.json"
APPROVED_MANIFEST_SHA256 = "e5199681ad9fa9a966e10001062ef9032ab961740117fee15087adf32bdd1337"
APPROVED_MODEL_SHA256 = "49b057feab819ef03e4795549ecbf975a3065286fa56a80b64fcf5cbf85c7b1d"
STD_CSV_RELPATH = "data/processed/egfr/EGFR_compounds_standardized.csv"
FP_CSV_RELPATH = "data/fingerprints/egfr/EGFR_compounds_fingerprints.csv"
SPLIT_JSON_RELPATH = "data/ml/egfr/scaffold_split_indices.json"
REC_MAP_CSV_RELPATH = "data/fingerprints/egfr/EGFR_compounds_record_map.csv"
CV_BENCHMARK_RELPATH = "data/ml/egfr/model_benchmarks_cv.json"

CRITICAL_PATHS = [
    ".gsd/PLAN-4.4.md", "backend/ml/", "backend/cheminformatics/", "backend/preprocessing/",
    "backend/datasets/", "backend/core/", "tests/", "scripts/",
    "requirements.txt", "pytest.ini", "VERSION",
]
APPROVED_ADDITIONS = ["scripts/launch_subplan_4_4_3.ps1"]


def get_git_output(cmd_args: list[str]) -> str:
    res = subprocess.run(["git"] + cmd_args, cwd=WORKSPACE_ROOT, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_fingerprints_for_hashes(fp_csv: Path, target_hashes: set[str]) -> np.ndarray:
    """Decode 256-byte base64 fingerprints into (len(ordered), 2048) uint8 for a hash set."""
    fp_lookup: dict[str, np.ndarray] = {}
    with open(fp_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sh = row["structure_hash"]
            if sh in target_hashes and sh not in fp_lookup:
                raw_bytes = base64.b64decode(row["fp_bytes_b64"], validate=True)
                assert len(raw_bytes) == 256, f"Expected 256 bytes for {sh}, got {len(raw_bytes)}"
                raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
                fp_lookup[sh] = np.unpackbits(raw_u8, bitorder="little")
    assert len(fp_lookup) == len(target_hashes), (
        f"Missing fingerprints: expected {len(target_hashes)}, got {len(fp_lookup)}"
    )
    return fp_lookup


def execute_outer_test_evaluation(expected_commit: str):
    print("=" * 70)
    print(" DrugAffinity Sub-Plan 4.4.4: Held-Out Outer-Test Evaluation")
    print("=" * 70)

    # 1. Commit, Critical Path Freeze, Manifest, Environment & Artifact Verification
    actual_head = get_git_output(["rev-parse", "HEAD"])
    assert actual_head == expected_commit, f"HEAD ({actual_head}) != expected ({expected_commit})"

    diff_lines = get_git_output(["diff", "--name-status", H_CODE, actual_head, "--"] + CRITICAL_PATHS).splitlines()
    for line in diff_lines:
        if not line:
            continue
        status, fpath = line.split("\t")
        if status == "A":
            assert fpath in APPROVED_ADDITIONS, f"Unapproved addition in critical path: {fpath}"
        else:
            raise AssertionError(f"Critical path modified: [{status}] {fpath}")

    manifest_path = WORKSPACE_ROOT / MANIFEST_RELPATH
    manifest_sha256 = sha256_file(manifest_path)
    assert manifest_sha256 == APPROVED_MANIFEST_SHA256, (
        f"Manifest SHA-256 mismatch: {manifest_sha256} != {APPROVED_MANIFEST_SHA256}"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify environment
    assert sys.version.split()[0] == manifest["software_environment"]["python_version"]
    manifest_env = manifest["software_environment"]["complete_environment"]
    installed_env = {d.name: d.version for d in importlib.metadata.distributions()}
    assert manifest_env == installed_env, "Installed environment does not match manifest"

    # Verify all 9 canonical artifact checksums
    approved_checksums = manifest["artifact_checksums"]
    for rel_path, exp_hash in approved_checksums.items():
        actual_hash = sha256_file(WORKSPACE_ROOT / rel_path)
        assert actual_hash == exp_hash, f"Artifact checksum mismatch for {rel_path}"

    # Verify frozen model artifact checksum & metadata
    model_path = WORKSPACE_ROOT / "models" / "final_rf_model.joblib"
    meta_path = WORKSPACE_ROOT / "models" / "final_rf_model.meta.json"
    model_sha256 = sha256_file(model_path)
    assert model_sha256 == APPROVED_MODEL_SHA256, (
        f"Model SHA-256 mismatch: {model_sha256} != {APPROVED_MODEL_SHA256}"
    )
    model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert model_meta["model_artifact_sha256"] == APPROVED_MODEL_SHA256
    print("[PASS] Commit, critical paths, manifest, 9 artifacts, environment, and model SHA-256 verified.")

    # Load frozen AD thresholds directly from approved manifest
    d90 = float(manifest["applicability_domain"]["d90_threshold"])
    d99 = float(manifest["applicability_domain"]["d99_threshold"])
    print(f"[PASS] Loaded frozen AD thresholds from manifest: D90={d90}, D99={d99}")

    # 2. Load Split & Selectively Extract Outer-Test Records (N=1,131)
    split_data = json.loads((WORKSPACE_ROOT / SPLIT_JSON_RELPATH).read_text(encoding="utf-8"))
    train_indices = split_data["train_indices"]
    test_indices = split_data["test_indices"]
    assert len(train_indices) == 4432 and len(test_indices) == 1131
    assert set(train_indices).isdisjoint(set(test_indices))

    std_csv = WORKSPACE_ROOT / STD_CSV_RELPATH
    df_hashes = pd.read_csv(std_csv, usecols=["structure_hash"])
    assert len(df_hashes) == 5568
    primary_mask = ~df_hashes["structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)
    primary_indices = df_hashes[primary_mask].index.to_numpy()
    assert len(primary_indices) == 5563

    train_physical_rows = set(primary_indices[train_indices])
    test_physical_rows = set(primary_indices[test_indices])
    assert len(train_physical_rows) == 4432 and len(test_physical_rows) == 1131
    assert train_physical_rows.isdisjoint(test_physical_rows)

    train_unique_hashes = set(df_hashes.iloc[sorted(train_physical_rows)]["structure_hash"].tolist())
    assert len(train_unique_hashes) == 4423

    # Selective C-engine read of ONLY the 1,131 outer-test rows
    skip_non_test = [i + 1 for i in range(len(df_hashes)) if i not in test_physical_rows]
    assert len(skip_non_test) == 4437  # 4,432 train + 5 excluded

    df_test = pd.read_csv(
        std_csv,
        skiprows=skip_non_test,
        usecols=["molecule_chembl_id", "standardized_smiles", "structure_hash", "calculated_pIC50"],
        dtype={
            "molecule_chembl_id": "string",
            "standardized_smiles": "string",
            "structure_hash": "string",
            "calculated_pIC50": np.float64,
        },
        engine="c",
    )
    assert len(df_test) == 1131
    assert not df_test["calculated_pIC50"].isna().any()

    # Attach record_uid from canonical record-map CSV
    rec_map_df = pd.read_csv(WORKSPACE_ROOT / REC_MAP_CSV_RELPATH)
    primary_rec = (
        rec_map_df[~rec_map_df["standardized_structure_hash"].isin(EXCLUDED_STRUCTURE_HASHES)]
        .copy()
        .reset_index(drop=True)
    )
    assert len(primary_rec) == 5563
    test_rec_map = primary_rec.iloc[sorted(test_indices)].reset_index(drop=True)
    assert test_rec_map["standardized_structure_hash"].tolist() == df_test["structure_hash"].tolist()
    test_uids = test_rec_map["record_uid"].tolist()

    test_hashes = df_test["structure_hash"].tolist()
    test_unique_hashes = set(test_hashes)
    assert len(test_unique_hashes) == 1105
    assert test_unique_hashes.isdisjoint(train_unique_hashes)

    # Extract Bemis-Murcko scaffolds for test compounds
    test_scaffolds = [extract_bemis_murcko_scaffold(s) for s in df_test["standardized_smiles"].tolist()]
    unique_test_scaffolds = set(test_scaffolds)
    assert "" not in unique_test_scaffolds, "Unexpected acyclic scaffold in outer test"
    assert len(unique_test_scaffolds) == 238, f"Expected 238 test scaffolds, got {len(unique_test_scaffolds)}"

    # Structure-aware test sample weights: w_i = 1 / m_{s(i)}
    multiplicities: dict[str, int] = {}
    for sh in test_hashes:
        multiplicities[sh] = multiplicities.get(sh, 0) + 1
    w_test = np.array([1.0 / float(multiplicities[sh]) for sh in test_hashes], dtype=np.float64)
    assert np.isclose(w_test.sum(), 1105.0)
    y_test = np.ascontiguousarray(df_test["calculated_pIC50"].to_numpy(dtype=np.float64))

    print(
        f"[PASS] Loaded {len(df_test)} outer-test records, {len(test_unique_hashes)} unique structures, "
        f"{len(unique_test_scaffolds)} scaffolds, weight_sum={w_test.sum():.1f}."
    )

    # 3. Decode Test Fingerprints & Training Reference Fingerprints (for AD distance)
    fp_csv = WORKSPACE_ROOT / FP_CSV_RELPATH
    test_fp_lookup = decode_fingerprints_for_hashes(fp_csv, test_unique_hashes)
    X_test_u8 = np.empty((len(test_hashes), 2048), dtype=np.uint8, order="C")
    for idx, sh in enumerate(test_hashes):
        X_test_u8[idx, :] = test_fp_lookup[sh]
    X_test_rf = np.ascontiguousarray(X_test_u8.astype(np.float32, order="C"))

    train_unique_ordered = sorted(train_unique_hashes)
    train_fp_lookup = decode_fingerprints_for_hashes(fp_csv, train_unique_hashes)
    X_train_unique_u8 = np.empty((len(train_unique_ordered), 2048), dtype=np.uint8, order="C")
    for idx, sh in enumerate(train_unique_ordered):
        X_train_unique_u8[idx, :] = train_fp_lookup[sh]

    # 4. Load Frozen Model & Predict (NO .fit())
    rf = joblib.load(model_path)
    assert len(rf.estimators_) == 100 and rf.n_features_in_ == 2048
    assert rf.get_params(deep=False) == model_meta["hyperparameters"]

    y_pred = np.asarray(rf.predict(X_test_rf), dtype=np.float64)
    ensemble_disagreement = compute_ensemble_disagreement(rf, X_test_rf)
    residuals = y_test - y_pred
    abs_errors = np.abs(residuals)
    print("[PASS] Generated outer-test predictions and ensemble disagreement indicators.")

    # 5. Overall Weighted & Unweighted Metrics
    test_hashes_arr = np.asarray(test_hashes)
    test_scaffolds_arr = np.asarray(test_scaffolds)
    overall_metrics = compute_weighted_metrics(
        y_true=y_test,
        y_pred=y_pred,
        sample_weight=w_test,
        structure_hashes=test_hashes_arr,
    )

    # 6. 95% Scaffold-Grouped Bootstrap CIs (B=1,000)
    bootstrap_report = compute_scaffold_bootstrap_confidence_intervals(
        y_true=y_test,
        y_pred=y_pred,
        scaffolds=test_scaffolds_arr,
        sample_weight=w_test,
        structure_hashes=test_hashes_arr,
        n_replicates=1000,
        random_state=42,
        min_valid_proportion=0.95,
    )

    # 7. Applicability Domain Classification (frozen D90, D99) & Residual Diagnostics
    ad = ApplicabilityDomain.from_dict({"d90": d90, "d99": d99}, X_train_ref=X_train_unique_u8)
    ad_distances, ad_statuses = ad.classify(X_test_u8)

    diagnostics = compute_residual_diagnostics(
        y_true=y_test,
        y_pred=y_pred,
        sample_weight=w_test,
        ad_distances=ad_distances,
        ad_statuses=ad_statuses,
    )

    # Chemical distance vs absolute error correlation & binned breakdown
    dist_err_spearman = spearmanr(ad_distances, abs_errors)
    dist_err_pearson = pearsonr(ad_distances, abs_errors)

    # 8. Error Analysis Across the 238 Test Scaffolds
    df_scaf = pd.DataFrame({
        "scaffold": test_scaffolds,
        "structure_hash": test_hashes,
        "weight": w_test,
        "y_true": y_test,
        "y_pred": y_pred,
        "residual": residuals,
        "abs_error": abs_errors,
        "ad_distance": ad_distances,
    })
    scaffold_rows = []
    for scaf, grp in df_scaf.groupby("scaffold", sort=True):
        gw = grp["weight"].to_numpy(dtype=np.float64)
        gw_sum = float(np.sum(gw))
        scaffold_rows.append({
            "scaffold": scaf,
            "n_records": int(len(grp)),
            "n_unique_structures": int(grp["structure_hash"].nunique()),
            "total_weight": gw_sum,
            "mae_w": float(np.sum(gw * grp["abs_error"].to_numpy()) / gw_sum),
            "rmse_w": float(np.sqrt(np.sum(gw * (grp["residual"].to_numpy() ** 2)) / gw_sum)),
            "mean_residual_w": float(np.sum(gw * grp["residual"].to_numpy()) / gw_sum),
            "max_abs_error": float(grp["abs_error"].max()),
            "mean_ad_distance": float(np.sum(gw * grp["ad_distance"].to_numpy()) / gw_sum),
        })
    assert len(scaffold_rows) == 238
    df_scaf_summary = pd.DataFrame(scaffold_rows).sort_values("mae_w", ascending=False).reset_index(drop=True)
    scaffold_analysis = {
        "n_test_scaffolds": 238,
        "scaffold_mae_w_distribution": {
            "min": float(df_scaf_summary["mae_w"].min()),
            "q25": float(df_scaf_summary["mae_w"].quantile(0.25)),
            "median": float(df_scaf_summary["mae_w"].median()),
            "mean": float(df_scaf_summary["mae_w"].mean()),
            "q75": float(df_scaf_summary["mae_w"].quantile(0.75)),
            "max": float(df_scaf_summary["mae_w"].max()),
        },
        "top_10_highest_error_scaffolds": df_scaf_summary.head(10).to_dict(orient="records"),
        "top_10_lowest_error_scaffolds": df_scaf_summary.tail(10).sort_values("mae_w").to_dict(orient="records"),
    }

    # 9. Inner Cross-Validation Comparison (Plan 4.3 5-Fold Scaffold CV)
    cv_data = json.loads((WORKSPACE_ROOT / CV_BENCHMARK_RELPATH).read_text(encoding="utf-8"))
    rf_cv = cv_data["main_benchmark"]["models"]["random_forest"]
    cv_mean = rf_cv["mean_val_metrics"]
    cv_std = rf_cv["std_val_metrics"]
    outer_dict = overall_metrics.to_dict()
    comparison_keys = ["mae_w", "rmse_w", "r2_w", "medae_s", "pearson_r_w", "spearman_rho_s"]
    inner_cv_comparison = {
        "regime_note": (
            "Outer-test evaluation (single frozen model on 1,131 held-out records across 238 unseen scaffolds) "
            "and 5-fold inner scaffold CV (mean +/- std across 5 inner validation folds on the 4,432-record "
            "training partition) measure distinct generalization regimes and are not statistically equivalent."
        ),
        "metrics": {
            k: {
                "inner_cv_mean": float(cv_mean[k]),
                "inner_cv_std": float(cv_std[k]),
                "outer_test": float(outer_dict[k]),
                "delta_outer_minus_cv": float(outer_dict[k] - cv_mean[k]),
            }
            for k in comparison_keys
        },
    }

    # 10. Persist Prediction CSV & Comprehensive Evaluation Report (Separate from source data)
    out_dir = WORKSPACE_ROOT / "data" / "predictions" / "egfr"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_csv_path = out_dir / "outer_test_predictions.csv"
    df_preds = pd.DataFrame({
        "record_uid": test_uids,
        "molecule_chembl_id": df_test["molecule_chembl_id"].tolist(),
        "structure_hash": test_hashes,
        "bemis_murcko_scaffold": test_scaffolds,
        "sample_weight": w_test,
        "potency_tier": [assign_potency_tier(v) for v in y_test],
        "experimental_pIC50": y_test,
        "predicted_pIC50": y_pred,
        "residual": residuals,
        "abs_error": abs_errors,
        "ad_distance": ad_distances,
        "ad_status": ad_statuses,
        "ensemble_disagreement": ensemble_disagreement,
    })
    df_preds.to_csv(pred_csv_path, index=False)
    pred_csv_sha256 = sha256_file(pred_csv_path)

    report_path = out_dir / "outer_test_evaluation_report.json"
    report = {
        "report_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": actual_head,
        "model_artifact": "models/final_rf_model.joblib",
        "model_artifact_sha256": model_sha256,
        "manifest_path": MANIFEST_RELPATH,
        "manifest_sha256": manifest_sha256,
        "outer_test_partition": {
            "n_records": int(len(df_test)),
            "n_unique_structures": int(len(test_unique_hashes)),
            "n_scaffolds": int(len(unique_test_scaffolds)),
            "total_sample_weight": float(w_test.sum()),
        },
        "overall_metrics": outer_dict,
        "scaffold_bootstrap_95_ci": bootstrap_report.to_dict(),
        "potency_tier_performance": diagnostics["operational_potency_tiers"],
        "applicability_domain": {
            "frozen_thresholds": {"d90": d90, "d99": d99},
            "coverage_and_error_by_status": diagnostics["applicability_domain"],
            "distance_vs_abs_error_correlation": {
                "spearman_rho": float(dist_err_spearman.statistic),
                "spearman_pvalue": float(dist_err_spearman.pvalue),
                "pearson_r": float(dist_err_pearson.statistic),
                "pearson_pvalue": float(dist_err_pearson.pvalue),
            },
        },
        "scaffold_error_analysis": scaffold_analysis,
        "inner_cv_vs_outer_test_comparison": inner_cv_comparison,
        "predictions_file": {
            "path": "data/predictions/egfr/outer_test_predictions.csv",
            "sha256": pred_csv_sha256,
            "n_rows": int(len(df_preds)),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_sha256 = sha256_file(report_path)

    print(f"[PASS] Predictions written to {pred_csv_path} (SHA-256: {pred_csv_sha256})")
    print(f"[PASS] Evaluation report written to {report_path} (SHA-256: {report_sha256})")
    print(
        f"[SUMMARY] MAE_w={outer_dict['mae_w']:.4f}, RMSE_w={outer_dict['rmse_w']:.4f}, "
        f"R2_w={outer_dict['r2_w']:.4f}, MedAE_s={outer_dict['medae_s']:.4f}, "
        f"Spearman_rho_s={outer_dict['spearman_rho_s']:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sub-Plan 4.4.4 Outer-Test Evaluation Runner")
    parser.add_argument("--expected-commit", required=True, help="Expected Git commit hash")
    args = parser.parse_args()
    execute_outer_test_evaluation(args.expected_commit)
