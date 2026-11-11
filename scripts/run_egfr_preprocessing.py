"""
Execution script for Task 3: Full EGFR Dataset Preprocessing & Duplicate Structure Audit.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from backend.preprocessing.pipeline import PreprocessingPipeline


def main():
    raw_path = Path("data/raw/egfr/EGFR_compounds.csv")
    proc_csv_path = Path("data/processed/egfr/EGFR_compounds_standardized.csv")
    rep_json_path = Path("data/processed/egfr/EGFR_preprocessing_report.json")

    baseline_hash = "58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016"

    # Pre-execution checksum
    with open(raw_path, "rb") as f:
        pre_hash = hashlib.sha256(f.read()).hexdigest()

    assert pre_hash == baseline_hash, f"Pre-execution hash mismatch: {pre_hash} != {baseline_hash}"
    print(f"Pre-execution SHA-256 verified: {pre_hash}")

    pipeline = PreprocessingPipeline(
        low_variance_fold_threshold=3.0,
        high_variance_fold_threshold=10.0,
    )

    start_time = time.time()
    print("Beginning PreprocessingPipeline.process_dataset()...")
    processed_df, report = pipeline.process_dataset(
        raw_csv_path=raw_path,
        processed_csv_path=proc_csv_path,
        report_json_path=rep_json_path,
        dataset_name="EGFR_compounds",
        target_name="EGFR",
    )
    elapsed = time.time() - start_time
    print(f"Preprocessing completed in {elapsed:.2f} seconds.")

    # Post-execution checksum
    with open(raw_path, "rb") as f:
        post_hash = hashlib.sha256(f.read()).hexdigest()

    assert post_hash == baseline_hash, f"Post-execution hash mismatch: {post_hash} != {baseline_hash}"
    print(f"Post-execution SHA-256 verified: {post_hash} (Raw file unchanged!)")

    # Output file checks
    assert proc_csv_path.exists(), f"Output CSV missing: {proc_csv_path}"
    assert rep_json_path.exists(), f"Output JSON report missing: {rep_json_path}"

    csv_size_kb = proc_csv_path.stat().st_size / 1024
    json_size_kb = rep_json_path.stat().st_size / 1024
    print(f"Output CSV size: {csv_size_kb:.2f} KB ({proc_csv_path})")
    print(f"Output JSON size: {json_size_kb:.2f} KB ({rep_json_path})")

    # Reconciliation checks
    total_in = report["dataset_reconciliation"]["total_input_records"]
    total_out = report["dataset_reconciliation"]["total_output_records"]
    struct_valid = report["dataset_reconciliation"]["structure_validation_breakdown"]["successfully_standardized_structures"]
    struct_fail = report["dataset_reconciliation"]["structure_validation_breakdown"]["failed_structures"]
    model_ready = report["dataset_reconciliation"]["composite_model_eligibility"]["model_ready_records"]
    excluded = report["dataset_reconciliation"]["composite_model_eligibility"]["excluded_from_model_records"]

    print("\n=== RECONCILIATION SUMMARY ===")
    print(f"Total Input Records:  {total_in}")
    print(f"Total Output Records: {total_out}")
    print(f"Reconciled:           {total_in == total_out}")
    print(f"Structure Valid:      {struct_valid}")
    print(f"Structure Failed:     {struct_fail}")
    print(f"Structure Sum Match:  {struct_valid + struct_fail == total_out}")
    print(f"Model-Ready Records:  {model_ready}")
    print(f"Excluded Records:     {excluded}")
    print(f"Model Sum Match:      {model_ready + excluded == total_out}")
    print("Pipeline Statuses:   ", report["dataset_reconciliation"]["pipeline_status_distribution"])
    print("Stereochemistry:     ", report["stereochemistry_audit"])
    print("Duplicate Summary:   ", {
        k: v for k, v in report["duplicate_structure_audit"].items()
        if k != "substantial_discrepancy_details"
    })
    print("pIC50 Stats:         ", report["bioactivity_distribution_metrics"]["statistics_calculated_pIC50_model_ready"])
    print("IC50 (nM) Stats:     ", report["bioactivity_distribution_metrics"]["statistics_ic50_nM_model_ready"])


if __name__ == "__main__":
    main()
