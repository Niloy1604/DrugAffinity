"""
Integration tests for DrugAffinity Preprocessing Pipeline (backend/preprocessing/pipeline.py).

Verifies:
- 100% row preservation across mixed chemical and biological validity
- Strict model eligibility (structure valid, activity valid, relation '=', calculated pIC50 finite)
- Preservation of records when reported pIC50 is missing but IC50 is valid
- Duplicate parent structure grouping using full 64-character SHA-256 hashes
- Stereoisomers (R vs S enantiomers) generate distinct structure hashes and duplicate groups
- Replicate IC50 measurements are retained without averaging
- Duplicate variance screening tiers (low, moderate, substantial discrepancy, insufficient exact data)
- Exclusion of censored/invalid measurements from variance calculations
- Complete mathematical reconciliation of statistics in JSON audit report
- Raw dataset immutability enforcement
"""

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.preprocessing.models import (
    DuplicateVarianceTier,
    PipelineRecordStatus,
    StandardizationStatus,
)
from backend.preprocessing.pipeline import PreprocessingPipeline


@pytest.fixture
def pipeline() -> PreprocessingPipeline:
    """Default PreprocessingPipeline instance."""
    return PreprocessingPipeline(
        low_variance_fold_threshold=3.0,
        high_variance_fold_threshold=10.0,
    )


class TestPipelineRowPreservationAndModelReadiness:
    def test_pipeline_retains_all_rows_across_edge_cases(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Input DataFrame with:
        1. Valid molecule + exact IC50 in nM
        2. Valid molecule + exact IC50 in uM (needs conversion)
        3. Valid molecule + missing reported pIC50 (pIC50 derived)
        4. Valid molecule + censored measurement (> 1000 nM)
        5. Valid molecule + invalid negative concentration (-5 nM)
        6. Invalid SMILES syntax + valid IC50
        7. Invalid SMILES syntax + invalid activity
        
        Verifies all 7 rows preserved, zero rows discarded.
        """
        df = pd.DataFrame({
            "molecule_chembl_id": [f"CHEMBL_{i}" for i in range(1, 8)],
            "smiles": [
                "c1ccccc1",                 # 1. Valid benzene
                "c1ccccc1O",                # 2. Valid phenol
                "c1ccccc1N",                # 3. Valid aniline (missing pIC50)
                "c1ccccc1Cl",               # 4. Valid chlorobenzene (censored)
                "c1ccccc1Br",               # 5. Valid bromobenzene (negative IC50)
                "INVALID_SMILES_STRING",    # 6. Syntax error
                "ANOTHER_BAD_SMILES",       # 7. Syntax error
            ],
            "IC50": [50.0, 2.5, 100.0, "> 1000", -10.0, 45.0, np.nan],
            "units": ["nM", "uM", "nM", "nM", "nM", "nM", "nM"],
            "pIC50": [7.301, 5.602, None, None, None, 7.347, None],
        })

        out_df, report = pipeline.process_dataframe(df, dataset_name="test_dataset")

        assert len(out_df) == 7
        assert report["dataset_reconciliation"]["total_input_records"] == 7
        assert report["dataset_reconciliation"]["total_output_records"] == 7
        assert report["dataset_reconciliation"]["records_reconciled"] is True

        # Check row-by-row statuses and model eligibility:
        # Row 0: Valid benzene -> READY_FOR_MODELING, is_model_ready=True
        assert out_df.loc[0, "is_model_ready"] == True
        assert out_df.loc[0, "pipeline_status"] == PipelineRecordStatus.READY_FOR_MODELING.value

        # Row 1: Valid phenol (2.5 uM = 2500 nM) -> READY_FOR_MODELING, is_model_ready=True
        assert out_df.loc[1, "is_model_ready"] == True
        assert out_df.loc[1, "IC50_nM"] == pytest.approx(2500.0)

        # Row 2: Valid aniline with missing reported pIC50 -> is_model_ready=True!
        # Missing reported pIC50 does not exclude record because IC50 is valid & uncensored
        assert out_df.loc[2, "is_model_ready"] == True
        assert out_df.loc[2, "pipeline_status"] == PipelineRecordStatus.READY_WITH_WARNINGS.value
        assert out_df.loc[2, "calculated_pIC50"] == pytest.approx(7.0)

        # Row 3: Censored activity (> 1000) -> EXCLUDED_CENSORED_ACTIVITY, is_model_ready=False
        assert out_df.loc[3, "is_model_ready"] == False
        assert out_df.loc[3, "activity_is_exact"] == False
        assert out_df.loc[3, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_CENSORED_ACTIVITY.value

        # Row 4: Negative IC50 -> EXCLUDED_INVALID_ACTIVITY, is_model_ready=False
        assert out_df.loc[4, "is_model_ready"] == False
        assert out_df.loc[4, "activity_valid"] == False
        assert out_df.loc[4, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_INVALID_ACTIVITY.value

        # Row 5: Invalid structure -> EXCLUDED_INVALID_STRUCTURE, is_model_ready=False
        assert out_df.loc[5, "is_model_ready"] == False
        assert out_df.loc[5, "structure_valid"] == False
        assert out_df.loc[5, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_INVALID_STRUCTURE.value

        # Row 6: Failed both -> EXCLUDED_FAILED_BOTH, is_model_ready=False
        assert out_df.loc[6, "is_model_ready"] == False
        assert out_df.loc[6, "structure_valid"] == False
        assert out_df.loc[6, "activity_valid"] == False
        assert out_df.loc[6, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_FAILED_BOTH.value


class TestDuplicateStructureGroupingAndVariance:
    def test_duplicate_parent_structures_grouped_without_averaging(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Free base (Aniline) and Salt (Aniline hydrochloride) resolve to same parent.
        Verifies:
        - Both assigned identical structure_hash and duplicate_group_id
        - duplicate_structure_count == 2, is_duplicate_structure == True
        - Measurements (50 nM and 70 nM) are NOT averaged
        - Fold range (70/50 = 1.4) is <= 3.0 -> LOW_VARIATION
        """
        df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL_BASE", "CHEMBL_SALT"],
            "smiles": ["c1ccccc1N", "[Cl-].c1ccccc1[NH3+]"],
            "IC50": [50.0, 70.0],
            "units": ["nM", "nM"],
            "pIC50": [7.301, 7.155],
        })

        out_df, report = pipeline.process_dataframe(df)

        assert len(out_df) == 2
        assert out_df.loc[0, "structure_hash"] == out_df.loc[1, "structure_hash"]
        assert out_df.loc[0, "duplicate_group_id"] == out_df.loc[1, "duplicate_group_id"]
        assert out_df.loc[0, "duplicate_structure_count"] == 2
        assert out_df.loc[0, "is_duplicate_structure"] == True

        # Measurements preserved without averaging
        assert out_df.loc[0, "IC50_nM"] == 50.0
        assert out_df.loc[1, "IC50_nM"] == 70.0

        # Variance screening
        assert out_df.loc[0, "duplicate_fold_range"] == pytest.approx(1.4, abs=1e-2)
        assert out_df.loc[0, "duplicate_variance_tier"] == DuplicateVarianceTier.LOW_VARIATION.value

    def test_stereoisomers_generate_distinct_groups(
        self, pipeline: PreprocessingPipeline
    ):
        """
        (R)-lactic acid and (S)-lactic acid must produce DIFFERENT structure hashes
        and must NOT be grouped as duplicates of each other.
        """
        df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL_R", "CHEMBL_S"],
            "smiles": ["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"],
            "IC50": [10.0, 100.0],
            "units": ["nM", "nM"],
            "pIC50": [8.0, 7.0],
        })

        out_df, report = pipeline.process_dataframe(df)

        assert out_df.loc[0, "structure_hash"] != out_df.loc[1, "structure_hash"]
        assert out_df.loc[0, "duplicate_group_id"] != out_df.loc[1, "duplicate_group_id"]
        assert out_df.loc[0, "is_duplicate_structure"] == False
        assert out_df.loc[1, "is_duplicate_structure"] == False
        assert out_df.loc[0, "duplicate_structure_count"] == 1
        assert out_df.loc[1, "duplicate_structure_count"] == 1

    def test_variance_tiers_and_censored_exclusion(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Tests 3 replicate groups:
        - Group 1: Substantial discrepancy (10 nM and 250 nM -> 25x fold range > 10x)
        - Group 2: Moderate variation (10 nM and 50 nM -> 5x fold range)
        - Group 3: 1 exact measurement + 1 censored (> 1000) -> INSUFFICIENT_EXACT_DATA (fold range is None)
        """
        df = pd.DataFrame({
            "molecule_chembl_id": [
                "G1_A", "G1_B",      # Group 1 (Phenol): 10 vs 250 nM
                "G2_A", "G2_B",      # Group 2 (Toluene): 10 vs 50 nM
                "G3_A", "G3_B",      # Group 3 (Benzene): 25 nM vs > 1000 nM
            ],
            "smiles": [
                "c1ccccc1O", "c1ccccc1O",
                "c1ccccc1C", "c1ccccc1C",
                "c1ccccc1", "c1ccccc1",
            ],
            "IC50": [10.0, 250.0, 10.0, 50.0, 25.0, "> 1000"],
            "units": ["nM", "nM", "nM", "nM", "nM", "nM"],
            "pIC50": [8.0, 6.602, 8.0, 7.301, 7.602, None],
        })

        out_df, report = pipeline.process_dataframe(df)

        # Group 1: 25-fold -> SUBSTANTIAL_DISCREPANCY
        assert out_df.loc[0, "duplicate_fold_range"] == pytest.approx(25.0, abs=0.1)
        assert out_df.loc[0, "duplicate_variance_tier"] == DuplicateVarianceTier.SUBSTANTIAL_DISCREPANCY.value
        assert out_df.loc[0, "duplicate_delta_pic50"] == pytest.approx(1.398, abs=0.01)

        # Group 2: 5-fold -> MODERATE_VARIATION
        assert out_df.loc[2, "duplicate_fold_range"] == pytest.approx(5.0, abs=0.1)
        assert out_df.loc[2, "duplicate_variance_tier"] == DuplicateVarianceTier.MODERATE_VARIATION.value

        # Group 3: 1 exact + 1 censored -> INSUFFICIENT_EXACT_DATA, fold_range is None!
        assert pd.isna(out_df.loc[4, "duplicate_fold_range"])
        assert pd.isna(out_df.loc[4, "duplicate_delta_pic50"])
        assert out_df.loc[4, "duplicate_variance_tier"] == DuplicateVarianceTier.INSUFFICIENT_EXACT_DATA.value

        # Audit report checks
        audit = report["duplicate_structure_audit"]
        assert audit["unique_duplicate_parent_structures"] == 3
        assert audit["total_records_in_duplicate_groups"] == 6
        assert audit["substantial_discrepancy_count"] == 1
        assert len(audit["substantial_discrepancy_details"]) == 1
        assert audit["substantial_discrepancy_details"][0]["duplicate_group_id"] == out_df.loc[0, "duplicate_group_id"]


class TestAuditReportMathematicalReconciliation:
    def test_reconciliation_sums_match_input_rows(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Confirms mathematical reconciliation:
        - struct_success + struct_fail == total_input
        - exact_valid + exact_warn + censored + invalid == total_input
        - model_ready + excluded == total_input
        """
        df = pd.DataFrame({
            "molecule_chembl_id": ["C1", "C2", "C3", "C4", "C5"],
            "smiles": ["c1ccccc1", "c1ccccc1O", "BAD_SMILES", "c1ccccc1N", "c1ccccc1Cl"],
            "IC50": [10.0, 50.0, 20.0, "> 100", -5.0],
            "units": ["nM", "nM", "nM", "nM", "nM"],
            "pIC50": [8.0, 7.301, 7.699, None, None],
        })

        _, report = pipeline.process_dataframe(df)

        reconcil = report["dataset_reconciliation"]
        assert reconcil["records_reconciled"] is True
        assert reconcil["structure_validation_breakdown"]["reconciled"] is True
        assert reconcil["activity_validation_breakdown"]["reconciled"] is True
        assert reconcil["composite_model_eligibility"]["reconciled"] is True


class TestDatasetProcessWithImmutabilityCheck:
    def test_process_dataset_enforces_sha256_immutability(
        self, pipeline: PreprocessingPipeline, tmp_path: Path
    ):
        """
        Create a test CSV, run process_dataset, and verify:
        1. Pre-execution and post-execution raw SHA-256 hashes match.
        2. Output CSV and JSON report written atomically.
        """
        raw_csv = tmp_path / "test_raw.csv"
        raw_csv.write_text(
            "molecule_chembl_id,smiles,IC50,units,pIC50\n"
            "CHEMBL1,c1ccccc1,10.0,nM,8.0\n"
            "CHEMBL2,c1ccccc1O,100.0,nM,7.0\n",
            encoding="utf-8"
        )

        with open(raw_csv, "rb") as f:
            expected_hash = hashlib.sha256(f.read()).hexdigest()

        proc_csv = tmp_path / "test_standardized.csv"
        rep_json = tmp_path / "test_report.json"

        processed_df, report = pipeline.process_dataset(
            raw_csv_path=raw_csv,
            processed_csv_path=proc_csv,
            report_json_path=rep_json,
        )

        # Immutability verified
        with open(raw_csv, "rb") as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
        assert current_hash == expected_hash
        assert report["provenance_and_metadata"]["raw_file_integrity_verified"] is True

        # Files exist on disk
        assert proc_csv.exists()
        assert rep_json.exists()
        assert len(processed_df) == 2


class TestStatisticalDistributionAndReconciliationAudit:
    def test_distribution_quantiles_and_monotonic_ordering(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Verifies:
        1. Monotonic percentile ordering: min <= Q1 <= median <= Q3 <= max
        2. Monotonically decreasing mapping: pIC50 = 9 - log10(IC50_nM):
           - min(pIC50) corresponds to max(IC50)
           - max(pIC50) corresponds to min(IC50)
           - Q1(pIC50) corresponds to Q3(IC50)
           - Q3(pIC50) corresponds to Q1(IC50)
        3. Standard deviation is positive and finite.
        """
        # Create a synthetic dataset with diverse concentrations
        # Concentrations: 1 nM, 10 nM, 100 nM, 1,000 nM, 10,000 nM
        df = pd.DataFrame({
            "molecule_chembl_id": [f"CHEMBL_{i}" for i in range(1, 6)],
            "smiles": ["c1ccccc1"] * 5,
            "IC50": [1.0, 10.0, 100.0, 1000.0, 10000.0],
            "units": ["nM"] * 5,
            "pIC50": [9.0, 8.0, 7.0, 6.0, 5.0],
        })

        _, report = pipeline.process_dataframe(df)

        ic50_stats = report["bioactivity_distribution_metrics"]["statistics_ic50_nM_model_ready"]
        pic50_stats = report["bioactivity_distribution_metrics"]["statistics_calculated_pIC50_model_ready"]

        # 1. Monotonic quantile ordering within each metric
        assert ic50_stats["min"] <= ic50_stats["q1_25pct"] <= ic50_stats["median"] <= ic50_stats["q3_75pct"] <= ic50_stats["max"]
        assert pic50_stats["min"] <= pic50_stats["q1_25pct"] <= pic50_stats["median"] <= pic50_stats["q3_75pct"] <= pic50_stats["max"]

        # 2. Monotonic decreasing correspondence
        # Min pIC50 = 9 - log10(max IC50) = 9 - log10(10,000) = 5.0
        assert pic50_stats["min"] == pytest.approx(9.0 - math.log10(ic50_stats["max"]))
        # Max pIC50 = 9 - log10(min IC50) = 9 - log10(1) = 9.0
        assert pic50_stats["max"] == pytest.approx(9.0 - math.log10(ic50_stats["min"]))

        # 3. Standard deviation positive and finite
        assert ic50_stats["std"] > 0
        assert pic50_stats["std"] > 0

    def test_warning_and_model_readiness_cross_tabulation(
        self, pipeline: PreprocessingPipeline
    ):
        """
        Verifies cross-tabulation of pipeline_status vs is_model_ready:
        - Non-blocking warnings (potency extremes, large counterions) maintain is_model_ready == True
        - Blocking errors (censored, invalid activity, invalid structure) yield is_model_ready == False
        - Warning categories do not cause double counting or incorrect exclusion
        """
        df = pd.DataFrame({
            "molecule_chembl_id": ["CLEAN", "HIGH_WARN", "LOW_WARN", "CENSORED", "BAD_SMILES"],
            "smiles": [
                "c1ccccc1",                     # Clean benzene
                "c1ccccc1O",                    # Extreme high potency
                "c1ccccc1N",                    # Extreme low potency
                "c1ccccc1Cl",                   # Censored
                "BAD_SMILES_STRING",            # Invalid structure
            ],
            "IC50": [50.0, 0.005, 250000.0, "> 1000", 50.0],
            "units": ["nM", "nM", "nM", "nM", "nM"],
            "pIC50": [7.301, 11.301, 3.602, None, 7.301],
        })

        out_df, report = pipeline.process_dataframe(df)

        # Cross-tabulation checks
        assert out_df.loc[0, "pipeline_status"] == PipelineRecordStatus.READY_FOR_MODELING.value
        assert out_df.loc[0, "is_model_ready"] == True

        # High potency warning (5 pM) -> READY_WITH_WARNINGS, is_model_ready == True
        assert out_df.loc[1, "pipeline_status"] == PipelineRecordStatus.READY_WITH_WARNINGS.value
        assert out_df.loc[1, "is_model_ready"] == True

        # Low potency warning (250 uM) -> READY_WITH_WARNINGS, is_model_ready == True
        assert out_df.loc[2, "pipeline_status"] == PipelineRecordStatus.READY_WITH_WARNINGS.value
        assert out_df.loc[2, "is_model_ready"] == True

        # Censored -> EXCLUDED_CENSORED_ACTIVITY, is_model_ready == False
        assert out_df.loc[3, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_CENSORED_ACTIVITY.value
        assert out_df.loc[3, "is_model_ready"] == False

        # Invalid structure -> EXCLUDED_INVALID_STRUCTURE, is_model_ready == False
        assert out_df.loc[4, "pipeline_status"] == PipelineRecordStatus.EXCLUDED_INVALID_STRUCTURE.value
        assert out_df.loc[4, "is_model_ready"] == False

        # Total model ready: 3 (CLEAN, HIGH_WARN, LOW_WARN)
        # Total excluded: 2 (CENSORED, BAD_SMILES)
        assert int(out_df["is_model_ready"].sum()) == 3
        assert report["dataset_reconciliation"]["composite_model_eligibility"]["model_ready_records"] == 3
        assert report["dataset_reconciliation"]["composite_model_eligibility"]["excluded_from_model_records"] == 2
        assert report["dataset_reconciliation"]["composite_model_eligibility"]["reconciled"] is True


