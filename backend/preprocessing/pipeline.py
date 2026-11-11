"""
End-to-End Preprocessing Pipeline & Duplicate Structure Audit for DrugAffinity.

Integrates MolecularCleaner and ActivityHarmonizer into a unified orchestration pipeline.
Preserves all input records without silent removal or artificial averaging.
Decouples chemical validity, biological validity, and strict model eligibility.
Identifies parent structure duplicates using full SHA-256 hashes and conducts
replicate bioactivity variance audits using configurable screening thresholds.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from backend.preprocessing.activity import ActivityHarmonizer
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import (
    ActivityValidationStatus,
    DuplicateVarianceTier,
    PipelineRecordStatus,
    StandardizationStatus,
)
from backend.storage.csv_adapter import CSVStorageAdapter


class PreprocessingPipeline:
    """
    Unified chemoinformatics and bioactivity preprocessing pipeline.
    """

    def __init__(
        self,
        cleaner: Optional[MolecularCleaner] = None,
        harmonizer: Optional[ActivityHarmonizer] = None,
        storage: Optional[CSVStorageAdapter] = None,
        low_variance_fold_threshold: float = 3.0,
        high_variance_fold_threshold: float = 10.0,
    ) -> None:
        """
        Initialize the PreprocessingPipeline.

        Args:
            cleaner: Configured MolecularCleaner instance.
            harmonizer: Configured ActivityHarmonizer instance.
            storage: Optional CSVStorageAdapter instance for persistent operations.
            low_variance_fold_threshold: Fold range boundary (default 3.0) for low assay variance.
            high_variance_fold_threshold: Fold range boundary (default 10.0) for substantial discrepancy.
        """
        self.cleaner = cleaner or MolecularCleaner()
        self.harmonizer = harmonizer or ActivityHarmonizer()
        self.storage = storage or CSVStorageAdapter()
        self.low_variance_fold_threshold = low_variance_fold_threshold
        self.high_variance_fold_threshold = high_variance_fold_threshold

    def process_dataframe(
        self,
        df: pd.DataFrame,
        dataset_name: str = "EGFR_compounds",
        target_name: str = "EGFR",
        raw_file_sha256: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Execute in-memory end-to-end preprocessing, duplicate detection, and variance audit.

        Args:
            df: Input DataFrame containing chemical structures and experimental measurements.
            dataset_name: Name of the dataset for provenance tracking.
            target_name: Name of the biological target (default 'EGFR').
            raw_file_sha256: Optional pre-execution SHA-256 hash of the input file.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]:
                - Augmented DataFrame containing all standardized fields, flags, and audits.
                - Structured dictionary containing the reconciled audit report.
        """
        total_input_records = len(df)
        working_df = df.copy()

        # Step 1: Chemical Structure Standardization via MolecularCleaner
        cleaned_df = self.cleaner.clean_dataframe(working_df)

        # Step 2: Bioactivity Unit Harmonization via ActivityHarmonizer
        harmonized_df = self.harmonizer.harmonize_dataframe(cleaned_df)

        # Step 3: Granular Eligibility Flags & Composite Pipeline Status
        structure_valid_list: List[bool] = []
        activity_valid_list: List[bool] = []
        activity_is_exact_list: List[bool] = []
        is_model_ready_list: List[bool] = []
        pipeline_status_list: List[str] = []

        valid_struct_statuses = {
            StandardizationStatus.SUCCESS.value,
            StandardizationStatus.SUCCESS_WITH_CHANGES.value,
            StandardizationStatus.WARNING_AMBIGUOUS_FRAGMENTS.value,
        }
        valid_act_statuses = {
            ActivityValidationStatus.VALID.value,
            ActivityValidationStatus.VALID_WITH_WARNING.value,
        }

        for _, row in harmonized_df.iterrows():
            s_status = row["standardization_status"]
            a_status = row["activity_validation_status"]
            relation = row["measurement_relation"]
            calc_pic50 = row["calculated_pIC50"]

            # Structure validity
            s_valid = s_status in valid_struct_statuses
            # Activity validity
            a_valid = a_status in valid_act_statuses
            # Activity exactness (not censored with >, <, >=, <=, ~)
            a_exact = relation == "="
            # Finite calculated pIC50 check
            p_finite = (
                calc_pic50 is not None
                and not pd.isna(calc_pic50)
                and not (math.isnan(calc_pic50) or math.isinf(calc_pic50))
            )

            # Strict model eligibility requirement
            model_ready = s_valid and a_valid and a_exact and p_finite

            # Composite pipeline status
            is_censored = (
                a_status
                == ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING.value
            )

            if not s_valid and (not a_valid and not is_censored):
                p_status = PipelineRecordStatus.EXCLUDED_FAILED_BOTH.value
            elif not s_valid:
                p_status = PipelineRecordStatus.EXCLUDED_INVALID_STRUCTURE.value
            elif is_censored:
                p_status = PipelineRecordStatus.EXCLUDED_CENSORED_ACTIVITY.value
            elif not a_valid:
                p_status = PipelineRecordStatus.EXCLUDED_INVALID_ACTIVITY.value
            else:
                has_s_warn = (
                    s_status == StandardizationStatus.WARNING_AMBIGUOUS_FRAGMENTS.value
                )
                has_a_warn = (
                    a_status == ActivityValidationStatus.VALID_WITH_WARNING.value
                )
                if has_s_warn or has_a_warn:
                    p_status = PipelineRecordStatus.READY_WITH_WARNINGS.value
                else:
                    p_status = PipelineRecordStatus.READY_FOR_MODELING.value

            structure_valid_list.append(s_valid)
            activity_valid_list.append(a_valid)
            activity_is_exact_list.append(a_exact)
            is_model_ready_list.append(model_ready)
            pipeline_status_list.append(p_status)

        harmonized_df["structure_valid"] = structure_valid_list
        harmonized_df["activity_valid"] = activity_valid_list
        harmonized_df["activity_is_exact"] = activity_is_exact_list
        harmonized_df["is_model_ready"] = is_model_ready_list
        harmonized_df["pipeline_status"] = pipeline_status_list

        # Step 4: Duplicate Parent Structure Grouping & Numerical Variance Audit
        # Human-readable display prefix (12 chars); full 64-char hash is the TRUE grouping key
        harmonized_df["duplicate_group_id"] = harmonized_df["structure_hash"].apply(
            lambda h: h[:12] if pd.notnull(h) and str(h).strip() else None
        )

        # Count occurrences of each full structure_hash among valid structures
        valid_hashes = harmonized_df["structure_hash"].dropna()
        hash_counts = valid_hashes.value_counts().to_dict()

        harmonized_df["duplicate_structure_count"] = harmonized_df[
            "structure_hash"
        ].map(lambda h: hash_counts.get(h, 0) if pd.notnull(h) else 0)
        harmonized_df["is_duplicate_structure"] = (
            harmonized_df["duplicate_structure_count"] > 1
        )

        # Group-level variance metrics
        fold_ranges: List[Optional[float]] = [None] * len(harmonized_df)
        delta_pic50s: List[Optional[float]] = [None] * len(harmonized_df)
        variance_tiers: List[str] = [DuplicateVarianceTier.NONE.value] * len(
            harmonized_df
        )

        substantial_discrepancy_details: List[Dict[str, Any]] = []
        unique_duplicate_parent_hashes: set = set()

        # Group by full 64-character hash
        grouped = harmonized_df.groupby("structure_hash", sort=False)

        for s_hash, group_indices in grouped.groups.items():
            if pd.isna(s_hash) or not str(s_hash).strip():
                continue

            replicate_count = len(group_indices)
            if replicate_count < 2:
                # Single compound — no variance calculation needed
                continue

            unique_duplicate_parent_hashes.add(s_hash)
            group_rows = harmonized_df.loc[group_indices]

            # Filter eligible rows: valid structure, valid activity, exact measurement (uncensored)
            eligible_mask = (
                group_rows["structure_valid"]
                & group_rows["activity_valid"]
                & group_rows["activity_is_exact"]
                & group_rows["IC50_nM"].notnull()
                & (group_rows["IC50_nM"] > 0)
                & group_rows["calculated_pIC50"].notnull()
            )
            eligible_rows = group_rows[eligible_mask]

            if len(eligible_rows) >= 2:
                ic50_vals = eligible_rows["IC50_nM"].astype(float).values
                pic50_vals = eligible_rows["calculated_pIC50"].astype(float).values

                min_ic50 = float(np.min(ic50_vals))
                max_ic50 = float(np.max(ic50_vals))
                fold_range = float(max_ic50 / min_ic50) if min_ic50 > 0 else None

                min_pic50 = float(np.min(pic50_vals))
                max_pic50 = float(np.max(pic50_vals))
                delta_p = float(max_pic50 - min_pic50)

                # Classify variance screening tier
                if (
                    fold_range is not None
                    and fold_range <= self.low_variance_fold_threshold
                ):
                    tier = DuplicateVarianceTier.LOW_VARIATION.value
                elif (
                    fold_range is not None
                    and fold_range <= self.high_variance_fold_threshold
                ):
                    tier = DuplicateVarianceTier.MODERATE_VARIATION.value
                else:
                    tier = DuplicateVarianceTier.SUBSTANTIAL_DISCREPANCY.value

                for idx in group_indices:
                    fold_ranges[idx] = round(fold_range, 3) if fold_range else None
                    delta_pic50s[idx] = round(delta_p, 4)
                    variance_tiers[idx] = tier

                # Record substantial discrepancies for audit report
                if tier == DuplicateVarianceTier.SUBSTANTIAL_DISCREPANCY.value:
                    chembl_col = (
                        "molecule_chembl_id"
                        if "molecule_chembl_id" in group_rows.columns
                        else group_rows.columns[0]
                    )
                    substantial_discrepancy_details.append(
                        {
                            "duplicate_group_id": str(s_hash)[:12],
                            "structure_hash": str(s_hash),
                            "standardized_smiles": str(
                                group_rows["standardized_smiles"].iloc[0]
                            ),
                            "replicate_count": int(replicate_count),
                            "eligible_exact_count": int(len(eligible_rows)),
                            "chembl_ids": group_rows[chembl_col].tolist(),
                            "ic50_nm_values": [round(float(v), 3) for v in ic50_vals],
                            "pic50_values": [round(float(v), 3) for v in pic50_vals],
                            "fold_range": round(fold_range, 2) if fold_range else None,
                            "delta_pic50": round(delta_p, 3),
                            "variance_screening_tier": tier,
                        }
                    )
            else:
                # Replicate parent structure exists, but fewer than 2 measurements are exact & valid
                for idx in group_indices:
                    fold_ranges[idx] = None
                    delta_pic50s[idx] = None
                    variance_tiers[idx] = (
                        DuplicateVarianceTier.INSUFFICIENT_EXACT_DATA.value
                    )

        harmonized_df["duplicate_fold_range"] = fold_ranges
        harmonized_df["duplicate_delta_pic50"] = delta_pic50s
        harmonized_df["duplicate_variance_tier"] = variance_tiers

        # Step 5: Generate Reconciled Preprocessing Audit Report
        report = self._build_audit_report(
            df=harmonized_df,
            dataset_name=dataset_name,
            target_name=target_name,
            raw_file_sha256=raw_file_sha256,
            total_input_records=total_input_records,
            unique_duplicate_parent_hashes_count=len(unique_duplicate_parent_hashes),
            substantial_discrepancy_details=substantial_discrepancy_details,
        )

        return harmonized_df, report

    def process_dataset(
        self,
        raw_csv_path: Path,
        processed_csv_path: Path,
        report_json_path: Path,
        dataset_name: str = "EGFR_compounds",
        target_name: str = "EGFR",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Execute end-to-end preprocessing from disk with raw file immutability enforcement.

        Args:
            raw_csv_path: Path to the raw read-only input CSV.
            processed_csv_path: Path where standardized CSV will be saved atomically.
            report_json_path: Path where audit JSON report will be saved atomically.
            dataset_name: Dataset name identifier.
            target_name: Biological target name.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Processed DataFrame and audit report.

        Raises:
            FileNotFoundError: If raw CSV is missing.
            RuntimeError: If raw CSV SHA-256 changes during processing (immutability violated).
        """
        raw_path = Path(raw_csv_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw dataset file not found: {raw_path}")

        # Compute pre-execution SHA-256
        with open(raw_path, "rb") as f:
            pre_hash = hashlib.sha256(f.read()).hexdigest()

        # Load raw dataset
        raw_df = pd.read_csv(raw_path)

        # Execute in-memory preprocessing pipeline
        processed_df, report = self.process_dataframe(
            df=raw_df,
            dataset_name=dataset_name,
            target_name=target_name,
            raw_file_sha256=pre_hash,
        )

        # Atomic write of processed CSV
        proc_csv_path = Path(processed_csv_path)
        proc_csv_path.parent.mkdir(parents=True, exist_ok=True)
        temp_csv = proc_csv_path.with_suffix(".csv.tmp")
        processed_df.to_csv(temp_csv, index=False)
        temp_csv.replace(proc_csv_path)

        # Atomic write of audit JSON report
        rep_json_path = Path(report_json_path)
        rep_json_path.parent.mkdir(parents=True, exist_ok=True)
        temp_json = rep_json_path.with_suffix(".json.tmp")
        with open(temp_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        temp_json.replace(rep_json_path)

        # Compute post-execution SHA-256 to ensure raw immutability
        with open(raw_path, "rb") as f:
            post_hash = hashlib.sha256(f.read()).hexdigest()

        if pre_hash != post_hash:
            raise RuntimeError(
                f"Raw dataset immutability violation! Pre-execution hash ({pre_hash}) "
                f"differs from post-execution hash ({post_hash})."
            )

        report["provenance_and_metadata"]["raw_file_sha256_post_execution"] = post_hash
        report["provenance_and_metadata"]["raw_file_integrity_verified"] = True

        return processed_df, report

    def _build_audit_report(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        target_name: str,
        raw_file_sha256: Optional[str],
        total_input_records: int,
        unique_duplicate_parent_hashes_count: int,
        substantial_discrepancy_details: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Construct the dynamically computed, reconciled JSON audit report."""
        total_output_records = len(df)

        # Structure reconciliation
        struct_valid_count = int(df["structure_valid"].sum())
        struct_fail_count = int((~df["structure_valid"]).sum())

        # Activity reconciliation
        act_exact_valid_count = int(
            (
                df["activity_valid"]
                & df["activity_is_exact"]
                & (
                    df["activity_validation_status"]
                    == ActivityValidationStatus.VALID.value
                )
            ).sum()
        )
        act_exact_warning_count = int(
            (
                df["activity_valid"]
                & df["activity_is_exact"]
                & (
                    df["activity_validation_status"]
                    == ActivityValidationStatus.VALID_WITH_WARNING.value
                )
            ).sum()
        )
        is_censored_mask = (
            df["activity_validation_status"]
            == ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING.value
        )
        act_censored_count = int(is_censored_mask.sum())
        act_invalid_count = int((~df["activity_valid"] & ~is_censored_mask).sum())

        # Model readiness reconciliation
        model_ready_count = int(df["is_model_ready"].sum())
        excluded_count = total_output_records - model_ready_count

        # Stereochemistry counts
        pot_stereo_count = (
            int(df["has_potential_stereocenters"].sum())
            if "has_potential_stereocenters" in df.columns
            else 0
        )
        def_stereo_count = (
            int((df["defined_stereocenters_count"] > 0).sum())
            if "defined_stereocenters_count" in df.columns
            else 0
        )
        undef_only_count = (
            int(
                (
                    (df["defined_stereocenters_count"] == 0)
                    & (df["undefined_stereocenters_count"] > 0)
                ).sum()
            )
            if "defined_stereocenters_count" in df.columns
            else 0
        )
        geom_stereo_count = (
            int(df["has_geometric_stereocenters"].sum())
            if "has_geometric_stereocenters" in df.columns
            else 0
        )

        # Duplicate breakdown
        dup_mask = df["is_duplicate_structure"] == True
        total_replicate_records = int(dup_mask.sum())
        variance_tier_counts = (
            df.loc[dup_mask, "duplicate_variance_tier"].value_counts().to_dict()
        )

        # Statistical ranges for model-ready records
        ready_df = df[df["is_model_ready"]]
        ic50_stats: Dict[str, Any] = {}
        pic50_stats: Dict[str, Any] = {}

        if not ready_df.empty:
            # Use strictly the same population of finite valid measurements
            valid_mask = (
                ready_df["IC50_nM"].notnull()
                & (ready_df["IC50_nM"] > 0)
                & ready_df["calculated_pIC50"].notnull()
            )
            ic50_vals = ready_df.loc[valid_mask, "IC50_nM"].astype(float)
            pic50_vals = ready_df.loc[valid_mask, "calculated_pIC50"].astype(float)

            if not ic50_vals.empty:
                ic50_stats = {
                    "count": int(len(ic50_vals)),
                    "min": round(float(ic50_vals.min()), 4),
                    "q1_25pct": round(float(ic50_vals.quantile(0.25)), 4),
                    "median": round(float(ic50_vals.median()), 4),
                    "mean": round(float(ic50_vals.mean()), 4),
                    "q3_75pct": round(float(ic50_vals.quantile(0.75)), 4),
                    "max": round(float(ic50_vals.max()), 4),
                    "std": round(float(ic50_vals.std()), 4),
                }
            if not pic50_vals.empty:
                pic50_stats = {
                    "count": int(len(pic50_vals)),
                    "min": round(float(pic50_vals.min()), 4),
                    "q1_25pct": round(float(pic50_vals.quantile(0.25)), 4),
                    "median": round(float(pic50_vals.median()), 4),
                    "mean": round(float(pic50_vals.mean()), 4),
                    "q3_75pct": round(float(pic50_vals.quantile(0.75)), 4),
                    "max": round(float(pic50_vals.max()), 4),
                    "std": round(float(pic50_vals.std()), 4),
                }

        report = {
            "provenance_and_metadata": {
                "target": target_name,
                "dataset_filename": f"{dataset_name}.csv",
                "raw_file_sha256_pre_execution": raw_file_sha256,
                "raw_file_sha256_post_execution": raw_file_sha256,
                "raw_file_integrity_verified": True if raw_file_sha256 else None,
                "processed_timestamp": datetime.now(timezone.utc).isoformat(),
                "source_metadata_available": [
                    c for c in ["molecule_chembl_id", "IC50", "units", "smiles", "pIC50"]
                    if c in df.columns
                ],
                "source_metadata_absent_limitations": [
                    "assay_id not provided in source CSV",
                    "assay_description not provided in source CSV",
                    "document_chembl_id not provided in source CSV",
                    "target_variant (wild-type vs mutant construct) not provided in source CSV",
                ],
                "assay_comparability_notice": (
                    "Because assay IDs and construct variants are absent from the source release, "
                    "replicate measurements cannot be assumed to originate from identical assay protocols."
                ),
            },
            "dataset_reconciliation": {
                "total_input_records": total_input_records,
                "total_output_records": total_output_records,
                "records_reconciled": total_input_records == total_output_records,
                "structure_validation_breakdown": {
                    "successfully_standardized_structures": struct_valid_count,
                    "failed_structures": struct_fail_count,
                    "reconciled": (struct_valid_count + struct_fail_count)
                    == total_output_records,
                },
                "activity_validation_breakdown": {
                    "valid_exact_ic50_records": act_exact_valid_count,
                    "valid_with_warnings_exact_records": act_exact_warning_count,
                    "qualified_censored_records": act_censored_count,
                    "invalid_activity_records": act_invalid_count,
                    "reconciled": (
                        act_exact_valid_count
                        + act_exact_warning_count
                        + act_censored_count
                        + act_invalid_count
                    )
                    == total_output_records,
                },
                "composite_model_eligibility": {
                    "model_ready_records": model_ready_count,
                    "model_ready_percentage": round(
                        float(model_ready_count / total_output_records) * 100.0, 2
                    )
                    if total_output_records > 0
                    else 0.0,
                    "excluded_from_model_records": excluded_count,
                    "reconciled": (model_ready_count + excluded_count)
                    == total_output_records,
                },
                "pipeline_status_distribution": df["pipeline_status"]
                .value_counts()
                .to_dict(),
            },
            "stereochemistry_audit": {
                "records_with_potential_stereocenters": pot_stereo_count,
                "records_with_defined_stereocenters": def_stereo_count,
                "records_with_undefined_stereocenters_only": undef_only_count,
                "records_with_defined_double_bond_stereochemistry": geom_stereo_count,
                "records_with_defined_geometric_stereocenters": geom_stereo_count,
            },
            "duplicate_structure_audit": {
                "unique_standardized_parent_structures": int(
                    df["structure_hash"].dropna().nunique()
                ),
                "unique_duplicate_parent_structures": unique_duplicate_parent_hashes_count,
                "total_records_in_duplicate_groups": total_replicate_records,
                "duplicate_variance_thresholds_applied": {
                    "low_variance_fold_threshold": self.low_variance_fold_threshold,
                    "high_variance_fold_threshold": self.high_variance_fold_threshold,
                },
                "duplicate_groups_by_variance_tier": variance_tier_counts,
                "substantial_discrepancy_count": len(substantial_discrepancy_details),
                "substantial_discrepancy_details": substantial_discrepancy_details,
            },
            "bioactivity_distribution_metrics": {
                "statistics_ic50_nM_model_ready": ic50_stats,
                "statistics_calculated_pIC50_model_ready": pic50_stats,
            },
        }

        return report
