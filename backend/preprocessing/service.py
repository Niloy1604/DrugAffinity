"""
Preprocessing Service for DrugAffinity.

Handles discovering, loading, and validating stored dataset preprocessing
artifacts (standardized CSVs, audit JSON reports, dataset profiles) for any
registered biological target without hardcoding target-specific logic or paths.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from backend.api.schemas.preprocessing import (
    PreprocessingReportResponse,
    PreprocessingStatusResponse,
)
from backend.targets import Target, TargetNotFoundError, get_default_target_registry
from backend.targets.registry import TargetRegistry


class PreprocessingService:
    """
    Service for inspecting preprocessing status and retrieving audit reports.
    Designed to be target-agnostic and safely decoupled from storage details.
    """

    def __init__(
        self,
        data_dir: Optional[Path | str] = None,
        registry: Optional[TargetRegistry] = None,
    ) -> None:
        """
        Initialize the PreprocessingService.

        Args:
            data_dir: Path to the root data directory (defaults to 'data').
            registry: TargetRegistry instance (defaults to default singleton).
        """
        self.data_dir = Path(data_dir or "data").resolve()
        self.registry = registry or get_default_target_registry()

    def _resolve_target(self, target_id: str) -> Target:
        """
        Validate and retrieve a target from the target registry.

        Args:
            target_id: Target identifier (case-insensitive, e.g. 'egfr').

        Returns:
            Target: The validated Target model.

        Raises:
            TargetNotFoundError: If the target is not registered.
        """
        clean_id = target_id.strip().lower()
        return self.registry.get_target(clean_id)

    def _resolve_artifacts(self, target: Target) -> Dict[str, Optional[Path]]:
        """
        Locate expected preprocessing artifacts for a target.

        Args:
            target: The validated Target object.

        Returns:
            Dict[str, Optional[Path]]: Resolved paths for report, CSV, and profile.
        """
        target_dir = self.data_dir / "processed" / target.target_id.lower()

        if not target_dir.exists():
            return {
                "report_path": None,
                "csv_path": None,
                "profile_path": None,
            }

        # 1. Resolve Preprocessing Report JSON
        report_candidates = [
            target_dir / f"{target.target_id.upper()}_preprocessing_report.json",
            target_dir / f"{target.target_id.lower()}_preprocessing_report.json",
            target_dir / f"{target.gene_symbol}_preprocessing_report.json",
        ]
        report_path = next((p for p in report_candidates if p.exists()), None)
        if report_path is None:
            # Fallback to wildcard search
            matching_reports = sorted(target_dir.glob("*preprocessing_report*.json"))
            if matching_reports:
                report_path = matching_reports[0]

        # 2. Resolve Standardized Dataset CSV
        csv_candidates = [
            target_dir / f"{target.target_id.upper()}_compounds_standardized.csv",
            target_dir / f"{target.target_id.lower()}_compounds_standardized.csv",
            target_dir / f"{target.gene_symbol}_compounds_standardized.csv",
        ]
        csv_path = next((p for p in csv_candidates if p.exists()), None)
        if csv_path is None:
            matching_csvs = sorted(target_dir.glob("*standardized*.csv"))
            if matching_csvs:
                csv_path = matching_csvs[0]

        # 3. Resolve Dataset Profile JSON
        profile_candidates = [
            target_dir / f"{target.target_id.upper()}_compounds_profile.json",
            target_dir / f"{target.target_id.lower()}_compounds_profile.json",
            target_dir / f"{target.gene_symbol}_compounds_profile.json",
        ]
        profile_path = next((p for p in profile_candidates if p.exists()), None)
        if profile_path is None:
            matching_profiles = sorted(target_dir.glob("*profile*.json"))
            if matching_profiles:
                profile_path = matching_profiles[0]

        return {
            "report_path": report_path,
            "csv_path": csv_path,
            "profile_path": profile_path,
        }

    def get_status(self, target_id: str) -> PreprocessingStatusResponse:
        """
        Retrieve high-level preprocessing status and artifact availability.

        Args:
            target_id: Target identifier (e.g. 'egfr').

        Returns:
            PreprocessingStatusResponse: Populated status model.

        Raises:
            TargetNotFoundError: If target is unknown.
            FileNotFoundError: If report or processed dataset is missing.
            ValueError: If report JSON is malformed.
        """
        target = self._resolve_target(target_id)
        artifacts = self._resolve_artifacts(target)

        report_path = artifacts["report_path"]
        csv_path = artifacts["csv_path"]

        if report_path is None or not report_path.exists():
            raise FileNotFoundError(
                f"Preprocessing report not found for target '{target.target_id}'. "
                "Preprocessing pipeline has not been executed yet."
            )

        if csv_path is None or not csv_path.exists():
            raise FileNotFoundError(
                f"Standardized dataset CSV not found for target '{target.target_id}'."
            )

        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_data: Dict[str, Any] = json.load(f)
        except Exception as e:
            raise ValueError(
                f"Preprocessing report for target '{target.target_id}' is malformed or unreadable: {e}"
            )

        prov = report_data.get("provenance_and_metadata", {})
        rec = report_data.get("dataset_reconciliation", {})
        elig = rec.get("composite_model_eligibility", {})
        status_dist = rec.get("pipeline_status_distribution", {})
        dup = report_data.get("duplicate_structure_audit", {})

        source_filename = prov.get(
            "dataset_filename", f"{target.target_id.upper()}_compounds.csv"
        )
        dataset_id = Path(source_filename).stem

        return PreprocessingStatusResponse(
            target_id=target.target_id.lower(),
            dataset_identifier=dataset_id,
            source_dataset=source_filename,
            processing_status="PROCESSED",
            input_record_count=int(rec.get("total_input_records", 0)),
            processed_record_count=int(rec.get("total_output_records", 0)),
            model_ready_record_count=int(elig.get("model_ready_records", 0)),
            excluded_record_count=int(elig.get("excluded_from_model_records", 0)),
            warning_record_count=int(status_dist.get("READY_WITH_WARNINGS", 0)),
            unique_standardized_structures=int(
                dup.get("unique_standardized_parent_structures", 0)
            ),
            duplicate_structure_groups=int(
                dup.get("unique_duplicate_parent_structures", 0)
            ),
            last_preprocessing_execution=prov.get("processed_timestamp"),
            processed_artifact_availability={
                "standardized_csv": csv_path is not None and csv_path.exists(),
                "preprocessing_report_json": report_path is not None and report_path.exists(),
                "dataset_profile_json": (
                    artifacts["profile_path"] is not None
                    and artifacts["profile_path"].exists()
                ),
            },
        )

    def get_report(self, target_id: str) -> PreprocessingReportResponse:
        """
        Retrieve complete preprocessing audit report.

        Args:
            target_id: Target identifier (e.g. 'egfr').

        Returns:
            PreprocessingReportResponse: Validated audit report model.

        Raises:
            TargetNotFoundError: If target is unknown.
            FileNotFoundError: If report or processed dataset is missing.
            ValueError: If report JSON is malformed.
        """
        target = self._resolve_target(target_id)
        artifacts = self._resolve_artifacts(target)

        report_path = artifacts["report_path"]
        csv_path = artifacts["csv_path"]

        if report_path is None or not report_path.exists():
            raise FileNotFoundError(
                f"Preprocessing report not found for target '{target.target_id}'. "
                "Preprocessing pipeline has not been executed yet."
            )

        if csv_path is None or not csv_path.exists():
            raise FileNotFoundError(
                f"Standardized dataset CSV not found for target '{target.target_id}'."
            )

        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_data: Dict[str, Any] = json.load(f)
        except Exception as e:
            raise ValueError(
                f"Preprocessing report for target '{target.target_id}' is malformed or unreadable: {e}"
            )

        try:
            return PreprocessingReportResponse.model_validate(report_data)
        except Exception as e:
            raise ValueError(
                f"Preprocessing report schema validation failed for target '{target.target_id}': {e}"
            )
