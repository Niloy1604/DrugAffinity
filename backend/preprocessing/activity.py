"""
Bioactivity Unit Harmonization & Activity Validation Module for DrugAffinity.

Provides scientifically validated conversion of bioactivity measurements to standard
nanomolar (nM) concentrations, checks logarithmic pIC50 consistency within configurable
tolerance thresholds, detects censored or qualified measurements without silent omission,
and flags potency extremes.
"""

import json
import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from backend.preprocessing.models import (
    ActivityRecordResult,
    ActivityValidationStatus,
    ActivityWarningType,
)


class BaseActivityHandler(ABC):
    """Abstract strategy for validating and deriving logarithmic affinity metrics."""

    @property
    @abstractmethod
    def activity_type(self) -> str:
        """Name of the activity endpoint (e.g. 'IC50', 'Ki', 'Kd', 'EC50')."""
        pass

    @property
    @abstractmethod
    def log_affinity_label(self) -> str:
        """Name of the derived logarithmic affinity metric (e.g. 'pIC50', 'pKi')."""
        pass

    @abstractmethod
    def calculate_log_affinity(self, value_nm: float) -> float:
        """
        Derive logarithmic affinity metric from concentration in nanomolar (nM).
        Formula: -log10(value in M) = 9.0 - log10(value in nM).
        """
        pass


class IC50Handler(BaseActivityHandler):
    """Activity handler for half-maximal inhibitory concentration (IC50)."""

    @property
    def activity_type(self) -> str:
        return "IC50"

    @property
    def log_affinity_label(self) -> str:
        return "pIC50"

    def calculate_log_affinity(self, value_nm: float) -> float:
        # pIC50 = -log10(IC50_M) = 9.0 - log10(IC50_nM)
        return 9.0 - math.log10(value_nm)


class ActivityHandlerRegistry:
    """Registry maintaining active bioactivity transformation strategies."""

    def __init__(self) -> None:
        self._handlers: Dict[str, BaseActivityHandler] = {}
        # Pre-seed with IC50 handler for Phase 2
        self.register(IC50Handler())

    def register(self, handler: BaseActivityHandler) -> None:
        """Register an activity handler for an endpoint type."""
        self._handlers[handler.activity_type.upper()] = handler

    def get(self, activity_type: str) -> Optional[BaseActivityHandler]:
        """Look up the handler for an activity type."""
        norm_type = activity_type.upper().replace("-", "").replace("_", "")
        for key, handler in self._handlers.items():
            if key.replace("-", "").replace("_", "") == norm_type:
                return handler
        return None

    def is_supported(self, activity_type: str) -> bool:
        """Check whether an activity type is currently supported."""
        return self.get(activity_type) is not None

    def supported_types(self) -> List[str]:
        """List all currently supported activity types."""
        return list(self._handlers.keys())


# Supported molar unit conversion factors to Nanomolar (nM)
# 1 M = 10^9 nM
# 1 mM = 10^6 nM
# 1 uM / µM = 10^3 nM
# 1 nM = 1 nM
# 1 pM = 10^-3 nM
# 1 fM = 10^-6 nM
UNIT_CONVERSION_FACTORS: Dict[str, float] = {
    "m": 1e9,
    "mm": 1e6,
    "um": 1e3,
    "µm": 1e3,  # Greek small letter mu U+03BC
    "μm": 1e3,  # Micro sign U+00B5
    "nm": 1.0,
    "pm": 1e-3,
    "fm": 1e-6,
}

QUALIFIER_PATTERN = re.compile(
    r"^\s*(<=|>=|<|>|=|~)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)


class ActivityHarmonizer:
    """
    Bioactivity unit harmonization and consistency validation engine.
    """

    def __init__(
        self,
        pic50_tolerance: float = 0.01,
        extreme_low_nm: float = 0.01,
        extreme_high_nm: float = 100000.0,
        allowed_activity_types: Optional[List[str]] = None,
        registry: Optional[ActivityHandlerRegistry] = None,
    ) -> None:
        """
        Initialize the ActivityHarmonizer.

        Args:
            pic50_tolerance: Absolute tolerance between reported and calculated pIC50
                (default 0.01 pIC50 units, corresponding to ~2.3% concentration ratio).
            extreme_low_nm: Lower boundary for extreme potency warning (< 0.01 nM = 10 pM).
            extreme_high_nm: Upper boundary for extreme potency warning (> 100,000 nM = 100 µM).
            allowed_activity_types: Permitted assay types. Defaults to ["IC50", "IC-50", "IC_50"].
            registry: Optional ActivityHandlerRegistry instance managing activity strategies.
        """
        self.pic50_tolerance = pic50_tolerance
        self.extreme_low_nm = extreme_low_nm
        self.extreme_high_nm = extreme_high_nm
        self.registry = registry or ActivityHandlerRegistry()
        self.allowed_activity_types = (
            [t.upper() for t in allowed_activity_types]
            if allowed_activity_types is not None
            else ["IC50", "IC-50", "IC_50"]
        )

    def validate_record(
        self,
        value: Any,
        units: Any,
        reported_pic50: Optional[Any] = None,
        activity_type: Optional[str] = "IC50",
        relation: Optional[str] = None,
    ) -> ActivityRecordResult:
        """
        Validate and harmonize an individual bioactivity data record.

        Args:
            value: Raw IC50 measurement (float, int, or string with optional qualifier).
            units: Raw measurement unit string (e.g. 'nM', 'uM', 'µM', 'mM', 'M').
            reported_pic50: Optional reported pIC50 value for consistency checking.
            activity_type: Experimental activity type (default 'IC50').
            relation: Optional explicit qualifier if pre-separated (e.g. '=', '>', '<').

        Returns:
            ActivityRecordResult: Structured validation and conversion result.
        """
        errors: List[str] = []
        warnings: List[str] = []

        act_type_str = str(activity_type).strip() if activity_type is not None else "IC50"
        orig_text = str(value) if value is not None else None

        # 1. Activity Type Compatibility Check
        if act_type_str.upper() not in self.allowed_activity_types:
            errors.append(
                f"Incompatible activity type '{act_type_str}'. DrugAffinity Phase 2 requires "
                f"IC50 measurements (allowed types: {self.allowed_activity_types})."
            )
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                status=ActivityValidationStatus.INVALID_INCOMPATIBLE_ACTIVITY_TYPE,
                errors=errors,
                warnings=warnings,
            )

        # 2. Check for Missing Value
        if value is None or pd.isna(value):
            errors.append("Missing bioactivity measurement value (None or NaN).")
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                status=ActivityValidationStatus.INVALID_MISSING_VALUE,
                errors=errors,
                warnings=warnings,
            )

        # 3. Parse Measurement Qualifier and Numeric Value
        parsed_relation = relation if relation is not None else "="
        numeric_val: Optional[float] = None

        if isinstance(value, (int, float)):
            if math.isnan(value) or math.isinf(value):
                errors.append(f"Invalid non-finite bioactivity value: {value}.")
                return ActivityRecordResult(
                    activity_type=act_type_str,
                    original_measurement_text=orig_text,
                    status=ActivityValidationStatus.INVALID_NON_NUMERIC_VALUE,
                    errors=errors,
                    warnings=warnings,
                )
            numeric_val = float(value)
        else:
            val_str = str(value).strip()
            if not val_str or val_str.lower() in ("nan", "none", "null", "na"):
                errors.append("Empty or missing bioactivity string value.")
                return ActivityRecordResult(
                    activity_type=act_type_str,
                    original_measurement_text=orig_text,
                    status=ActivityValidationStatus.INVALID_MISSING_VALUE,
                    errors=errors,
                    warnings=warnings,
                )

            match = QUALIFIER_PATTERN.match(val_str)
            if not match:
                errors.append(f"Cannot parse non-numeric bioactivity text: '{val_str}'.")
                return ActivityRecordResult(
                    activity_type=act_type_str,
                    original_measurement_text=orig_text,
                    status=ActivityValidationStatus.INVALID_NON_NUMERIC_VALUE,
                    errors=errors,
                    warnings=warnings,
                )

            extracted_rel = match.group(1)
            if extracted_rel:
                parsed_relation = extracted_rel
            try:
                numeric_val = float(match.group(2))
            except ValueError:
                errors.append(f"Invalid numeric string format: '{match.group(2)}'.")
                return ActivityRecordResult(
                    activity_type=act_type_str,
                    original_measurement_text=orig_text,
                    status=ActivityValidationStatus.INVALID_NON_NUMERIC_VALUE,
                    errors=errors,
                    warnings=warnings,
                )

        # 4. Check Non-Positive Value
        if numeric_val <= 0:
            errors.append(
                f"Non-positive IC50 value ({numeric_val}). IC50 must be strictly greater than 0 "
                "because -log10 is mathematically undefined for zero or negative concentrations."
            )
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                measurement_relation=parsed_relation,
                original_ic50=numeric_val,
                status=ActivityValidationStatus.INVALID_NON_POSITIVE_VALUE,
                errors=errors,
                warnings=warnings,
            )

        # 5. Unit Normalization & Conversion
        if units is None or pd.isna(units):
            errors.append("Missing measurement unit.")
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                measurement_relation=parsed_relation,
                original_ic50=numeric_val,
                status=ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT,
                errors=errors,
                warnings=warnings,
            )

        orig_units_str = str(units).strip()
        norm_units = orig_units_str.lower()

        if norm_units not in UNIT_CONVERSION_FACTORS:
            errors.append(
                f"Unsupported measurement unit '{orig_units_str}'. Supported molar units are: "
                "M, mM, uM/µM, nM, pM, fM. Mass-based concentrations (e.g. mg/ml, ug/ml) or "
                "percentages cannot be converted without molecular weight."
            )
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                measurement_relation=parsed_relation,
                original_ic50=numeric_val,
                original_units=orig_units_str,
                status=ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT,
                errors=errors,
                warnings=warnings,
            )

        multiplier = UNIT_CONVERSION_FACTORS[norm_units]
        ic50_nm = numeric_val * multiplier

        # 6. Check for Censored / Approximate Qualifiers
        # e.g., '>', '<', '>=', '<=', '~'
        if parsed_relation in (">", "<", ">=", "<=", "~"):
            errors.append(
                f"Censored measurement with qualifier '{parsed_relation}' (value: {parsed_relation}{numeric_val} {orig_units_str}). "
                "Censored values require survival/interval handling and cannot be used directly as exact point measurements."
            )
            return ActivityRecordResult(
                activity_type=act_type_str,
                original_measurement_text=orig_text,
                measurement_relation=parsed_relation,
                original_ic50=numeric_val,
                original_units=orig_units_str,
                ic50_nm=ic50_nm,
                status=ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING,
                errors=errors,
                warnings=warnings,
            )

        # 7. Exact Logarithmic Affinity (e.g. pIC50) Calculation
        handler = self.registry.get(act_type_str)
        if handler is not None:
            calculated_pic50 = handler.calculate_log_affinity(ic50_nm)
        else:
            calculated_pic50 = 9.0 - math.log10(ic50_nm)

        # 8. Consistency Check with Reported pIC50
        parsed_orig_pic50: Optional[float] = None
        pic50_diff: Optional[float] = None

        if reported_pic50 is not None and not pd.isna(reported_pic50):
            try:
                parsed_orig_pic50 = float(reported_pic50)
                if not (math.isnan(parsed_orig_pic50) or math.isinf(parsed_orig_pic50)):
                    pic50_diff = abs(calculated_pic50 - parsed_orig_pic50)
                    if pic50_diff > self.pic50_tolerance:
                        warnings.append(
                            f"{ActivityWarningType.WARNING_PIC50_DISCREPANCY.value}: "
                            f"Reported pIC50 ({parsed_orig_pic50:.4f}) differs from calculated "
                            f"pIC50 ({calculated_pic50:.4f}) by {pic50_diff:.4f} "
                            f"(tolerance: {self.pic50_tolerance})."
                        )
                else:
                    parsed_orig_pic50 = None
            except (ValueError, TypeError):
                parsed_orig_pic50 = None

        if parsed_orig_pic50 is None:
            warnings.append(
                f"{ActivityWarningType.WARNING_CALCULATED_PIC50_ONLY.value}: "
                f"Original pIC50 was not reported or non-numeric; derived from IC50 ({calculated_pic50:.4f})."
            )

        # 9. Potency Boundary Warnings
        if ic50_nm < self.extreme_low_nm:
            warnings.append(
                f"{ActivityWarningType.WARNING_EXTREME_HIGH_POTENCY.value}: "
                f"IC50 ({ic50_nm:.4g} nM) is extremely potent (< {self.extreme_low_nm} nM). "
                "Check for potential assay lower limit or dilution artifacts."
            )

        if ic50_nm > self.extreme_high_nm:
            warnings.append(
                f"{ActivityWarningType.WARNING_EXTREME_LOW_POTENCY.value}: "
                f"IC50 ({ic50_nm:.4g} nM) is extremely weak (> {self.extreme_high_nm} nM). "
                "Check for assay solubility cutoff or inactive screening artifacts."
            )

        # 10. Final Status Determination
        final_status = (
            ActivityValidationStatus.VALID_WITH_WARNING
            if len(warnings) > 0
            else ActivityValidationStatus.VALID
        )

        return ActivityRecordResult(
            activity_type=act_type_str,
            original_measurement_text=orig_text,
            measurement_relation=parsed_relation,
            original_ic50=numeric_val,
            original_units=orig_units_str,
            original_pic50=parsed_orig_pic50,
            ic50_nm=ic50_nm,
            calculated_pic50=calculated_pic50,
            pic50_difference=pic50_diff,
            status=final_status,
            errors=errors,
            warnings=warnings,
        )

    def harmonize_dataframe(
        self,
        df: pd.DataFrame,
        ic50_col: Optional[str] = None,
        units_col: Optional[str] = None,
        pic50_col: Optional[str] = None,
        id_col: Optional[str] = None,
        activity_type_col: Optional[str] = None,
        relation_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Harmonize bioactivity measurements across a pandas DataFrame.

        Preserves every single row, original measurement, and identifier.
        Appends standardized IC50 (nM), calculated pIC50, consistency differentials,
        validation status, and warning/error audit logs.

        Args:
            df: Input DataFrame containing compound bioactivity data.
            ic50_col: Column name containing IC50 measurements (auto-detects if None).
            units_col: Column name containing measurement units (auto-detects if None).
            pic50_col: Column name containing reported pIC50 values (auto-detects if None).
            id_col: Column name containing compound identifiers (auto-detects if None).
            activity_type_col: Column name containing activity type (e.g. 'IC50').
            relation_col: Column name containing measurement relation/qualifier (e.g. '=').

        Returns:
            pd.DataFrame: Augmented DataFrame with harmonized bioactivity fields.
        """
        out_df = df.copy()

        # Auto-detect column names if not explicitly provided
        val_c = self._resolve_column(out_df, ic50_col, ["standard_value", "IC50", "ic50", "value"])
        unit_c = self._resolve_column(out_df, units_col, ["standard_units", "units", "unit"])
        pic50_c = self._resolve_column(out_df, pic50_col, ["pIC50", "pic50", "pchembl_value"], optional=True)
        type_c = self._resolve_column(out_df, activity_type_col, ["standard_type", "activity_type", "type"], optional=True)
        rel_c = self._resolve_column(out_df, relation_col, ["standard_relation", "relation", "qualifier"], optional=True)

        orig_texts: List[Optional[str]] = []
        relations: List[str] = []
        orig_ic50s: List[Optional[float]] = []
        orig_units_list: List[Optional[str]] = []
        orig_pic50s: List[Optional[float]] = []
        ic50_nms: List[Optional[float]] = []
        calc_pic50s: List[Optional[float]] = []
        pic50_diffs: List[Optional[float]] = []
        statuses: List[str] = []
        errors_list: List[str] = []
        warnings_list: List[str] = []

        for _, row in out_df.iterrows():
            val = row[val_c] if val_c in out_df.columns else None
            unit = row[unit_c] if unit_c in out_df.columns else None
            p_val = row[pic50_c] if pic50_c and pic50_c in out_df.columns else None
            act_type = row[type_c] if type_c and type_c in out_df.columns else "IC50"
            rel = row[rel_c] if rel_c and rel_c in out_df.columns else None

            res = self.validate_record(
                value=val,
                units=unit,
                reported_pic50=p_val,
                activity_type=act_type,
                relation=rel,
            )

            orig_texts.append(res.original_measurement_text)
            relations.append(res.measurement_relation)
            orig_ic50s.append(res.original_ic50)
            orig_units_list.append(res.original_units)
            orig_pic50s.append(res.original_pic50)
            ic50_nms.append(res.ic50_nm)
            calc_pic50s.append(res.calculated_pic50)
            pic50_diffs.append(res.pic50_difference)
            statuses.append(res.status.value)
            errors_list.append(json.dumps(res.errors))
            warnings_list.append(json.dumps(res.warnings))

        # Append harmonized fields
        out_df["original_measurement_text"] = orig_texts
        out_df["measurement_relation"] = relations
        out_df["original_IC50"] = orig_ic50s
        out_df["original_units"] = orig_units_list
        out_df["original_pIC50"] = orig_pic50s
        out_df["IC50_nM"] = ic50_nms
        out_df["calculated_pIC50"] = calc_pic50s
        out_df["pIC50_difference"] = pic50_diffs
        out_df["activity_validation_status"] = statuses
        out_df["activity_validation_errors"] = errors_list
        out_df["activity_validation_warnings"] = warnings_list

        return out_df

    def get_summary_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate aggregate quality and statistical distribution metrics from a harmonized DataFrame.

        Args:
            df: Harmonized DataFrame produced by harmonize_dataframe.

        Returns:
            Dict[str, Any]: Summary metrics covering counts, status distribution, and statistical ranges.
        """
        total = len(df)
        if total == 0:
            return {"total_records": 0, "status_breakdown": {}}

        status_counts = df["activity_validation_status"].value_counts().to_dict()
        valid_mask = df["activity_validation_status"].isin([
            ActivityValidationStatus.VALID.value,
            ActivityValidationStatus.VALID_WITH_WARNING.value,
        ])
        valid_df = df[valid_mask]

        stats: Dict[str, Any] = {
            "total_records": total,
            "valid_records_count": int(valid_mask.sum()),
            "valid_records_percentage": round(float(valid_mask.sum() / total) * 100.0, 2),
            "invalid_records_count": int((~valid_mask).sum()),
            "status_breakdown": status_counts,
        }

        # Unit distribution if original_units is present
        if "original_units" in df.columns:
            stats["units_distribution"] = df["original_units"].value_counts(dropna=False).to_dict()

        # Warning counts
        if "activity_validation_warnings" in df.columns:
            warning_counts: Dict[str, int] = {}
            for w_json in df["activity_validation_warnings"]:
                try:
                    w_list = json.loads(w_json) if isinstance(w_json, str) else []
                    for w in w_list:
                        w_type = w.split(":")[0] if ":" in w else w
                        warning_counts[w_type] = warning_counts.get(w_type, 0) + 1
                except Exception:
                    pass
            stats["warning_breakdown"] = warning_counts

        # Numerical ranges for valid data
        if not valid_df.empty:
            valid_ic50 = valid_df["IC50_nM"].dropna()
            valid_pic50 = valid_df["calculated_pIC50"].dropna()

            if not valid_ic50.empty:
                stats["ic50_nM_statistics"] = {
                    "min": float(valid_ic50.min()),
                    "max": float(valid_ic50.max()),
                    "median": float(valid_ic50.median()),
                    "mean": float(valid_ic50.mean()),
                }

            if not valid_pic50.empty:
                stats["calculated_pIC50_statistics"] = {
                    "min": float(valid_pic50.min()),
                    "max": float(valid_pic50.max()),
                    "median": float(valid_pic50.median()),
                    "mean": float(valid_pic50.mean()),
                }

        return stats

    @staticmethod
    def _resolve_column(
        df: pd.DataFrame,
        user_col: Optional[str],
        candidates: List[str],
        optional: bool = False,
    ) -> Optional[str]:
        """Helper to find the active column name from candidate list."""
        if user_col and user_col in df.columns:
            return user_col
        for cand in candidates:
            if cand in df.columns:
                return cand
        return None if optional else candidates[0]

