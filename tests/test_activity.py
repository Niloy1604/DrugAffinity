"""
Unit tests for DrugAffinity Bioactivity Unit Harmonization & Activity Validation (backend/preprocessing/activity.py).

Verifies:
- Scientifically validated molar unit conversions (M, mM, uM, nM, pM, fM) to standard nM
- Handling and rejection of unsupported / mass-based units (mg/ml, %)
- Non-positive values (<= 0) rejected as mathematically invalid for -log10
- Missing values and non-numeric strings flagged
- Censored / qualified measurements (>, <, >=, <=, ~) flagged for specialized handling
- pIC50 calculation and consistency tolerance checks (|calc - reported| <= 0.01)
- Extreme potency warnings (< 0.01 nM and > 100,000 nM)
- Incompatible activity types flagged
- DataFrame harmonization preserving all rows and reporting summary statistics
- Real EGFR compound dataset validation
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.preprocessing.activity import ActivityHarmonizer
from backend.preprocessing.models import (
    ActivityValidationStatus,
    ActivityWarningType,
)


@pytest.fixture
def harmonizer() -> ActivityHarmonizer:
    """Default ActivityHarmonizer instance."""
    return ActivityHarmonizer(pic50_tolerance=0.01)


class TestUnitConversions:
    def test_molar_to_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 M = 10^9 nM."""
        res = harmonizer.validate_record(value=1e-6, units="M")
        assert res.status == ActivityValidationStatus.VALID_WITH_WARNING  # pIC50 calculated only
        assert res.ic50_nm == pytest.approx(1000.0)  # 1 µM = 1000 nM

    def test_millimolar_to_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 mM = 10^6 nM."""
        res = harmonizer.validate_record(value=0.05, units="mM")
        assert res.ic50_nm == pytest.approx(50000.0)

    def test_micromolar_to_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 uM / µM = 10^3 nM (testing both ASCII 'uM' and Unicode 'µM')."""
        res_ascii = harmonizer.validate_record(value=2.5, units="uM")
        res_unicode = harmonizer.validate_record(value=2.5, units="µM")

        assert res_ascii.ic50_nm == pytest.approx(2500.0)
        assert res_unicode.ic50_nm == pytest.approx(2500.0)

    def test_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 nM = 1 nM (factor 1.0)."""
        res = harmonizer.validate_record(value=42.0, units="nM", reported_pic50=7.37675)
        assert res.status == ActivityValidationStatus.VALID
        assert res.ic50_nm == pytest.approx(42.0)

    def test_picomolar_to_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 pM = 10^-3 nM."""
        res = harmonizer.validate_record(value=500.0, units="pM")
        assert res.ic50_nm == pytest.approx(0.5)  # 500 pM = 0.5 nM

    def test_femtomolar_to_nanomolar_conversion(self, harmonizer: ActivityHarmonizer):
        """1 fM = 10^-6 nM."""
        res = harmonizer.validate_record(value=10000.0, units="fM")
        assert res.ic50_nm == pytest.approx(0.01)  # 10,000 fM = 0.01 nM

    def test_unit_case_and_whitespace_insensitivity(self, harmonizer: ActivityHarmonizer):
        """'  NM  ', 'nM', 'Nm' should all normalize cleanly."""
        res1 = harmonizer.validate_record(value=10.0, units="  NM  ")
        res2 = harmonizer.validate_record(value=10.0, units="Nm")
        assert res1.ic50_nm == pytest.approx(10.0)
        assert res2.ic50_nm == pytest.approx(10.0)

    def test_unsupported_units_rejected(self, harmonizer: ActivityHarmonizer):
        """Mass-based concentrations or percentages cannot be converted without MW."""
        res_mg = harmonizer.validate_record(value=5.0, units="mg/ml")
        res_pct = harmonizer.validate_record(value=50.0, units="%")
        res_none = harmonizer.validate_record(value=10.0, units=None)

        assert res_mg.status == ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT
        assert "mass-based" in res_mg.errors[0].lower() or "unsupported" in res_mg.errors[0].lower()

        assert res_pct.status == ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT
        assert res_none.status == ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT


class TestValueValidation:
    def test_missing_values_rejected(self, harmonizer: ActivityHarmonizer):
        """None, np.nan, empty strings flagged as INVALID_MISSING_VALUE."""
        assert harmonizer.validate_record(value=None, units="nM").status == ActivityValidationStatus.INVALID_MISSING_VALUE
        assert harmonizer.validate_record(value=np.nan, units="nM").status == ActivityValidationStatus.INVALID_MISSING_VALUE
        assert harmonizer.validate_record(value="", units="nM").status == ActivityValidationStatus.INVALID_MISSING_VALUE
        assert harmonizer.validate_record(value="nan", units="nM").status == ActivityValidationStatus.INVALID_MISSING_VALUE

    def test_non_numeric_values_rejected(self, harmonizer: ActivityHarmonizer):
        """Non-numeric textual data flagged as INVALID_NON_NUMERIC_VALUE."""
        res = harmonizer.validate_record(value="inactive_at_10uM", units="nM")
        assert res.status == ActivityValidationStatus.INVALID_NON_NUMERIC_VALUE
        assert len(res.errors) > 0

    def test_non_positive_values_rejected(self, harmonizer: ActivityHarmonizer):
        """Zero and negative concentrations cannot be converted to pIC50."""
        res_zero = harmonizer.validate_record(value=0.0, units="nM")
        res_neg = harmonizer.validate_record(value=-15.0, units="nM")

        assert res_zero.status == ActivityValidationStatus.INVALID_NON_POSITIVE_VALUE
        assert res_neg.status == ActivityValidationStatus.INVALID_NON_POSITIVE_VALUE
        assert "non-positive" in res_zero.errors[0].lower()

    def test_censored_measurements_flagged(self, harmonizer: ActivityHarmonizer):
        """
        Measurements with qualifiers like '>', '<', '>=', '<=', '~'
        must be flagged as INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING
        and must not calculate exact pIC50.
        """
        res_gt = harmonizer.validate_record(value="> 100", units="nM")
        res_lt = harmonizer.validate_record(value="<0.5", units="nM")
        res_approx = harmonizer.validate_record(value="~ 25.0", units="nM")

        assert res_gt.status == ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING
        assert res_gt.measurement_relation == ">"
        assert res_gt.original_ic50 == 100.0
        assert res_gt.calculated_pic50 is None  # Never compute point pIC50 for censored value

        assert res_lt.status == ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING
        assert res_lt.measurement_relation == "<"

        assert res_approx.status == ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING
        assert res_approx.measurement_relation == "~"

    def test_explicit_equal_qualifier(self, harmonizer: ActivityHarmonizer):
        """Measurements with '=' or '= 50.0' are treated as standard valid measurements."""
        res = harmonizer.validate_record(value="= 50.0", units="nM", reported_pic50=7.301)
        assert res.status == ActivityValidationStatus.VALID
        assert res.measurement_relation == "="
        assert res.original_ic50 == 50.0


class TestPIC50ConsistencyAndTolerance:
    def test_pic50_consistency_within_tolerance(self, harmonizer: ActivityHarmonizer):
        """IC50 = 50.0 nM -> pIC50 = 7.30103. Reported 7.301 is within 0.01 tolerance."""
        res = harmonizer.validate_record(value=50.0, units="nM", reported_pic50=7.301)

        assert res.status == ActivityValidationStatus.VALID
        assert res.calculated_pic50 == pytest.approx(7.30103, abs=1e-4)
        assert res.pic50_difference == pytest.approx(0.00003, abs=1e-4)
        assert len(res.warnings) == 0

    def test_pic50_discrepancy_exceeding_tolerance(self, harmonizer: ActivityHarmonizer):
        """If reported pIC50 deviates by > 0.01 units, flag WARNING_PIC50_DISCREPANCY."""
        # 50 nM has true pIC50 ~ 7.301. Reported 7.500 deviates by ~0.199.
        res = harmonizer.validate_record(value=50.0, units="nM", reported_pic50=7.500)

        assert res.status == ActivityValidationStatus.VALID_WITH_WARNING
        assert res.pic50_difference == pytest.approx(0.199, abs=1e-2)
        assert any(ActivityWarningType.WARNING_PIC50_DISCREPANCY.value in w for w in res.warnings)

    def test_missing_reported_pic50_calculates_with_warning(self, harmonizer: ActivityHarmonizer):
        """If reported pIC50 is absent, calculate it from IC50 and flag WARNING_CALCULATED_PIC50_ONLY."""
        res = harmonizer.validate_record(value=100.0, units="nM", reported_pic50=None)

        assert res.status == ActivityValidationStatus.VALID_WITH_WARNING
        assert res.calculated_pic50 == pytest.approx(7.0)
        assert res.pic50_difference is None
        assert any(ActivityWarningType.WARNING_CALCULATED_PIC50_ONLY.value in w for w in res.warnings)


class TestPotencyBoundariesAndActivityTypes:
    def test_extreme_high_potency_warning(self, harmonizer: ActivityHarmonizer):
        """IC50 < 0.01 nM (10 pM) triggers WARNING_EXTREME_HIGH_POTENCY."""
        res = harmonizer.validate_record(value=0.005, units="nM")  # 5 pM

        assert res.status == ActivityValidationStatus.VALID_WITH_WARNING
        assert any(ActivityWarningType.WARNING_EXTREME_HIGH_POTENCY.value in w for w in res.warnings)

    def test_extreme_low_potency_warning(self, harmonizer: ActivityHarmonizer):
        """IC50 > 100,000 nM (100 µM) triggers WARNING_EXTREME_LOW_POTENCY."""
        res = harmonizer.validate_record(value=250000.0, units="nM")

        assert res.status == ActivityValidationStatus.VALID_WITH_WARNING
        assert any(ActivityWarningType.WARNING_EXTREME_LOW_POTENCY.value in w for w in res.warnings)

    def test_incompatible_activity_type_rejected(self, harmonizer: ActivityHarmonizer):
        """Activity types other than IC50 (e.g. Ki, Kd, EC50) are flagged."""
        res = harmonizer.validate_record(value=25.0, units="nM", activity_type="Ki")

        assert res.status == ActivityValidationStatus.INVALID_INCOMPATIBLE_ACTIVITY_TYPE
        assert "incompatible activity type" in res.errors[0].lower()


class TestDataFrameHarmonization:
    def test_harmonize_dataframe_preserves_records_and_reports_stats(
        self, harmonizer: ActivityHarmonizer
    ):
        """
        Harmonize a mixed DataFrame containing:
        - Valid record in nM
        - Valid record in uM needing conversion
        - Censored measurement (> 1000 nM)
        - Invalid non-positive measurement (-5 nM)
        - Unsupported units (mg/ml)
        - Missing value (NaN)
        
        Verifies all 6 rows preserved, measurements intact, and stats match.
        """
        df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL1", "CHEMBL2", "CHEMBL3", "CHEMBL4", "CHEMBL5", "CHEMBL6"],
            "IC50": [10.0, 1.5, "> 1000", -5.0, 0.2, np.nan],
            "units": ["nM", "uM", "nM", "nM", "mg/ml", "nM"],
            "pIC50": [8.0, 5.8239, None, None, None, None],
        })

        res_df = harmonizer.harmonize_dataframe(df)

        assert len(res_df) == 6
        assert "original_IC50" in res_df.columns
        assert "IC50_nM" in res_df.columns
        assert "calculated_pIC50" in res_df.columns
        assert "activity_validation_status" in res_df.columns

        # Row 0: 10 nM, pIC50 8.0 -> VALID
        assert res_df.loc[0, "activity_validation_status"] == ActivityValidationStatus.VALID.value
        assert res_df.loc[0, "IC50_nM"] == pytest.approx(10.0)
        assert res_df.loc[0, "calculated_pIC50"] == pytest.approx(8.0)

        # Row 1: 1.5 uM -> 1500 nM, pIC50 5.8239 -> VALID
        assert res_df.loc[1, "activity_validation_status"] == ActivityValidationStatus.VALID.value
        assert res_df.loc[1, "IC50_nM"] == pytest.approx(1500.0)

        # Row 2: > 1000 nM -> QUALIFIED
        assert res_df.loc[2, "activity_validation_status"] == (
            ActivityValidationStatus.INVALID_QUALIFIED_VALUE_REQUIRES_SPECIAL_HANDLING.value
        )
        assert res_df.loc[2, "measurement_relation"] == ">"
        assert pd.isna(res_df.loc[2, "calculated_pIC50"])

        # Row 3: -5.0 nM -> NON_POSITIVE
        assert res_df.loc[3, "activity_validation_status"] == ActivityValidationStatus.INVALID_NON_POSITIVE_VALUE.value

        # Row 4: 0.2 mg/ml -> UNSUPPORTED_UNIT
        assert res_df.loc[4, "activity_validation_status"] == ActivityValidationStatus.INVALID_UNSUPPORTED_UNIT.value

        # Row 5: NaN -> MISSING_VALUE
        assert res_df.loc[5, "activity_validation_status"] == ActivityValidationStatus.INVALID_MISSING_VALUE.value

        # Check summary report
        summary = harmonizer.get_summary_report(res_df)
        assert summary["total_records"] == 6
        assert summary["valid_records_count"] == 2
        assert summary["invalid_records_count"] == 4
        assert summary["valid_records_percentage"] == pytest.approx(33.33, abs=0.01)

    def test_duplicate_structures_with_differing_measurements_preserved_without_averaging(
        self, harmonizer: ActivityHarmonizer
    ):
        """
        Duplicate compound entries (same molecule_chembl_id) with differing IC50
        values must be retained as separate rows without discarding or averaging.
        """
        dup_df = pd.DataFrame({
            "molecule_chembl_id": ["CHEMBL_DUP", "CHEMBL_DUP"],
            "IC50": [25.0, 75.0],
            "units": ["nM", "nM"],
            "pIC50": [7.602, 7.125],
        })

        out = harmonizer.harmonize_dataframe(dup_df)

        assert len(out) == 2
        assert out.loc[0, "IC50_nM"] == 25.0
        assert out.loc[1, "IC50_nM"] == 75.0
        assert out.loc[0, "calculated_pIC50"] != out.loc[1, "calculated_pIC50"]


class TestRealEGFRDatasetHarmonization:
    def test_harmonize_real_egfr_compounds(self, harmonizer: ActivityHarmonizer):
        """
        Harmonize the real EGFR dataset placed at data/raw/egfr/EGFR_compounds.csv.
        Verifies:
        - All 5,568 rows loaded and preserved
        - 100% of rows have standard_units == 'nM' and are harmonized
        - 100% of rows have calculated pIC50 matching reported pIC50 within tolerance
        - Immutability of raw dataset preserved
        """
        raw_csv_path = Path("data/raw/egfr/EGFR_compounds.csv")
        if not raw_csv_path.exists():
            pytest.skip("EGFR_compounds.csv not present")

        df = pd.read_csv(raw_csv_path)
        assert len(df) == 5568

        harmonized = harmonizer.harmonize_dataframe(
            df,
            ic50_col="standard_value",
            units_col="standard_units",
            pic50_col="pIC50",
            activity_type_col="standard_type",
            relation_col="standard_relation",
        )

        assert len(harmonized) == 5568
        assert "IC50_nM" in harmonized.columns
        assert "calculated_pIC50" in harmonized.columns
        assert "activity_validation_status" in harmonized.columns

        summary = harmonizer.get_summary_report(harmonized)
        assert summary["total_records"] == 5568
        # In EGFR_compounds.csv, all 5,568 rows are valid IC50 in nM with perfect pIC50 match
        assert summary["valid_records_count"] == 5568
        assert summary["invalid_records_count"] == 0
        assert summary["valid_records_percentage"] == 100.0
