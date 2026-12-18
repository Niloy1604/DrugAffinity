"""Pydantic Data Contracts for Plan 6.4 Visualization & Calibration Dashboard (v2.1.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class VisualizationConfig(BaseModel):
    """Configuration for headless Matplotlib dashboard generation."""

    output_dir: Path = Field(default=Path("outputs/egfr/visualizations"))
    dpi: int = Field(default=300, ge=72, le=600)
    export_svg: bool = Field(default=False)
    top_k_comparison: int = Field(default=15, ge=1, le=100)
    models_dir: Path = Field(default=Path("models/assessment"))
    outer_test_predictions_path: Path = Field(
        default=Path("data/predictions/egfr/outer_test_predictions.csv")
    )
    outer_test_report_path: Path = Field(
        default=Path("data/predictions/egfr/outer_test_evaluation_report.json")
    )


class ReliabilityBinPoint(BaseModel):
    """Single bin of an explicitly persisted 10-bin reliability curve."""

    bin_index: int
    mean_predicted: float
    fraction_positive: float
    count: int


class CalibrationSummaryRecord(BaseModel):
    """Persisted held_out_test calibration & discrimination summary from *.report.json."""

    endpoint_id: str
    operational_status: str
    is_blocked_audit_only: bool = False
    calibration_method: Optional[str] = None
    ece: Optional[float] = None
    ece_ci_low: Optional[float] = None
    ece_ci_high: Optional[float] = None
    brier_score: Optional[float] = None
    brier_ci_low: Optional[float] = None
    brier_ci_high: Optional[float] = None
    dummy_brier_score: Optional[float] = None
    log_loss: Optional[float] = None
    log_loss_ci_low: Optional[float] = None
    log_loss_ci_high: Optional[float] = None
    roc_auc: Optional[float] = None
    roc_auc_ci_low: Optional[float] = None
    roc_auc_ci_high: Optional[float] = None
    roc_auc_n_valid: Optional[int] = None
    pr_auc: Optional[float] = None
    pr_auc_ci_low: Optional[float] = None
    pr_auc_ci_high: Optional[float] = None
    dummy_pr_auc: Optional[float] = None
    pr_auc_n_valid: Optional[int] = None
    n_test: Optional[int] = None


class RegressionSummaryRecord(BaseModel):
    """Persisted held_out_test regression summary from *.report.json (AqSolDB, Caco2)."""

    endpoint_id: str
    operational_status: str
    units: str
    mae: Optional[float] = None
    mae_ci_low: Optional[float] = None
    mae_ci_high: Optional[float] = None
    dummy_mae: Optional[float] = None
    r2: Optional[float] = None
    r2_ci_low: Optional[float] = None
    r2_ci_high: Optional[float] = None
    spearman_rho: Optional[float] = None
    spearman_ci_low: Optional[float] = None
    spearman_ci_high: Optional[float] = None
    n_valid: Optional[int] = None
    n_test: Optional[int] = None


class FigureArtifact(BaseModel):
    """Metadata and integrity checksum for a generated Matplotlib figure."""

    figure_id: str
    title: str
    file_path: str
    svg_path: Optional[str] = None
    sha256: str
    width_px: int
    height_px: int
    sample_counts: Dict[str, int] = Field(default_factory=dict)
    blockers: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class VisualizationManifest(BaseModel):
    """Canonical manifest written to outputs/egfr/visualizations/visualization_manifest.json."""

    plan_version: str = "DrugAffinity v3.0.0"
    generated_at_utc: str
    preclinical_suitability_status: str = "NOT_ESTIMABLE"
    endpoint_operational_counts: Dict[str, int] = Field(default_factory=dict)
    blockers: List[str] = Field(default_factory=list)
    figures: List[FigureArtifact] = Field(default_factory=list)
