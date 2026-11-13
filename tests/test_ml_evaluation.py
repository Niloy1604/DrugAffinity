"""
Unit tests for Structure-Weighted Evaluation Protocol, Operational Potency Tiers,
and Scaffold-Grouped Bootstrap Resampling.
"""

import numpy as np
import pytest
from scipy.stats import spearmanr

from backend.ml.evaluation import (
    OperationalPotencyTier,
    assign_potency_tier,
    compute_weighted_metrics,
    compute_scaffold_bootstrap_confidence_intervals,
    compute_residual_diagnostics,
)


def test_operational_potency_tier_assignments():
    """Verify exact numerical boundaries and boundary assignment rules."""
    # Weak: (-inf, 6.0)
    assert assign_potency_tier(5.999) == OperationalPotencyTier.WEAK.value
    assert assign_potency_tier(3.0) == OperationalPotencyTier.WEAK.value

    # Boundary 6.000 maps deterministically to Intermediate
    assert assign_potency_tier(6.000) == OperationalPotencyTier.INTERMEDIATE.value
    assert assign_potency_tier(6.5) == OperationalPotencyTier.INTERMEDIATE.value
    assert assign_potency_tier(7.999) == OperationalPotencyTier.INTERMEDIATE.value

    # Boundary 8.000 maps deterministically to High
    assert assign_potency_tier(8.000) == OperationalPotencyTier.HIGH.value
    assert assign_potency_tier(10.5) == OperationalPotencyTier.HIGH.value


def test_spearman_rank_correlation_handles_tied_ranks():
    """Verify that structure-level Spearman correlation handles tied ranks correctly."""
    # Data with intentional tied ranks
    y_true = np.array([6.0, 6.0, 7.5, 8.0, 8.0])
    y_pred = np.array([5.8, 6.1, 7.3, 8.1, 8.1])
    hashes = np.array(["H1", "H2", "H3", "H4", "H5"])

    metrics = compute_weighted_metrics(y_true, y_pred, structure_hashes=hashes)
    assert np.isfinite(metrics.spearman_rho_s)
    assert metrics.spearman_rho_s > 0.8

    # Compare directly with scipy.stats.spearmanr on mean values
    res = spearmanr(y_true, y_pred)
    assert np.isclose(metrics.spearman_rho_s, res.statistic)


def test_scaffold_bootstrap_confidence_intervals_valid_proportion():
    """Verify scaffold-grouped bootstrap resampling and valid-replicate acceptance rule."""
    n_samples = 40
    rng = np.random.default_rng(42)

    # 8 scaffold clusters, 5 compounds each
    scaffolds = np.repeat([f"SCAF_{i}" for i in range(8)], 5)
    hashes = np.array([f"STRUCT_{i}" for i in range(n_samples)])
    y_true = rng.normal(7.0, 1.2, size=n_samples)
    y_pred = y_true + rng.normal(0.0, 0.4, size=n_samples)
    weights = np.ones(n_samples)

    report = compute_scaffold_bootstrap_confidence_intervals(
        y_true=y_true,
        y_pred=y_pred,
        scaffolds=scaffolds,
        sample_weight=weights,
        structure_hashes=hashes,
        n_replicates=100,
        random_state=42,
        min_valid_proportion=0.95,
    )

    assert report.n_scaffold_clusters == 8
    assert report.n_replicates_requested == 100
    assert report.minimum_valid_proportion == 0.95

    # Check MAE_w summary
    mae_sum = report.mae_w
    assert mae_sum.is_available is True
    assert mae_sum.ci_lower is not None and mae_sum.ci_upper is not None
    assert mae_sum.ci_lower < mae_sum.point_estimate < mae_sum.ci_upper
    assert mae_sum.n_valid >= 95
    assert mae_sum.n_invalid <= 5


def test_scaffold_bootstrap_degeneracy_handling():
    """Verify that when valid replicates fall below min_valid_proportion, CI is reported UNAVAILABLE."""
    # Degenerate case: all targets identical, so R2 and Spearman are undefined
    n_samples = 10
    scaffolds = np.repeat(["SCAF_0", "SCAF_1"], 5)
    y_true = np.full(n_samples, 7.0)  # zero variance
    y_pred = np.full(n_samples, 7.0)
    weights = np.ones(n_samples)

    report = compute_scaffold_bootstrap_confidence_intervals(
        y_true=y_true,
        y_pred=y_pred,
        scaffolds=scaffolds,
        sample_weight=weights,
        n_replicates=50,
        min_valid_proportion=0.95,
    )

    # R2 and Spearman must be UNAVAILABLE due to zero variance
    assert report.r2_w.is_available is False
    assert report.r2_w.ci_lower is None
    assert "UNAVAILABLE" in report.r2_w.status_message


def test_residual_diagnostics_breakdown():
    """Verify residual diagnostics across operational potency tiers."""
    y_true = np.array([5.5, 6.5, 8.5, 7.0])
    y_pred = np.array([5.3, 6.8, 8.2, 7.1])
    weights = np.array([1.0, 1.0, 1.0, 1.0])

    diag = compute_residual_diagnostics(y_true, y_pred, sample_weight=weights)
    assert "overall" in diag
    assert "operational_potency_tiers" in diag
    tiers = diag["operational_potency_tiers"]

    assert OperationalPotencyTier.WEAK.value in tiers
    assert OperationalPotencyTier.INTERMEDIATE.value in tiers
    assert OperationalPotencyTier.HIGH.value in tiers

    assert tiers[OperationalPotencyTier.WEAK.value]["n_records"] == 1
    assert tiers[OperationalPotencyTier.INTERMEDIATE.value]["n_records"] == 2
    assert tiers[OperationalPotencyTier.HIGH.value]["n_records"] == 1
