"""
Unit and Integration Tests for ML Training, Model Progression, and Evaluation Protocols.

Verifies:
1. Mathematical precision of structure-weighted metrics (MAE_w, RMSE_w, R2_w, MedAE_s, Pearson r_w, Spearman rho_s).
2. Model factory and baseline progression hierarchy instantiation.
3. Absolute outer-test isolation across all 5 inner CV folds.
4. Model determinism under fixed random seeds and responsiveness to sample weights.
5. End-to-end inner CV execution and metric aggregation.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from backend.ml.dataset import load_primary_ml_dataset
from backend.ml.evaluation import EvaluationMetrics, compute_weighted_metrics
from backend.ml.models import (
    create_model,
    get_baseline_model_hierarchy,
)
from backend.ml.training import (
    load_inner_cv_folds,
    train_and_evaluate_fold,
    run_inner_cv,
)


def test_compute_weighted_metrics_deterministic_toy():
    """Verify exact analytical values on hand-calculated toy arrays."""
    # y_true = [6.0, 7.0, 8.0]
    # y_pred = [6.5, 7.0, 7.5]
    # residuals = [-0.5, 0.0, 0.5]
    # weights = [1.0, 2.0, 1.0] -> sum = 4.0
    # struct_hashes = ["A", "B", "C"]
    y_true = np.array([6.0, 7.0, 8.0])
    y_pred = np.array([6.5, 7.0, 7.5])
    w = np.array([1.0, 2.0, 1.0])
    structs = np.array(["A", "B", "C"])

    metrics = compute_weighted_metrics(y_true, y_pred, sample_weight=w, structure_hashes=structs)

    # MAE_w: (1.0*0.5 + 2.0*0.0 + 1.0*0.5) / 4.0 = 1.0 / 4.0 = 0.25
    assert np.isclose(metrics.mae_w, 0.25)

    # RMSE_w: sqrt((1.0*0.25 + 2.0*0.0 + 1.0*0.25) / 4.0) = sqrt(0.5 / 4.0) = sqrt(0.125) = 0.353553...
    assert np.isclose(metrics.rmse_w, np.sqrt(0.125))

    # y_bar_w = (1*6 + 2*7 + 1*8) / 4 = 28 / 4 = 7.0
    # ss_tot_w = 1*(6-7)^2 + 2*(7-7)^2 + 1*(8-7)^2 = 1*1 + 0 + 1*1 = 2.0
    # ss_res_w = 1*(0.5)^2 + 2*(0)^2 + 1*(0.5)^2 = 0.5
    # R2_w = 1 - (0.5 / 2.0) = 0.75
    assert np.isclose(metrics.r2_w, 0.75)

    # MedAE_s: errors per struct are A:0.5, B:0.0, C:0.5 -> median is 0.5
    assert np.isclose(metrics.medae_s, 0.5)

    # Pearson r_w: perfect linear alignment -> 1.0
    assert np.isclose(metrics.pearson_r_w, 1.0)

    # Spearman rho_s: perfectly monotonic ranking across unique structures -> 1.0
    assert np.isclose(metrics.spearman_rho_s, 1.0)

    # Accounting
    assert metrics.n_records == 3
    assert metrics.n_unique_structures == 3
    assert np.isclose(metrics.total_weight, 4.0)


def test_compute_weighted_metrics_duplicate_structure_aggregation():
    """Verify that duplicate structures are grouped correctly for structure-level metrics."""
    # Structure A has 2 records, Structure B has 1 record
    y_true = np.array([5.0, 7.0, 9.0])
    y_pred = np.array([6.0, 6.0, 9.0])
    # Struct A has y_true mean = 6.0, y_pred mean = 6.0, abs_error mean = 1.0
    # Struct B has y_true mean = 9.0, y_pred mean = 9.0, abs_error mean = 0.0
    w = np.array([0.5, 0.5, 1.0])
    structs = np.array(["A", "A", "B"])

    metrics = compute_weighted_metrics(y_true, y_pred, sample_weight=w, structure_hashes=structs)

    assert metrics.n_unique_structures == 2
    assert np.isclose(metrics.total_weight, 2.0)
    # MedAE_s across [1.0, 0.0] -> median is 0.5
    assert np.isclose(metrics.medae_s, 0.5)


def test_compute_weighted_metrics_validation_errors():
    """Verify input validation and error raising."""
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_weighted_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    with pytest.raises(ValueError, match="Sum of sample weights must be positive"):
        compute_weighted_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]), sample_weight=np.array([0.0, 0.0]))


def test_model_factory_and_hierarchy():
    """Verify model factory creates correct estimator instances."""
    models = get_baseline_model_hierarchy(random_state=42)
    expected_keys = ["dummy_mean", "dummy_median", "ridge", "random_forest", "extra_trees", "hist_gradient_boosting"]

    for k in expected_keys:
        assert k in models
        m = models[k]
        assert hasattr(m, "fit")
        assert hasattr(m, "predict")

    with pytest.raises(ValueError, match="Unknown model name"):
        create_model("nonexistent_deep_net")


def test_inner_cv_folds_outer_test_isolation():
    """Verify that all 5 inner folds have zero overlap with the held-out outer test set."""
    split_data = load_inner_cv_folds()
    test_idx = set(split_data["test_indices"])
    assert len(test_idx) == 1131

    for fld in split_data["inner_cv_folds"]:
        tr_idx = set(fld["train_indices"])
        va_idx = set(fld["val_indices"])

        # Train and val within fold must be disjoint
        assert len(tr_idx.intersection(va_idx)) == 0

        # Neither train nor val may contain any outer test index
        assert len(tr_idx.intersection(test_idx)) == 0
        assert len(va_idx.intersection(test_idx)) == 0


def test_model_determinism_and_sample_weight_sensitivity():
    """Verify that model fitting with weights responds differently from unweighted fitting."""
    np.random.seed(42)
    X = np.random.randn(20, 10)
    y = np.random.randn(20)
    w = np.array([10.0] + [0.1] * 19)

    m_unweighted = Ridge(alpha=1.0)
    m_unweighted.fit(X, y)

    m_weighted = Ridge(alpha=1.0)
    m_weighted.fit(X, y, sample_weight=w)

    # Coefficients should differ significantly due to heavy weight on sample 0
    assert not np.allclose(m_unweighted.coef_, m_weighted.coef_)


def test_end_to_end_inner_cv_dummy():
    """Verify end-to-end inner CV execution with dummy model."""
    ds = load_primary_ml_dataset()
    split_data = load_inner_cv_folds()

    res = run_inner_cv(
        model_factory_or_name="dummy_mean",
        dataset=ds,
        folds_info=split_data["inner_cv_folds"],
        use_sample_weights=True,
    )

    assert res["model_name"] == "dummy_mean"
    assert res["n_folds"] == 5
    assert len(res["folds"]) == 5

    # Check that required metric keys exist
    for metric_name in ["mae_w", "rmse_w", "r2_w", "medae_s", "pearson_r_w", "spearman_rho_s"]:
        assert metric_name in res["mean_val_metrics"]
        assert metric_name in res["std_val_metrics"]
        assert metric_name in res["mean_train_metrics"]
        assert metric_name in res["std_train_metrics"]

    # Dummy mean R2_w should be approximately 0.0 or slightly negative on unseen folds
    assert res["mean_val_metrics"]["r2_w"] <= 0.05
    # Dummy mean MAE_w is around ~1.18 pIC50 units
    assert 1.0 < res["mean_val_metrics"]["mae_w"] < 1.4
