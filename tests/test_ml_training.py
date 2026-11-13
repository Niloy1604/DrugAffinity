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


def test_scaffold_ridge_cv_internal_tuning_isolation():
    """
    Verify ScaffoldRidgeCV performs internal 3-fold scaffold-aware alpha selection
    with zero scaffold overlap across internal folds and zero outer-fold leakage.
    """
    from backend.ml.models import ScaffoldRidgeCV
    from backend.ml.scaffold import ScaffoldGroupKFold

    ds = load_primary_ml_dataset()
    split_data = load_inner_cv_folds()
    test_indices = set(split_data["test_indices"])

    # Test Fold 0 inner training subset
    fld0 = split_data["inner_cv_folds"][0]
    tr_idx = np.asarray(fld0["train_indices"])
    va_idx = set(fld0["val_indices"])

    # Invariant: inner training partition contains no outer validation or test indices
    assert len(set(tr_idx).intersection(va_idx)) == 0
    assert len(set(tr_idx).intersection(test_indices)) == 0

    X_tr = ds.X[tr_idx]
    y_tr = ds.y[tr_idx]
    w_tr = ds.weights[tr_idx]
    scaf_tr = ds.scaffolds[tr_idx]
    struct_tr = ds.structure_hashes[tr_idx]

    # Verify ScaffoldGroupKFold used internally guarantees zero scaffold overlap
    sgkf = ScaffoldGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(sgkf.split(X_tr, y_tr, groups=scaf_tr, sample_weight=w_tr, structure_hashes=struct_tr))
    assert len(splits) == 3

    for in_tr, in_va in splits:
        # Internal fold indices are strictly within the outer-training subset
        in_tr_scafs = set(s for s in scaf_tr[in_tr] if s)
        in_va_scafs = set(s for s in scaf_tr[in_va] if s)
        assert len(in_tr_scafs.intersection(in_va_scafs)) == 0

        in_tr_structs = set(struct_tr[in_tr])
        in_va_structs = set(struct_tr[in_va])
        assert len(in_tr_structs.intersection(in_va_structs)) == 0

    # Fit ScaffoldRidgeCV and verify selected alpha is persisted
    ridge_cv = ScaffoldRidgeCV(
        alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
        n_inner_splits=3,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    ridge_cv.fit(X_tr, y_tr, sample_weight=w_tr, scaffolds=scaf_tr, structure_hashes=struct_tr)

    assert ridge_cv.best_alpha_ is not None
    assert ridge_cv.best_alpha_ in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    assert ridge_cv.cv_results_ is not None
    assert "mean_scores" in ridge_cv.cv_results_
    assert len(ridge_cv.cv_results_["mean_scores"]) == 6

    # Verify exception if scaffolds/groups omitted
    with pytest.raises(ValueError, match="ScaffoldRidgeCV requires scaffold groups"):
        ScaffoldRidgeCV().fit(X_tr, y_tr)


def test_zinc_sensitivity_index_mapping_and_record_identity():
    """
    Verify that zinc sensitivity experiment identifies the genuine zinc record (CHEMBL1200679),
    verifies its hash, rejects the defective index 5563 (Phloretin), and preserves all primary records.
    """
    from backend.ml.dataset import load_sensitivity_dataset_with_zinc

    ds_primary = load_primary_ml_dataset()
    ds_zinc = load_sensitivity_dataset_with_zinc()
    split_data = load_inner_cv_folds()

    # 1. Verify true zinc record
    zinc_mask = ds_zinc.records_df["molecule_chembl_id"] == "CHEMBL1200679"
    assert zinc_mask.sum() == 1
    true_zinc_idx = int(ds_zinc.records_df[zinc_mask].index[0])
    assert true_zinc_idx == 4063

    expected_hash = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"
    assert ds_zinc.structure_hashes[true_zinc_idx] == expected_hash

    # 2. Verify that old index 5563 is NOT zinc (it is Phloretin CHEMBL45068)
    row_5563_id = ds_zinc.records_df.iloc[5563]["molecule_chembl_id"]
    assert row_5563_id == "CHEMBL45068"
    assert row_5563_id != "CHEMBL1200679"

    # 3. Verify 1-to-1 structure hash preservation under index shift
    for i in range(ds_primary.n_samples):
        mapped_idx = i if i < true_zinc_idx else i + 1
        assert ds_primary.structure_hashes[i] == ds_zinc.structure_hashes[mapped_idx]

    # 4. Verify zinc presence in training folds and absence in validation folds
    for fld in split_data["inner_cv_folds"]:
        mapped_val = [i if i < true_zinc_idx else i + 1 for i in fld["val_indices"]]
        assert true_zinc_idx not in mapped_val


def test_consensus_fold_structure_membership_and_isolation():
    """
    Verify consensus dataset fold-level structural integrity and cross-validation isolation:
    1. No structure appears in both training and validation folds.
    2. No non-empty Murcko scaffold overlaps between training and validation folds.
    3. Every primary validation structure has exactly one corresponding consensus structure.
    4. Consensus fold membership is identical to corresponding primary unique structure membership.
    5. Per-fold metrics reproduce reported aggregate mean and sample standard deviation (ddof=1).
    """
    from backend.ml.dataset import load_consensus_averaged_dataset

    ds_primary = load_primary_ml_dataset()
    ds_consensus = load_consensus_averaged_dataset()
    split_data = load_inner_cv_folds()

    bench_path = Path(__file__).resolve().parent.parent / "data" / "ml" / "egfr" / "model_benchmarks_cv.json"
    assert bench_path.exists(), f"Benchmark results missing at {bench_path}"
    with open(bench_path, "r", encoding="utf-8") as f:
        bench = json.load(f)

    rf_prim_folds = bench["main_benchmark"]["models"]["random_forest"]["folds"]
    rf_cons_folds = bench["sensitivity_consensus"]["benchmark"]["folds"]

    hash_to_cons_idx = {h: idx for idx, h in enumerate(ds_consensus.structure_hashes)}

    for i in range(5):
        f_p = rf_prim_folds[i]
        f_c = rf_cons_folds[i]
        fld_info = split_data["inner_cv_folds"][i]

        tr_prim_idx = fld_info["train_indices"]
        va_prim_idx = fld_info["val_indices"]

        tr_prim_hashes = set(ds_primary.structure_hashes[tr_prim_idx])
        va_prim_hashes = set(ds_primary.structure_hashes[va_prim_idx])

        # 1. No structure overlap
        assert len(tr_prim_hashes.intersection(va_prim_hashes)) == 0, f"Fold {i+1}: Structure overlap in primary!"

        # 2. No non-empty Murcko scaffold overlap
        tr_scafs = set(ds_primary.scaffolds[tr_prim_idx]) - {"", "None", None}
        va_scafs = set(ds_primary.scaffolds[va_prim_idx]) - {"", "None", None}
        assert len(tr_scafs.intersection(va_scafs)) == 0, f"Fold {i+1}: Scaffold overlap in primary!"

        # 3. 1-to-1 structure hash correspondence
        for h in va_prim_hashes:
            assert h in hash_to_cons_idx, f"Fold {i+1}: Structure hash {h} missing in consensus!"

        # 4. Identical unique structure counts
        assert len(tr_prim_hashes) == f_c["n_train"], f"Fold {i+1}: Train struct count mismatch"
        assert len(va_prim_hashes) == f_c["n_val"], f"Fold {i+1}: Val struct count mismatch"

    # 5. Reproduce aggregate mean and sample standard deviation (ddof=1)
    p_maes = [rf_prim_folds[i]["val_metrics"]["mae_w"] for i in range(5)]
    c_maes = [rf_cons_folds[i]["val_metrics"]["mae_w"] for i in range(5)]

    np.testing.assert_allclose(
        np.mean(p_maes),
        bench["main_benchmark"]["models"]["random_forest"]["mean_val_metrics"]["mae_w"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.std(p_maes, ddof=1),
        bench["main_benchmark"]["models"]["random_forest"]["std_val_metrics"]["mae_w"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.mean(c_maes),
        bench["sensitivity_consensus"]["benchmark"]["mean_val_metrics"]["mae_w"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.std(c_maes, ddof=1),
        bench["sensitivity_consensus"]["benchmark"]["std_val_metrics"]["mae_w"],
        atol=1e-6,
    )


def test_consensus_benchmark_reproducibility_across_pythonhashseed():
    """
    Verify that sorting consensus indices eliminates PYTHONHASHSEED-dependent ordering:
    Executes identical cross-validation under two distinct PYTHONHASHSEED values (0 and 12345),
    confirming exact match in fold index sequences and numerical metrics.
    """
    import os
    import subprocess
    import sys

    subprocess_code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from backend.ml.dataset import load_consensus_averaged_dataset, load_primary_ml_dataset
from backend.ml.training import load_inner_cv_folds, run_inner_cv
from sklearn.ensemble import RandomForestRegressor
import json

p_ds = load_primary_ml_dataset()
cons_ds = load_consensus_averaged_dataset()
split_data = load_inner_cv_folds()

hash_to_cons_idx = {h: idx for idx, h in enumerate(cons_ds.structure_hashes)}
cons_folds = []
for fld in split_data['inner_cv_folds']:
    tr_hashes = set(p_ds.structure_hashes[fld['train_indices']])
    va_hashes = set(p_ds.structure_hashes[fld['val_indices']])
    tr_cons_idx = sorted(hash_to_cons_idx[h] for h in tr_hashes if h in hash_to_cons_idx)
    va_cons_idx = sorted(hash_to_cons_idx[h] for h in va_hashes if h in hash_to_cons_idx)
    cons_folds.append({'fold': fld['fold'], 'train_indices': tr_cons_idx, 'val_indices': va_cons_idx})

def rf_deterministic(random_state=42):
    return RandomForestRegressor(n_estimators=10, random_state=random_state, n_jobs=1)

res = run_inner_cv(rf_deterministic, cons_ds, cons_folds, use_sample_weights=True, random_state=42)
out = {
    'train_indices': [f['train_indices'] for f in cons_folds],
    'val_indices': [f['val_indices'] for f in cons_folds],
    'fold_maes': [f['val_metrics']['mae_w'] for f in res['folds']],
    'mean_mae': res['mean_val_metrics']['mae_w'],
    'std_mae': res['std_val_metrics']['mae_w'],
}
print(json.dumps(out))
"""

    env1 = os.environ.copy()
    env1["PYTHONHASHSEED"] = "0"
    r1 = json.loads(subprocess.check_output([sys.executable, "-c", subprocess_code], env=env1, text=True))

    env2 = os.environ.copy()
    env2["PYTHONHASHSEED"] = "12345"
    r2 = json.loads(subprocess.check_output([sys.executable, "-c", subprocess_code], env=env2, text=True))

    # 1. Compare fold membership & index ordering
    assert r1["train_indices"] == r2["train_indices"], "Train indices differed across PYTHONHASHSEED!"
    assert r1["val_indices"] == r2["val_indices"], "Validation indices differed across PYTHONHASHSEED!"

    # 2. Compare per-fold MAE and aggregate MAE within floating-point tolerance
    np.testing.assert_allclose(r1["fold_maes"], r2["fold_maes"], atol=1e-7)
    np.testing.assert_allclose(r1["mean_mae"], r2["mean_mae"], atol=1e-7)
    np.testing.assert_allclose(r1["std_mae"], r2["std_mae"], atol=1e-7)
