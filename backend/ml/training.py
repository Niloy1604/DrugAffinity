"""
Cross-Validation Training and Progression Benchmarking Engine.

Performs scaffold-aware 5-fold inner cross-validation strictly on the outer training partition:
- Outer test set ($N=1,131$) is strictly locked and unseen.
- Folds operate on the $N=4,432$ outer training records.
- Evaluates model progression: Dummy -> Ridge -> RandomForest -> ExtraTrees -> HistGradientBoosting.
- Conducts sensitivity analyses on Zinc dication artifact and Consensus averaged dataset.
"""

from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union
import numpy as np

from backend.ml.dataset import (
    MLDataset,
    load_primary_ml_dataset,
    load_sensitivity_dataset_with_zinc,
    load_consensus_averaged_dataset,
)
from backend.ml.evaluation import EvaluationMetrics, compute_weighted_metrics
from backend.ml.models import create_model, get_baseline_model_hierarchy

logger = logging.getLogger(__name__)


def _find_repo_root() -> Path:
    cwd = Path.cwd()
    for parent in [cwd] + list(cwd.parents):
        if (parent / "backend").exists() and (parent / "data").exists():
            return parent
    return cwd


def load_inner_cv_folds(
    split_indices_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Load approved outer split and inner CV fold indices from manifest.
    """
    if split_indices_path is None:
        split_indices_path = _find_repo_root() / "data" / "ml" / "egfr" / "scaffold_split_indices.json"
    p = Path(split_indices_path)
    if not p.exists():
        raise FileNotFoundError(f"Split indices file not found at: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Validate that outer test isolation is explicitly documented
    if not data.get("outer_test_isolated_from_inner_cv", False):
        raise ValueError("Split manifest does not guarantee outer-test isolation!")

    return data


def train_and_evaluate_fold(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    struct_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
    struct_val: np.ndarray,
    use_sample_weights: bool = True,
) -> Dict[str, Any]:
    """
    Fit a model on training fold data and evaluate on both train and val folds.
    """
    t0 = time.time()
    if use_sample_weights:
        model.fit(X_train, y_train, sample_weight=w_train)
    else:
        model.fit(X_train, y_train)
    fit_time = time.time() - t0

    # Predictions
    t_pred0 = time.time()
    y_val_pred = model.predict(X_val)
    pred_time = time.time() - t_pred0
    y_train_pred = model.predict(X_train)

    val_metrics = compute_weighted_metrics(
        y_true=y_val,
        y_pred=y_val_pred,
        sample_weight=w_val if use_sample_weights else None,
        structure_hashes=struct_val,
    )

    train_metrics = compute_weighted_metrics(
        y_true=y_train,
        y_pred=y_train_pred,
        sample_weight=w_train if use_sample_weights else None,
        structure_hashes=struct_train,
    )

    return {
        "fit_time_seconds": float(fit_time),
        "pred_time_seconds": float(pred_time),
        "val_metrics": val_metrics.to_dict(),
        "train_metrics": train_metrics.to_dict(),
    }


def run_inner_cv(
    model_factory_or_name: Union[str, Any],
    dataset: MLDataset,
    folds_info: List[Dict[str, Any]],
    use_sample_weights: bool = True,
    random_state: int = 42,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute 5-fold inner cross-validation for a specified model.
    """
    if model_kwargs is None:
        model_kwargs = {}

    if isinstance(model_factory_or_name, str):
        model_name = model_factory_or_name
    else:
        model_name = getattr(model_factory_or_name, "__name__", "custom_model")

    fold_results = []
    val_metric_lists: Dict[str, List[float]] = {}
    train_metric_lists: Dict[str, List[float]] = {}
    fit_times: List[float] = []

    for fold_idx, fold_data in enumerate(folds_info):
        train_idx = np.asarray(fold_data["train_indices"])
        val_idx = np.asarray(fold_data["val_indices"])

        # Instantiate fresh model for each fold
        if isinstance(model_factory_or_name, str):
            model = create_model(model_factory_or_name, random_state=random_state, **model_kwargs)
        else:
            model = model_factory_or_name(random_state=random_state, **model_kwargs)

        res = train_and_evaluate_fold(
            model=model,
            X_train=dataset.X[train_idx],
            y_train=dataset.y[train_idx],
            w_train=dataset.weights[train_idx],
            struct_train=dataset.structure_hashes[train_idx],
            X_val=dataset.X[val_idx],
            y_val=dataset.y[val_idx],
            w_val=dataset.weights[val_idx],
            struct_val=dataset.structure_hashes[val_idx],
            use_sample_weights=use_sample_weights,
        )

        res["fold"] = fold_idx
        res["n_train"] = len(train_idx)
        res["n_val"] = len(val_idx)
        res["val_weight_sum"] = float(np.sum(dataset.weights[val_idx]))
        fold_results.append(res)
        fit_times.append(res["fit_time_seconds"])

        for k, v in res["val_metrics"].items():
            val_metric_lists.setdefault(k, []).append(v)
        for k, v in res["train_metrics"].items():
            train_metric_lists.setdefault(k, []).append(v)

    # Compute mean and std across folds
    mean_val = {k: float(np.mean(vals)) for k, vals in val_metric_lists.items()}
    std_val = {k: float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 for k, vals in val_metric_lists.items()}
    mean_train = {k: float(np.mean(vals)) for k, vals in train_metric_lists.items()}
    std_train = {k: float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 for k, vals in train_metric_lists.items()}

    return {
        "model_name": model_name,
        "n_folds": len(folds_info),
        "mean_fit_time_seconds": float(np.mean(fit_times)),
        "mean_val_metrics": mean_val,
        "std_val_metrics": std_val,
        "mean_train_metrics": mean_train,
        "std_train_metrics": std_train,
        "overfitting_gap_mae_w": float(mean_val["mae_w"] - mean_train["mae_w"]),
        "overfitting_gap_rmse_w": float(mean_val["rmse_w"] - mean_train["rmse_w"]),
        "folds": fold_results,
    }


def run_model_hierarchy_benchmark(
    dataset: Optional[MLDataset] = None,
    split_indices_path: Optional[Union[str, Path]] = None,
    models: Optional[List[str]] = None,
    random_state: int = 42,
    use_sample_weights: bool = True,
) -> Dict[str, Any]:
    """
    Run 5-fold inner cross-validation across the model progression hierarchy.
    """
    if dataset is None:
        dataset = load_primary_ml_dataset()

    split_data = load_inner_cv_folds(split_indices_path)
    inner_folds = split_data["inner_cv_folds"]

    if models is None:
        models = [
            "dummy_mean",
            "dummy_median",
            "ridge",
            "random_forest",
            "extra_trees",
            "hist_gradient_boosting",
        ]

    results: Dict[str, Any] = {
        "dataset_name": dataset.dataset_name,
        "n_samples": dataset.n_samples,
        "weight_sum": dataset.weight_sum,
        "n_features": dataset.n_features,
        "use_sample_weights": use_sample_weights,
        "models": {},
    }

    for model_name in models:
        logger.info(f"Running inner 5-fold CV for {model_name}...")
        t_start = time.time()
        res = run_inner_cv(
            model_factory_or_name=model_name,
            dataset=dataset,
            folds_info=inner_folds,
            use_sample_weights=use_sample_weights,
            random_state=random_state,
        )
        elapsed = time.time() - t_start
        logger.info(f"Finished {model_name} in {elapsed:.1f}s: Val MAE_w = {res['mean_val_metrics']['mae_w']:.4f} +/- {res['std_val_metrics']['mae_w']:.4f}")
        results["models"][model_name] = res

    return results


def run_zinc_sensitivity_benchmark(
    split_indices_path: Optional[Union[str, Path]] = None,
    model_name: str = "random_forest",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate inner CV performance on the Zinc dication sensitivity dataset.
    Zinc dication (index 5563) is added strictly to the training partition.
    Validation sets are identical to the primary dataset.
    """
    zinc_ds = load_sensitivity_dataset_with_zinc()
    split_data = load_inner_cv_folds(split_indices_path)

    # In the zinc dataset, index 5563 is the zinc dication record.
    # We add 5563 to the training indices of all 5 folds.
    zinc_idx = 5563
    zinc_folds = []
    for fld in split_data["inner_cv_folds"]:
        f_copy = {
            "fold": fld["fold"],
            "train_indices": list(fld["train_indices"]) + [zinc_idx],
            "val_indices": list(fld["val_indices"]),
        }
        zinc_folds.append(f_copy)

    res = run_inner_cv(
        model_factory_or_name=model_name,
        dataset=zinc_ds,
        folds_info=zinc_folds,
        use_sample_weights=True,
        random_state=random_state,
    )
    return {
        "sensitivity_type": "zinc_dication_inclusion",
        "dataset_name": "zinc_dication_sensitivity",
        "n_samples": zinc_ds.n_samples,
        "weight_sum": zinc_ds.weight_sum,
        "benchmark": res,
    }


def run_consensus_sensitivity_benchmark(
    split_indices_path: Optional[Union[str, Path]] = None,
    model_name: str = "random_forest",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate inner CV performance on the Consensus averaged sensitivity dataset.
    Each unique structure is a single consensus row.
    Validation sets correspond to the exact same scaffold groups.
    """
    primary_ds = load_primary_ml_dataset()
    cons_ds = load_consensus_averaged_dataset()
    split_data = load_inner_cv_folds(split_indices_path)

    # Map consensus rows by structure hash
    hash_to_cons_idx = {h: idx for idx, h in enumerate(cons_ds.structure_hashes)}

    cons_folds = []
    for fld in split_data["inner_cv_folds"]:
        # Map primary train indices to unique structure hashes, then to consensus indices
        tr_hashes = set(primary_ds.structure_hashes[fld["train_indices"]])
        va_hashes = set(primary_ds.structure_hashes[fld["val_indices"]])

        tr_cons_idx = [hash_to_cons_idx[h] for h in tr_hashes if h in hash_to_cons_idx]
        va_cons_idx = [hash_to_cons_idx[h] for h in va_hashes if h in hash_to_cons_idx]

        cons_folds.append({
            "fold": fld["fold"],
            "train_indices": tr_cons_idx,
            "val_indices": va_cons_idx,
        })

    res = run_inner_cv(
        model_factory_or_name=model_name,
        dataset=cons_ds,
        folds_info=cons_folds,
        use_sample_weights=True,
        random_state=random_state,
    )
    return {
        "sensitivity_type": "consensus_arithmetic_averaging",
        "dataset_name": "consensus_averaged_sensitivity",
        "n_samples": cons_ds.n_samples,
        "weight_sum": cons_ds.weight_sum,
        "benchmark": res,
    }


def save_benchmark_results(results: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """Save benchmark results dictionary to JSON file."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved benchmark results to {p}")
