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
    scaffold_train: Optional[np.ndarray] = None,
    use_sample_weights: bool = True,
) -> Dict[str, Any]:
    """
    Fit a model on training fold data and evaluate on both train and val folds.
    """
    import inspect

    fit_kwargs = {}
    if use_sample_weights:
        fit_kwargs["sample_weight"] = w_train

    sig = inspect.signature(model.fit)
    if "scaffolds" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        if scaffold_train is not None:
            fit_kwargs["scaffolds"] = scaffold_train
        if struct_train is not None:
            fit_kwargs["structure_hashes"] = struct_train

    t0 = time.time()
    model.fit(X_train, y_train, **fit_kwargs)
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

    res = {
        "fit_time_seconds": float(fit_time),
        "pred_time_seconds": float(pred_time),
        "val_metrics": val_metrics.to_dict(),
        "train_metrics": train_metrics.to_dict(),
    }
    if hasattr(model, "best_alpha_"):
        res["selected_alpha"] = float(model.best_alpha_)
    if hasattr(model, "cv_results_"):
        res["inner_cv_results"] = model.cv_results_
    return res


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
            scaffold_train=dataset.scaffolds[train_idx] if hasattr(dataset, "scaffolds") else None,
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

    res_dict: Dict[str, Any] = {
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
    if any("selected_alpha" in f for f in fold_results):
        res_dict["selected_alphas_by_fold"] = [f["selected_alpha"] for f in fold_results if "selected_alpha" in f]
    return res_dict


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
    Zinc dication (CHEMBL1200679, structure hash 3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b)
    is added strictly to the training partition of each fold.
    Validation sets correspond to the exact primary dataset validation structures.
    """
    primary_ds = load_primary_ml_dataset()
    zinc_ds = load_sensitivity_dataset_with_zinc()
    split_data = load_inner_cv_folds(split_indices_path)

    # Locate zinc record dynamically by verified ChEMBL ID
    zinc_mask = zinc_ds.records_df["molecule_chembl_id"] == "CHEMBL1200679"
    if zinc_mask.sum() != 1:
        raise ValueError(f"Expected exactly 1 zinc record for CHEMBL1200679, found {zinc_mask.sum()}")
    zinc_idx = int(zinc_ds.records_df[zinc_mask].index[0])
    zinc_chembl_id = str(zinc_ds.records_df.iloc[zinc_idx]["molecule_chembl_id"])
    zinc_hash = str(zinc_ds.structure_hashes[zinc_idx])

    expected_hash = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"
    if zinc_hash != expected_hash:
        raise ValueError(f"Zinc structure hash mismatch: got {zinc_hash}, expected {expected_hash}")

    # Map primary dataset indices to zinc_ds indices.
    # Zinc was inserted at index zinc_idx (4063), so indices >= zinc_idx are shifted by +1.
    zinc_folds = []
    for fld in split_data["inner_cv_folds"]:
        mapped_train = [i if i < zinc_idx else i + 1 for i in fld["train_indices"]]
        mapped_val = [i if i < zinc_idx else i + 1 for i in fld["val_indices"]]

        # Verification: ensure all mapped indices have identical structure hashes
        for orig, mapped in zip(fld["train_indices"], mapped_train):
            if primary_ds.structure_hashes[orig] != zinc_ds.structure_hashes[mapped]:
                raise RuntimeError(f"Index mapping structure mismatch in train: {orig} -> {mapped}")
        for orig, mapped in zip(fld["val_indices"], mapped_val):
            if primary_ds.structure_hashes[orig] != zinc_ds.structure_hashes[mapped]:
                raise RuntimeError(f"Index mapping structure mismatch in val: {orig} -> {mapped}")

        # Verification: zinc must NEVER be in validation
        if zinc_idx in mapped_val:
            raise RuntimeError(f"Zinc record {zinc_idx} leaked into validation fold {fld['fold']}!")

        zinc_folds.append({
            "fold": fld["fold"],
            "train_indices": mapped_train + [zinc_idx],
            "val_indices": mapped_val,
        })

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
        "zinc_chembl_id": zinc_chembl_id,
        "zinc_structure_hash": zinc_hash,
        "zinc_dataset_index": zinc_idx,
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

        tr_cons_idx = sorted(hash_to_cons_idx[h] for h in tr_hashes if h in hash_to_cons_idx)
        va_cons_idx = sorted(hash_to_cons_idx[h] for h in va_hashes if h in hash_to_cons_idx)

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
