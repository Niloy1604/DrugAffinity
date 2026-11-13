"""
Model Progression Hierarchy for Bioactivity Regression.

Defines the progressive model baseline suite:
- Level 0: Dummy Baselines (Mean, Median)
- Level 1: Linear Regularized Baseline (RidgeCV with alpha sweep)
- Level 2: Non-Linear Ensemble Baseline (RandomForestRegressor)
- Level 3: Extremely Randomized Trees Baseline (ExtraTreesRegressor)
- Level 4: Gradient Boosted Trees Baseline (HistGradientBoostingRegressor)
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from backend.ml.scaffold import ScaffoldGroupKFold

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


class ScaffoldRidgeCV(BaseEstimator, RegressorMixin):
    """
    Ridge Regressor with scaffold-aware internal hyperparameter selection.

    Evaluates candidate alphas across a 3-fold ScaffoldGroupKFold strictly on the
    provided training subset, ensuring zero scaffold and zero structure leakage
    during hyperparameter selection.

    Tie-breaking rule: If candidate scores are identical within 1e-9, selects the smaller alpha.
    """

    def __init__(
        self,
        alphas: Tuple[float, ...] = RIDGE_ALPHAS,
        n_inner_splits: int = 3,
        scoring: str = "neg_mean_absolute_error",
        random_state: int = 42,
    ) -> None:
        self.alphas = tuple(alphas)
        self.n_inner_splits = n_inner_splits
        self.scoring = scoring
        self.random_state = random_state
        self.best_alpha_: Optional[float] = None
        self.cv_results_: Optional[Dict[str, Any]] = None
        self.fitted_model_: Optional[Ridge] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        scaffolds: Optional[np.ndarray] = None,
        structure_hashes: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> "ScaffoldRidgeCV":
        # Resolve scaffold groups
        scaf_arr = scaffolds if scaffolds is not None else groups
        if scaf_arr is None:
            raise ValueError(
                "ScaffoldRidgeCV requires scaffold groups for scaffold-aware alpha selection. "
                "Pass 'groups' or 'scaffolds' to fit()."
            )

        X_arr = np.asarray(X)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)
        w_arr = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        scaf_arr = np.asarray(scaf_arr)

        splitter = ScaffoldGroupKFold(
            n_splits=self.n_inner_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        splits = list(
            splitter.split(
                X_arr,
                y_arr,
                groups=scaf_arr,
                sample_weight=w_arr,
                structure_hashes=structure_hashes,
            )
        )

        alpha_scores: Dict[float, List[float]] = {a: [] for a in self.alphas}

        for alpha in self.alphas:
            for in_tr, in_va in splits:
                m = Ridge(alpha=alpha, random_state=self.random_state)
                m.fit(X_arr[in_tr], y_arr[in_tr], sample_weight=w_arr[in_tr])
                preds = m.predict(X_arr[in_va])
                w_va = w_arr[in_va]
                w_sum = float(np.sum(w_va))
                diff = y_arr[in_va] - preds

                if self.scoring == "neg_mean_absolute_error":
                    # Negative weighted MAE (higher is better)
                    mae_w = float(np.sum(w_va * np.abs(diff)) / w_sum)
                    alpha_scores[alpha].append(-mae_w)
                elif self.scoring == "neg_mean_squared_error":
                    # Negative weighted MSE (higher is better)
                    mse_w = float(np.sum(w_va * (diff ** 2)) / w_sum)
                    alpha_scores[alpha].append(-mse_w)
                else:
                    raise ValueError(f"Unsupported scoring metric: {self.scoring}")

        # Mean score per alpha across inner folds
        mean_scores = {a: float(np.mean(alpha_scores[a])) for a in self.alphas}

        # Deterministic selection: highest score, tie-breaking by smaller alpha
        sorted_candidates = sorted(
            self.alphas,
            key=lambda a: (-mean_scores[a], a),
        )
        self.best_alpha_ = float(sorted_candidates[0])
        self.cv_results_ = {
            "mean_scores": mean_scores,
            "alpha_scores": {a: [float(v) for v in scores] for a, scores in alpha_scores.items()},
            "scoring": self.scoring,
            "best_alpha": self.best_alpha_,
        }

        # Refit best alpha on the full training set
        self.fitted_model_ = Ridge(alpha=self.best_alpha_, random_state=self.random_state)
        self.fitted_model_.fit(X_arr, y_arr, sample_weight=w_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.fitted_model_ is None:
            raise RuntimeError("ScaffoldRidgeCV must be fitted before predict.")
        return self.fitted_model_.predict(X)


def create_model(name: str, random_state: int = 42, **kwargs: Any) -> BaseEstimator:
    """
    Factory creating a regressor instance by key name.

    Args:
        name: Name of model in registry.
        random_state: Seed for stochastic estimators.
        **kwargs: Overrides for estimator hyper-parameters.

    Returns:
        Configured scikit-learn regressor.
    """
    canonical_name = name.lower().strip()

    if canonical_name in ("dummy_mean", "dummy"):
        params = {"strategy": "mean"}
        params.update(kwargs)
        return DummyRegressor(**params)

    if canonical_name == "dummy_median":
        params = {"strategy": "median"}
        params.update(kwargs)
        return DummyRegressor(**params)

    if canonical_name == "ridge":
        params = {
            "alphas": RIDGE_ALPHAS,
            "random_state": random_state,
        }
        params.update(kwargs)
        return ScaffoldRidgeCV(**params)

    if canonical_name in ("random_forest", "rf"):
        params = {
            "n_estimators": 100,
            "random_state": random_state,
            "n_jobs": -1,
        }
        params.update(kwargs)
        return RandomForestRegressor(**params)

    if canonical_name in ("extra_trees", "et"):
        params = {
            "n_estimators": 100,
            "random_state": random_state,
            "n_jobs": -1,
        }
        params.update(kwargs)
        return ExtraTreesRegressor(**params)

    if canonical_name in ("hist_gradient_boosting", "hgb", "gradient_boosting"):
        params = {
            "max_iter": 100,
            "random_state": random_state,
        }
        params.update(kwargs)
        return HistGradientBoostingRegressor(**params)

    raise ValueError(
        f"Unknown model name '{name}'. Supported models: "
        "'dummy_mean', 'dummy_median', 'ridge', 'random_forest', "
        "'extra_trees', 'hist_gradient_boosting'."
    )


def get_baseline_model_hierarchy(random_state: int = 42) -> Dict[str, BaseEstimator]:
    """
    Return an ordered dictionary of the full baseline model hierarchy.

    Args:
        random_state: Seed for reproducibility across estimators.

    Returns:
        Dict mapping display/key name to estimator instance.
    """
    return {
        "dummy_mean": create_model("dummy_mean"),
        "dummy_median": create_model("dummy_median"),
        "ridge": create_model("ridge"),
        "random_forest": create_model("random_forest", random_state=random_state),
        "extra_trees": create_model("extra_trees", random_state=random_state),
        "hist_gradient_boosting": create_model("hist_gradient_boosting", random_state=random_state),
    }
