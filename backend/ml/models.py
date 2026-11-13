"""
Model Progression Hierarchy for Bioactivity Regression.

Defines the progressive model baseline suite:
- Level 0: Dummy Baselines (Mean, Median)
- Level 1: Linear Regularized Baseline (RidgeCV with alpha sweep)
- Level 2: Non-Linear Ensemble Baseline (RandomForestRegressor)
- Level 3: Extremely Randomized Trees Baseline (ExtraTreesRegressor)
- Level 4: Gradient Boosted Trees Baseline (HistGradientBoostingRegressor)
"""

from typing import Any, Dict
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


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
        params = {"alphas": RIDGE_ALPHAS}
        params.update(kwargs)
        return RidgeCV(**params)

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
