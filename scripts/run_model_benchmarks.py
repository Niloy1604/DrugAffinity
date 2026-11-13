"""
CLI runner for Model Progression Hierarchy Benchmarking & Sensitivity Analyses.

Executes:
1. 5-Fold inner cross-validation on the outer training set across the model progression hierarchy:
   - Level 0: Dummy Mean, Dummy Median
   - Level 1: RidgeCV
   - Level 2: RandomForestRegressor
   - Level 3: ExtraTreesRegressor
   - Level 4: HistGradientBoostingRegressor
2. Sensitivity Analysis: Zinc dication artifact inclusion
3. Sensitivity Analysis: Consensus arithmetic averaging
4. Persists results to data/ml/egfr/model_benchmarks_cv.json
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.ml.dataset import load_primary_ml_dataset
from backend.ml.training import (
    run_model_hierarchy_benchmark,
    run_zinc_sensitivity_benchmark,
    run_consensus_sensitivity_benchmark,
    save_benchmark_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_model_benchmarks")


def main():
    parser = argparse.ArgumentParser(description="Run EGFR ML Baseline Model Benchmarking")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dummy_mean", "dummy_median", "ridge", "random_forest", "extra_trees", "hist_gradient_boosting"],
        help="List of model keys to benchmark",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(repo_root / "data" / "ml" / "egfr" / "model_benchmarks_cv.json"),
        help="Path to save benchmark JSON results",
    )
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Skip sensitivity analyses (Zinc and Consensus)",
    )
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("STARTING EGFR BIOACTIVITY MODEL BENCHMARKING (PLAN 4.3)")
    logger.info("=" * 70)

    dataset = load_primary_ml_dataset()
    logger.info(f"Loaded primary dataset: {dataset.n_samples} records, {dataset.n_features} features, total weight {dataset.weight_sum:.1f}")

    # 1. Main Hierarchy Benchmark
    t0 = time.time()
    main_benchmark = run_model_hierarchy_benchmark(
        dataset=dataset,
        models=args.models,
        random_state=42,
        use_sample_weights=True,
    )
    logger.info(f"Main hierarchy inner CV benchmark completed in {time.time() - t0:.1f}s")

    # 2. Sensitivity Analyses
    zinc_results = None
    consensus_results = None
    if not args.skip_sensitivity:
        logger.info("\n--- Running Sensitivity Analysis: Zinc Dication Artifact ---")
        t_zinc = time.time()
        zinc_results = run_zinc_sensitivity_benchmark(model_name="random_forest", random_state=42)
        logger.info(f"Zinc sensitivity benchmark completed in {time.time() - t_zinc:.1f}s")

        logger.info("\n--- Running Sensitivity Analysis: Consensus Arithmetic Averaging ---")
        t_cons = time.time()
        consensus_results = run_consensus_sensitivity_benchmark(model_name="random_forest", random_state=42)
        logger.info(f"Consensus sensitivity benchmark completed in {time.time() - t_cons:.1f}s")

    combined_results = {
        "metadata": {
            "target": "EGFR (UniProt P00533, ChEMBL CHEMBL203)",
            "outer_test_isolated": True,
            "outer_test_records_locked": 1131,
            "outer_test_structures_locked": 1105,
            "outer_test_scaffolds_locked": 238,
            "evaluation_protocol": "5-Fold Inner Scaffold Cross-Validation on Outer Training Partition",
            "primary_metric": "Structure-Weighted Mean Absolute Error (MAE_w)",
            "log_units": "pIC50",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "main_benchmark": main_benchmark,
        "sensitivity_zinc": zinc_results,
        "sensitivity_consensus": consensus_results,
    }

    save_benchmark_results(combined_results, args.output)

    # Print Summary Table
    print("\n" + "=" * 90)
    print("5-FOLD INNER CROSS-VALIDATION MODEL PROGRESSION SUMMARY (OUTER TRAIN PARTITION)")
    print("=" * 90)
    print(f"{'Model':<24} | {'Val MAE_w':<16} | {'Val RMSE_w':<16} | {'Val R2_w':<14} | {'Val rho_s':<14} | {'Fit Time (s)':<12}")
    print("-" * 90)

    for m_name, m_res in main_benchmark["models"].items():
        mv = m_res["mean_val_metrics"]
        sv = m_res["std_val_metrics"]
        mae_str = f"{mv['mae_w']:.4f} +/- {sv['mae_w']:.4f}"
        rmse_str = f"{mv['rmse_w']:.4f} +/- {sv['rmse_w']:.4f}"
        r2_str = f"{mv['r2_w']:.4f} +/- {sv['r2_w']:.4f}"
        rho_str = f"{mv['spearman_rho_s']:.4f} +/- {sv['spearman_rho_s']:.4f}"
        fit_t = f"{m_res['mean_fit_time_seconds']:.2f}s"
        print(f"{m_name:<24} | {mae_str:<16} | {rmse_str:<16} | {r2_str:<14} | {rho_str:<14} | {fit_t:<12}")

    print("=" * 90)

    if zinc_results and consensus_results:
        rf_primary = main_benchmark["models"].get("random_forest")
        if rf_primary:
            rf_zinc = zinc_results["benchmark"]
            rf_cons = consensus_results["benchmark"]
            print("\n" + "=" * 90)
            print("SENSITIVITY ANALYSIS COMPARISON (Random Forest Regressor, 100 Trees)")
            print("=" * 90)
            print(f"{'Condition':<30} | {'Val MAE_w':<16} | {'Val RMSE_w':<16} | {'Val R2_w':<14} | {'Val rho_s':<14}")
            print("-" * 90)

            for cond_name, bmk in [
                ("Primary (Structure-Weighted)", rf_primary),
                ("Zinc Sensitivity (+CHEMBL1201219)", rf_zinc),
                ("Consensus Averaged Sensitivity", rf_cons),
            ]:
                mv = bmk["mean_val_metrics"]
                sv = bmk["std_val_metrics"]
                mae_str = f"{mv['mae_w']:.4f} +/- {sv['mae_w']:.4f}"
                rmse_str = f"{mv['rmse_w']:.4f} +/- {sv['rmse_w']:.4f}"
                r2_str = f"{mv['r2_w']:.4f} +/- {sv['r2_w']:.4f}"
                rho_str = f"{mv['spearman_rho_s']:.4f} +/- {sv['spearman_rho_s']:.4f}"
                print(f"{cond_name:<30} | {mae_str:<16} | {rmse_str:<16} | {r2_str:<14} | {rho_str:<14}")
            print("=" * 90)


if __name__ == "__main__":
    main()
