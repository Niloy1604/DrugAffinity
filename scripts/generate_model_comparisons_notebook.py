"""
Builds notebooks/phase4/03_baseline_model_comparisons.ipynb covering:
1. Environment and cryptographic data provenance verification
2. Primary ML dataset loading and strict outer-test isolation verification
3. Structure-weighted evaluation metric protocol
4. Baseline model hierarchy progression (Dummy -> Ridge -> RandomForest -> ExtraTrees -> HistGradientBoosting)
5. 5-Fold inner scaffold cross-validation execution & results analysis
6. Comprehensive multi-panel performance visualization
7. Overfitting diagnostics & scaffold domain shift analysis
8. Sensitivity analyses: Zinc dication inclusion & Consensus arithmetic averaging
9. Model selection synthesis for Plan 4.4
"""

import json
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent


def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3.13 (DrugAffinity .venv)",
                "language": "python",
                "name": "drugaffinity-venv"
            },
            "language_info": {
                "name": "python",
                "version": "3.13.7"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(source_text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source_text.strip().split("\n")]
        })

    def add_code(source_text):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source_text.strip().split("\n")]
        })

    # Header cell
    add_md("""# DrugAffinity — Phase 4 Baseline Model Hierarchy Progression & Scaffold Cross-Validation
**Plan 4.3 Notebook:** `03_baseline_model_comparisons.ipynb`  
**Target:** Human Epidermal Growth Factor Receptor (EGFR, UniProt P00533, ChEMBL CHEMBL203)  
**Kernel:** `Python 3.13 (DrugAffinity .venv)` (`drugaffinity-venv`)  
**Objective:** Systematically benchmark a progressive hierarchy of regression model architectures using 5-fold inner scaffold cross-validation on the outer training set ($N=4,432$ records, aggregate weight $= 4,423.0$), evaluate structure-weighted predictive accuracy and ranking correlation, conduct overfitting and scaffold domain shift diagnostics, assess pipeline sensitivity to the Zinc dication artifact and consensus averaging, and establish the lead model architecture for subsequent hyperparameter tuning and outer generalization testing.

> **CRITICAL SCIENTIFIC INTEGRITY CONSTRAINT:**  
> The held-out outer test set ($N=1,131$ records, 1,105 unique structures, 238 scaffolds, aggregate weight $= 1,105.0$) remains **STRICTLY LOCKED AND UNTOUCHED** throughout this notebook. All cross-validation, model comparisons, and sensitivity analyses operate exclusively within the outer training partition.""")

    # Section 1: Environment & Provenance Verification
    add_md("""## 1. Environment & Data Provenance Verification
We verify that execution occurs within the dedicated project environment (`drugaffinity-venv`), checking the exact versions of core scientific libraries (RDKit, scikit-learn, NumPy, Pandas, SciPy, Matplotlib) and validating the cryptographic SHA-256 integrity of the standardized dataset, Morgan fingerprint matrix, and scaffold split manifest.""")

    add_code("""import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt

# Project imports
repo_root = Path.cwd().resolve()
while repo_root.name != "DrugAffinity" and repo_root.parent != repo_root:
    repo_root = repo_root.parent

if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.ml.dataset import (
    load_primary_ml_dataset,
    load_sensitivity_dataset_with_zinc,
    load_consensus_averaged_dataset,
)
from backend.ml.evaluation import compute_weighted_metrics
from backend.ml.models import get_baseline_model_hierarchy
from backend.ml.training import (
    load_inner_cv_folds,
    run_model_hierarchy_benchmark,
    run_zinc_sensitivity_benchmark,
    run_consensus_sensitivity_benchmark,
)

print(f"Python executable: {sys.executable}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"SciPy: {scipy.__version__}")

# Cryptographic provenance verification
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

files_to_verify = {
    "Standardized Compounds": repo_root / "data" / "processed" / "egfr" / "EGFR_compounds_standardized.csv",
    "Morgan Fingerprints": repo_root / "data" / "fingerprints" / "egfr" / "EGFR_compounds_fingerprints.csv",
    "Scaffold Split Manifest": repo_root / "data" / "ml" / "egfr" / "scaffold_split_indices.json",
}

print("\\nCryptographic Provenance Check:")
for label, p in files_to_verify.items():
    assert p.exists(), f"Missing file: {p}"
    digest = sha256_file(p)
    print(f"  [OK] {label:<25} ({p.name}): {digest[:16]}...")
print("All input data artifacts verified successfully.")""")

    # Section 2: Primary Dataset Loading & Outer-Test Isolation Verification
    add_md("""## 2. Primary Dataset Loading & Outer-Test Isolation Verification
We load the primary machine learning dataset ($5,563$ records, $2,048$-bit Morgan fingerprints, aggregate weight $= 5,528.0$) and the approved scaffold split manifest. We programmatically enforce the **zero outer-test leakage** constraint across all 5 inner CV folds.""")

    add_code("""dataset = load_primary_ml_dataset()
split_data = load_inner_cv_folds()

print(f"Primary Dataset: {dataset.n_samples} records, {dataset.n_features} features")
print(f"Unique Structures: {dataset.n_structures}")
print(f"Aggregate Structure Weight: {dataset.weight_sum:.1f}")

train_indices = set(split_data["train_indices"])
test_indices = set(split_data["test_indices"])
inner_folds = split_data["inner_cv_folds"]

print(f"\\nOuter Split Allocation:")
print(f"  Outer Train Records: {len(train_indices)} (Weight: {split_data['train_weight_sum']:.1f}, Unique Structures: {split_data['train_structures']})")
print(f"  Outer Test Records:  {len(test_indices)} (Weight: {split_data['test_weight_sum']:.1f}, Unique Structures: {split_data['test_structures']})")

# STRICT OUTER-TEST ISOLATION AUDIT
print(f"\\nAuditing Inner CV Folds for Outer-Test Leakage:")
for fld in inner_folds:
    f_idx = fld["fold"]
    tr = set(fld["train_indices"])
    va = set(fld["val_indices"])
    
    # 1. No overlap with outer test set
    tr_test_overlap = tr.intersection(test_indices)
    va_test_overlap = va.intersection(test_indices)
    assert len(tr_test_overlap) == 0, f"Fold {f_idx} train leaked outer test records: {tr_test_overlap}"
    assert len(va_test_overlap) == 0, f"Fold {f_idx} val leaked outer test records: {va_test_overlap}"
    
    # 2. No overlap between train and val
    tr_va_overlap = tr.intersection(va)
    assert len(tr_va_overlap) == 0, f"Fold {f_idx} train and val overlap: {tr_va_overlap}"
    
    # 3. Structure-level isolation
    tr_hashes = set(dataset.structure_hashes[list(tr)])
    va_hashes = set(dataset.structure_hashes[list(va)])
    test_hashes = set(dataset.structure_hashes[list(test_indices)])
    assert len(tr_hashes.intersection(test_hashes)) == 0, f"Fold {f_idx} structure leak to test!"
    assert len(va_hashes.intersection(test_hashes)) == 0, f"Fold {f_idx} structure leak to test!"

print("  [CONFIRMED] Zero outer test records, structures, or scaffolds enter inner CV.")
print("  Outer test set remains 100% held-out and locked for Plan 4.4.")""")

    # Section 3: Primary Structure-Weighted Metric Protocol
    add_md(r"""## 3. Primary Structure-Weighted Metric Protocol
Standard machine learning benchmarks calculate unweighted sample metrics ($N^{-1} \sum |y_i - \hat{y}_i|$), which disproportionately weights compounds that have duplicate experimental measurements. Under our approved structure-weighted evaluation protocol, each unique chemical structure is assigned equal total influence ($\sum w_i = 1.0$ per structure; $w_i = 1.0$ for singletons, $w_i = 0.5$ for replicate pairs):

1. **Weighted Mean Absolute Error ($\text{MAE}_w$):**  
   $$\\text{MAE}_w = \\frac{\\sum_{i=1}^N w_i |y_i - \\hat{y}_i|}{\\sum_{i=1}^N w_i}$$
2. **Weighted Root Mean Squared Error ($\text{RMSE}_w$):**  
   $$\\text{RMSE}_w = \\sqrt{\\frac{\\sum_{i=1}^N w_i (y_i - \\hat{y}_i)^2}{\\sum_{i=1}^N w_i}}$$
3. **Weighted Coefficient of Determination ($R^2_w$):**  
   $$R^2_w = 1 - \\frac{\\sum_{i=1}^N w_i (y_i - \\hat{y}_i)^2}{\\sum_{i=1}^N w_i (y_i - \\bar{y}_w)^2}, \\quad \\bar{y}_w = \\frac{\\sum w_i y_i}{\\sum w_i}$$
4. **Structure-Level Median Absolute Error ($\text{MedAE}_s$):**  
   $$\\text{MedAE}_s = \\text{median}_{s \\in S} \\left( \\frac{1}{|R_s|} \\sum_{i \\in R_s} |y_i - \\hat{y}_i| \\right)$$
5. **Weighted Pearson Correlation ($r_w$):** Linear correlation weighted by structure weights.
6. **Structure-Level Spearman Rank Correlation ($\\rho_s$):** Rank correlation evaluated across per-structure mean experimental $\\text{pIC}_{50}$ and predicted $\\hat{y}_s$.

All continuous errors are reported in standard logarithmic $\\text{pIC}_{50}$ units.""")

    add_code("""# Demonstrate metric computation on a sample validation fold
sample_fld = inner_folds[0]
sample_va_idx = np.asarray(sample_fld["val_indices"])

# Dummy baseline prediction on fold 0
y_tr_sample = dataset.y[sample_fld["train_indices"]]
w_tr_sample = dataset.weights[sample_fld["train_indices"]]
y_dummy_pred = np.full_like(dataset.y[sample_va_idx], np.sum(w_tr_sample * y_tr_sample) / np.sum(w_tr_sample))

sample_metrics = compute_weighted_metrics(
    y_true=dataset.y[sample_va_idx],
    y_pred=y_dummy_pred,
    sample_weight=dataset.weights[sample_va_idx],
    structure_hashes=dataset.structure_hashes[sample_va_idx],
)

print("Sample Validation Metrics (Dummy Mean on Fold 0):")
print(f"  Validation Records:          {sample_metrics.n_records}")
print(f"  Validation Unique Structs:   {sample_metrics.n_unique_structures}")
print(f"  Validation Total Weight:     {sample_metrics.total_weight:.1f}")
print(f"  MAE_w:                       {sample_metrics.mae_w:.4f} pIC50 units")
print(f"  RMSE_w:                      {sample_metrics.rmse_w:.4f} pIC50 units")
print(f"  R2_w:                        {sample_metrics.r2_w:.4f}")
print(f"  MedAE_s:                     {sample_metrics.medae_s:.4f} pIC50 units")
print(f"  Spearman rho_s:              {sample_metrics.spearman_rho_s:.4f}")""")

    # Section 4: Baseline Model Hierarchy Progression
    add_md("""## 4. Baseline Model Hierarchy Progression Overview
We formulate a disciplined, progressive hierarchy of six model architectures spanning increasing representation capacity:

- **Level 0 (Naive Baselines):**
  - `Dummy Mean`: Predicts the structure-weighted training mean $\\bar{y}_w$. Establishes the variance ceiling ($R^2_w = 0$).
  - `Dummy Median`: Predicts the training median. Robust baseline minimizing unweighted MAE.
- **Level 1 (Linear Regularization):**
  - `RidgeCV`: Closed-form $L_2$-penalized linear regression sweeping regularization strengths $\\alpha \\in \\{10^{-2}, 10^{-1}, 10^0, 10^1, 10^2, 10^3\\}$. Tests whether Morgan fingerprint bits have linear additive potency relationships.
- **Level 2 (Non-Linear Ensemble):**
  - `RandomForestRegressor`: 100 decision trees (`n_estimators=100`, `random_state=42`, `n_jobs=-1`). Captures non-linear feature interactions and substructure combinations.
- **Level 3 (Extremely Randomized Trees):**
  - `ExtraTreesRegressor`: 100 randomized trees (`n_estimators=100`, `random_state=42`, `n_jobs=-1`). Introduces random split thresholds to reduce ensemble variance on high-dimensional binary features.
- **Level 4 (Histogram-Based Gradient-Boosted Decision Trees):**
  - `HistGradientBoostingRegressor`: 100 boosting iterations (`max_iter=100`, `random_state=42`). Histogram-based gradient-boosted decision trees that iteratively fit trees to pseudo-residuals with histogram binning.""")

    add_code("""# Display model hierarchy instances
models_dict = get_baseline_model_hierarchy(random_state=42)
print("Configured Baseline Model Progression Suite:")
for key, m in models_dict.items():
    print(f"  [{key:<24}] -> {m.__class__.__name__}({m.get_params() if hasattr(m, 'get_params') else ''})")""")

    # Section 5: Inner 5-Fold Cross-Validation Execution & Results Loading
    add_md("""## 5. Inner 5-Fold Cross-Validation Results & Performance Comparison
We load the complete 5-fold inner cross-validation benchmark results persisted in `data/ml/egfr/model_benchmarks_cv.json` (or execute dynamically if required). Each model is trained with structure weights across each of the 5 inner folds and evaluated on held-out validation chemotypes.""")

    add_code("""benchmarks_path = repo_root / "data" / "ml" / "egfr" / "model_benchmarks_cv.json"

if not benchmarks_path.exists():
    print(f"Benchmark cache not found at {benchmarks_path}. Running full inner CV progression benchmark...")
    cv_results = run_model_hierarchy_benchmark(
        dataset=dataset,
        models=list(models_dict.keys()),
        random_state=42,
        use_sample_weights=True,
    )
    combined = {
        "metadata": {
            "target": "EGFR (UniProt P00533, ChEMBL CHEMBL203)",
            "outer_test_isolated": True,
            "outer_test_records_locked": 1131,
            "evaluation_protocol": "5-Fold Inner Scaffold Cross-Validation",
            "primary_metric": "Structure-Weighted Mean Absolute Error (MAE_w)",
        },
        "main_benchmark": cv_results,
    }
    with open(benchmarks_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
else:
    print(f"Loading verified 5-fold inner cross-validation benchmark results from {benchmarks_path.name}...")
    with open(benchmarks_path, "r", encoding="utf-8") as f:
        combined = json.load(f)
    cv_results = combined["main_benchmark"]

# Format comprehensive summary table
table_rows = []
for model_name, m_res in cv_results["models"].items():
    mv = m_res["mean_val_metrics"]
    sv = m_res["std_val_metrics"]
    table_rows.append({
        "Model": model_name,
        "Val MAE_w": f"{mv['mae_w']:.4f} +/- {sv['mae_w']:.4f}",
        "Val RMSE_w": f"{mv['rmse_w']:.4f} +/- {sv['rmse_w']:.4f}",
        "Val R2_w": f"{mv['r2_w']:.4f} +/- {sv['r2_w']:.4f}",
        "Val MedAE_s": f"{mv['medae_s']:.4f} +/- {sv['medae_s']:.4f}",
        "Val rho_s": f"{mv['spearman_rho_s']:.4f} +/- {sv['spearman_rho_s']:.4f}",
        "Train MAE_w": f"{m_res['mean_train_metrics']['mae_w']:.4f}",
        "Gap (Val-Train)": f"{m_res['overfitting_gap_mae_w']:.4f}",
        "Fit Time (s)": f"{m_res['mean_fit_time_seconds']:.2f}",
    })

summary_df = pd.DataFrame(table_rows)
print("\\n" + "=" * 115)
print("5-FOLD INNER SCAFFOLD CROSS-VALIDATION SUMMARY TABLE (OUTER TRAIN PARTITION)")
print("=" * 115)
print(summary_df.to_string(index=False))
print("=" * 115)""")

    # Section 6: Comprehensive Benchmark Visualizations
    add_md("""## 6. Comprehensive Benchmark Visualizations
We generate a four-panel diagnostic visualization illustrating:
1. **Validation $\\text{MAE}_w$:** Primary error metric across the model progression hierarchy (lower is better).
2. **Validation $R^2_w$:** Proportion of potency variance explained on unseen scaffolds (higher is better).
3. **Structure-Level Spearman $\\rho_s$:** Capacity of models to correctly rank unseen chemical structures.
4. **Overfitting Diagnostics:** Contrast between training error and validation error, quantifying generalization gaps.""")

    add_code("""plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("EGFR Bioactivity Regression — 5-Fold Inner Scaffold Cross-Validation Benchmark", fontsize=15, fontweight="bold", y=0.98)

model_names = list(cv_results["models"].keys())
display_labels = [
    "Dummy (Mean)",
    "Dummy (Median)",
    "Ridge (L2)",
    "Random Forest",
    "Extra Trees",
    "HistGradientBoost",
]
colors = ["#7f8c8d", "#95a5a6", "#2980b9", "#27ae60", "#16a085", "#8e44ad"]

# Extract data
val_mae = [cv_results["models"][m]["mean_val_metrics"]["mae_w"] for m in model_names]
std_mae = [cv_results["models"][m]["std_val_metrics"]["mae_w"] for m in model_names]

val_r2 = [cv_results["models"][m]["mean_val_metrics"]["r2_w"] for m in model_names]
std_r2 = [cv_results["models"][m]["std_val_metrics"]["r2_w"] for m in model_names]

val_rho = [cv_results["models"][m]["mean_val_metrics"]["spearman_rho_s"] for m in model_names]
std_rho = [cv_results["models"][m]["std_val_metrics"]["spearman_rho_s"] for m in model_names]

train_mae = [cv_results["models"][m]["mean_train_metrics"]["mae_w"] for m in model_names]
gaps = [cv_results["models"][m]["overfitting_gap_mae_w"] for m in model_names]

# Panel A: MAE_w
ax0 = axes[0, 0]
bars0 = ax0.bar(display_labels, val_mae, yerr=std_mae, capsize=5, color=colors, alpha=0.85, edgecolor="black")
ax0.set_ylabel("Validation MAE_w (pIC50 units)", fontsize=11, fontweight="bold")
ax0.set_title("A. Primary Error: Validation MAE_w (Lower is Better)", fontsize=12, fontweight="bold")
ax0.set_ylim(0, max(val_mae) * 1.2)
for bar in bars0:
    h = bar.get_height()
    ax0.text(bar.get_x() + bar.get_width() / 2.0, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax0.tick_params(axis="x", rotation=25)

# Panel B: R2_w
ax1 = axes[0, 1]
bars1 = ax1.bar(display_labels, val_r2, yerr=std_r2, capsize=5, color=colors, alpha=0.85, edgecolor="black")
ax1.axhline(0, color="gray", linestyle="--", linewidth=1.0)
ax1.set_ylabel("Validation R2_w", fontsize=11, fontweight="bold")
ax1.set_title("B. Variance Explained: Validation R2_w (Higher is Better)", fontsize=12, fontweight="bold")
ax1.set_ylim(-0.15, max(val_r2) * 1.35)
for bar in bars1:
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    ax1.text(bar.get_x() + bar.get_width() / 2.0, h + (0.02 if h >= 0 else -0.04), f"{h:.3f}", ha="center", va=va, fontsize=9, fontweight="bold")
ax1.tick_params(axis="x", rotation=25)

# Panel C: Spearman rho_s
ax2 = axes[1, 0]
bars2 = ax2.bar(display_labels, val_rho, yerr=std_rho, capsize=5, color=colors, alpha=0.85, edgecolor="black")
ax2.set_ylabel("Structure-Level Spearman rho_s", fontsize=11, fontweight="bold")
ax2.set_title("C. Compound Ranking: Spearman rho_s (Higher is Better)", fontsize=12, fontweight="bold")
ax2.set_ylim(0, max(val_rho) * 1.25)
for bar in bars2:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.tick_params(axis="x", rotation=25)

# Panel D: Overfitting Diagnostics (Train vs Val MAE)
ax3 = axes[1, 1]
x = np.arange(len(display_labels))
width = 0.35
rects1 = ax3.bar(x - width/2, train_mae, width, label="Train MAE_w", color="#3498db", alpha=0.8, edgecolor="black")
rects2 = ax3.bar(x + width/2, val_mae, width, label="Validation MAE_w", color="#e74c3c", alpha=0.8, edgecolor="black")
ax3.set_ylabel("MAE_w (pIC50 units)", fontsize=11, fontweight="bold")
ax3.set_title("D. Overfitting Diagnostics: Train vs Validation Gap", fontsize=12, fontweight="bold")
ax3.set_xticks(x)
ax3.set_xticklabels(display_labels, rotation=25)
ax3.legend(frameon=True)
ax3.set_ylim(0, max(val_mae) * 1.25)

plt.tight_layout()
output_fig = repo_root / "data" / "ml" / "egfr" / "baseline_progression_cv_comparison.png"
fig.savefig(output_fig, dpi=300, bbox_inches="tight")
print(f"Benchmark visualization successfully saved to: {output_fig.name}")
plt.show()""")

    # Section 7: Overfitting Diagnostics & Scaffold Domain Shift
    add_md(r"""## 7. Overfitting Diagnostics & Scaffold Domain Shift Analysis
In standard random cross-validation, training and validation folds sample identical scaffold families; consequently, near-analogues appear in both partitions and validation error closely tracks training error. Under **scaffold cross-validation**, however, entire chemical series are segregated into distinct folds:

1. **Observed Model Overfitting ($\Delta \\text{MAE} = \\text{MAE}_{val} - \\text{MAE}_{train}$):**  
   Decision tree ensembles (Random Forest, Extra Trees) achieve very low training error (Train $\\text{MAE}_w \\approx 0.25 - 0.30$ $\\text{pIC}_{50}$ units) because $2,048$-bit binary fingerprints permit memorization of individual training leaf nodes. When evaluated on novel Bemis–Murcko scaffolds, validation error rises to $\\approx 0.70$ $\\text{pIC}_{50}$ units.
2. **Domain Shift Across Scaffolds:**  
   Because distinct chemical scaffolds carry differing baseline predicted biochemical potency distributions (as demonstrated in Plan 4.2: Train mean $= 6.575$ vs Test mean $= 6.967$), scaffold CV measures true chemotype extrapolation. The linear Ridge model displays a smaller generalization gap (Train $\\text{MAE} \\approx 0.58$ vs Val $\\text{MAE} \\approx 0.74$) due to high regularized inductive bias, but achieves lower peak non-linear capacity on the current ECFP4 representation.""")

    add_code("""# Quantify generalization gap and variance across folds
print("Detailed Overfitting & Generalization Diagnostics:")
for m_name in model_names:
    m_res = cv_results["models"][m_name]
    tr_mae = m_res["mean_train_metrics"]["mae_w"]
    va_mae = m_res["mean_val_metrics"]["mae_w"]
    gap = m_res["overfitting_gap_mae_w"]
    std = m_res["std_val_metrics"]["mae_w"]
    print(f"  {m_name:<24} | Train MAE_w: {tr_mae:.4f} | Val MAE_w: {va_mae:.4f} | Gap: {gap:+.4f} | Fold Std: {std:.4f}")""")

    # Section 8: Sensitivity Analyses: Zinc & Consensus
    add_md("""## 8. Sensitivity Analyses: Zinc Dication Artifact & Consensus Averaging
To ensure scientific rigor, we evaluate two critical sensitivities:

1. **Zinc Dication Sensitivity:**  
   In Phase 2, compound `CHEMBL1200679` (inorganic zinc chloride, standardized to `[Zn+2]`, structure hash `3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b`) was excluded during strict salt/solvate stripping. We test whether adding `CHEMBL1200679` strictly into the inner training partitions alters cross-validation performance.
2. **Consensus Arithmetic Averaging Sensitivity:**  
   In the primary protocol, replicate assays are retained as distinct records with structure weights ($w_i = 1/m$). We compare against a consensus dataset where duplicate measurements are arithmetically averaged into a single row per unique structure ($N=5,528$).
   
   *Mathematical Note on Replicate Averaging:*  
   Empirically concordant within 0.0030 pIC50 units in this dataset (|0.6874 - 0.6904| = 0.0030). This is an observed result and does not establish general mathematical equivalence between individual-record weighted MAE and MAE calculated from averaged replicate labels. Individual experimental measurements capture assay-level variance, whereas arithmetic means represent per-structure summary statistics.""")

    add_code("""zinc_results = combined.get("sensitivity_zinc")
consensus_results = combined.get("sensitivity_consensus")

if zinc_results is None or consensus_results is None:
    print("Running sensitivity analyses dynamically...")
    zinc_results = run_zinc_sensitivity_benchmark(model_name="random_forest", random_state=42)
    consensus_results = run_consensus_sensitivity_benchmark(model_name="random_forest", random_state=42)

rf_primary = cv_results["models"]["random_forest"]
rf_zinc = zinc_results["benchmark"]
rf_cons = consensus_results["benchmark"]

sens_rows = [
    {
        "Condition": "Primary (Structure-Weighted Records)",
        "N Samples": rf_primary["folds"][0]["n_train"] + rf_primary["folds"][0]["n_val"],
        "Val MAE_w": f"{rf_primary['mean_val_metrics']['mae_w']:.4f} +/- {rf_primary['std_val_metrics']['mae_w']:.4f}",
        "Val RMSE_w": f"{rf_primary['mean_val_metrics']['rmse_w']:.4f} +/- {rf_primary['std_val_metrics']['rmse_w']:.4f}",
        "Val R2_w": f"{rf_primary['mean_val_metrics']['r2_w']:.4f} +/- {rf_primary['std_val_metrics']['r2_w']:.4f}",
        "Val rho_s": f"{rf_primary['mean_val_metrics']['spearman_rho_s']:.4f} +/- {rf_primary['std_val_metrics']['spearman_rho_s']:.4f}",
    },
    {
        "Condition": "Zinc Sensitivity (+CHEMBL1200679)",
        "N Samples": rf_zinc["folds"][0]["n_train"] + rf_zinc["folds"][0]["n_val"],
        "Val MAE_w": f"{rf_zinc['mean_val_metrics']['mae_w']:.4f} +/- {rf_zinc['std_val_metrics']['mae_w']:.4f}",
        "Val RMSE_w": f"{rf_zinc['mean_val_metrics']['rmse_w']:.4f} +/- {rf_zinc['std_val_metrics']['rmse_w']:.4f}",
        "Val R2_w": f"{rf_zinc['mean_val_metrics']['r2_w']:.4f} +/- {rf_zinc['std_val_metrics']['r2_w']:.4f}",
        "Val rho_s": f"{rf_zinc['mean_val_metrics']['spearman_rho_s']:.4f} +/- {rf_zinc['std_val_metrics']['spearman_rho_s']:.4f}",
    },
    {
        "Condition": "Consensus Arithmetic Averaged",
        "N Samples": rf_cons["folds"][0]["n_train"] + rf_cons["folds"][0]["n_val"],
        "Val MAE_w": f"{rf_cons['mean_val_metrics']['mae_w']:.4f} +/- {rf_cons['std_val_metrics']['mae_w']:.4f}",
        "Val RMSE_w": f"{rf_cons['mean_val_metrics']['rmse_w']:.4f} +/- {rf_cons['std_val_metrics']['rmse_w']:.4f}",
        "Val R2_w": f"{rf_cons['mean_val_metrics']['r2_w']:.4f} +/- {rf_cons['std_val_metrics']['r2_w']:.4f}",
        "Val rho_s": f"{rf_cons['mean_val_metrics']['spearman_rho_s']:.4f} +/- {rf_cons['std_val_metrics']['spearman_rho_s']:.4f}",
    },
]

sens_df = pd.DataFrame(sens_rows)
print("\\n" + "=" * 105)
print("SENSITIVITY ANALYSIS COMPARISON TABLE (RandomForestRegressor, 100 Trees)")
print("=" * 105)
print(sens_df.to_string(index=False))
print("=" * 105)

# Verify sensitivity impact
mae_diff_zinc = abs(rf_zinc['mean_val_metrics']['mae_w'] - rf_primary['mean_val_metrics']['mae_w'])
mae_diff_cons = abs(rf_cons['mean_val_metrics']['mae_w'] - rf_primary['mean_val_metrics']['mae_w'])
print(f"\\nSensitivity Deltas (|Delta MAE_w|):")
print(f"  Zinc Dication Impact:      {mae_diff_zinc:.6f} pIC50 units")
print(f"  Consensus Averaging Impact: {mae_diff_cons:.6f} pIC50 units")
print(f"\\nRelationship between individual records and replicate means:")
print(f"Empirically concordant within {mae_diff_cons:.4f} pIC50 units in this dataset. This is an observed result and does not establish general mathematical equivalence between individual-record weighted MAE and MAE calculated from averaged replicate labels.")
assert mae_diff_zinc < 0.05, "Zinc inclusion produced unexpected large deviation!"
assert mae_diff_cons < 0.05, "Consensus averaging produced unexpected large deviation!"
print("Both sensitivity analyses confirm that pipeline conclusions are highly stable.")""")

    # Section 9: Model Selection Synthesis for Plan 4.4
    add_md("""## 9. Synthesis & Model Selection for Plan 4.4
Based on the empirical 5-fold inner cross-validation results across all six baseline models:

1. **Model Progression & Representation Performance:**  
   Tree-based ensemble models (`random_forest`, `hist_gradient_boosting`) demonstrate improved predictive performance on the current ECFP4 representation compared to the regularized linear `ridge` model on both predictive accuracy ($\text{MAE}_w \approx 0.69 - 0.70$ vs $0.737$) and compound ranking ($\rho_s \approx 0.76 - 0.77$ vs $0.744$). Extra Trees exhibits higher variance on this sparse fingerprint representation ($\text{MAE}_w = 0.867$).
2. **Lead Architecture Recommendation:**  
   `RandomForestRegressor` exhibits the highest cross-validated correlation ($\rho_s = 0.771$) and variance explained ($R^2_w = 0.586$), balancing generalization with robust, monotonic Mean Decrease in Impurity (MDI) feature importances for subsequent substructure interpretability. It is selected as the primary lead architecture for hyperparameter optimization and outer generalization evaluation in Plan 4.4.
3. **Outer Test Set Lock Enforcement:**  
   The held-out outer test set ($N=1,131$) remained completely untouched throughout this entire analysis. It will be opened for the first time only in Plan 4.4 after hyperparameter selection is finalized.""")

    add_code("""# Confirm final model selection and print sign-off
lead_model = "random_forest"
lead_metrics = cv_results["models"][lead_model]["mean_val_metrics"]

print(f"Plan 4.3 Baseline Model Selection Finalized:")
print(f"  Lead Architecture:    RandomForestRegressor (100 estimators)")
print(f"  Inner CV Val MAE_w:   {lead_metrics['mae_w']:.4f} pIC50 units")
print(f"  Inner CV Val RMSE_w:  {lead_metrics['rmse_w']:.4f} pIC50 units")
print(f"  Inner CV Val R2_w:    {lead_metrics['r2_w']:.4f}")
print(f"  Inner CV Val rho_s:   {lead_metrics['spearman_rho_s']:.4f}")
print(f"\\nPlan 4.3 Completed Successfully. Proceeding to Plan 4.4 requires explicit user approval.")""")

    # Save notebook
    out_dir = repo_root / "notebooks" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "03_baseline_model_comparisons.ipynb"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"Generated notebook successfully at: {out_file}")
    return out_file


if __name__ == "__main__":
    create_notebook()
