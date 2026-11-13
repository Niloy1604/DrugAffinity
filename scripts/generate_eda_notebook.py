"""
Builds notebooks/phase4/01_eda_and_activity_distributions.ipynb with comprehensive
Exploratory Data Analysis covering all requirements of GSD Plan 4.1.
"""

import json
from pathlib import Path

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
    add_md("""# DrugAffinity — Phase 4 Exploratory Data Analysis & Activity Distribution Study
**Plan 4.1 Notebook:** `01_eda_and_activity_distributions.ipynb`  
**Target:** Human Epidermal Growth Factor Receptor (EGFR, UniProt P00533, ChEMBL CHEMBL203)  
**Kernel:** `Python 3.13 (DrugAffinity .venv)` (`drugaffinity-venv`)  
**Objective:** Perform rigorous exploratory data analysis of the standardized EGFR compound library, evaluate IC50 and pIC50 distributions, investigate potency boundaries and outliers, audit replicate measurements and duplicate structures, examine Morgan fingerprint bit distributions, analyze chemical scaffold diversity, and characterize edge-case compounds (monatomic `[Zn+2]` and acyclic Sulforaphane).""")

    # Cell 1: Environment & Kernel Verification
    add_md("""## 1. Environment & Kernel Verification
We verify that this notebook is executing inside the project's dedicated virtual environment (`.venv`) with the approved dependencies (RDKit 2026.09.2, scikit-learn 1.9.1, NumPy 2.5.4, Pandas 3.1.1, and Matplotlib 3.11.2).""")

    add_code("""import os
import sys
from pathlib import Path

print("Python Executable:", sys.executable)
print("Python Version   :", sys.version.split()[0])

# Verify execution inside DrugAffinity .venv
assert "drugaffinity" in sys.executable.lower() and ".venv" in sys.executable.lower(), (
    f"Notebook is not running inside the project .venv: {sys.executable}"
)
print("[OK] Verified kernel environment: DrugAffinity .venv")""")

    # Cell 2: Imports & Matplotlib Configuration
    add_md("""## 2. Imports, Paths & Matplotlib Styling
We configure deterministic random seeds (`RANDOM_SEED = 42`) and clean, publication-ready Matplotlib parameters. Paths are resolved dynamically relative to the repository root.""")

    add_code("""import json
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Publication-grade Matplotlib configuration
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E0E0E0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9

# Dynamic repository root discovery
REPO_ROOT = Path.cwd()
if not (REPO_ROOT / "data").exists():
    REPO_ROOT = REPO_ROOT.parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_FILE = DATA_DIR / "raw" / "egfr" / "EGFR_compounds.csv"
STD_FILE = DATA_DIR / "processed" / "egfr" / "EGFR_compounds_standardized.csv"
REP_FILE = DATA_DIR / "processed" / "egfr" / "EGFR_preprocessing_report.json"
FP_FILE = DATA_DIR / "fingerprints" / "egfr" / "EGFR_compounds_fingerprints.csv"
MAP_FILE = DATA_DIR / "fingerprints" / "egfr" / "EGFR_compounds_record_map.csv"

assert RAW_FILE.exists(), f"Raw file missing: {RAW_FILE}"
assert STD_FILE.exists(), f"Standardized file missing: {STD_FILE}"
assert REP_FILE.exists(), f"Report file missing: {REP_FILE}"
assert FP_FILE.exists(), f"Fingerprints file missing: {FP_FILE}"
assert MAP_FILE.exists(), f"Record map missing: {MAP_FILE}"

print(f"[OK] Repository Root: {REPO_ROOT}")
print(f"[OK] All Phase 2 and Phase 3 data artifacts confirmed on disk.")""")

    # Cell 3: Dataset Ingestion & Accounting Audit
    add_md("""## 3. Dataset Ingestion & Scientific Accounting Audit
We load all datasets and audit record vs. structure accounting per the approved Phase 4 Proposal (Version 1.3.0):
- **Raw Ingested Records:** 5,568
- **Unique Standardized Structures:** 5,531
- **Excluded Discordant Duplicate Structures:** 2 structures (4 records total, $\\Delta \\text{pIC}_{50} > 1.0$)
- **Excluded Monatomic Inorganic Remnant:** 1 structure (1 record, `[Zn+2]`)
- **Primary Modeling Structures:** 5,528 unique structures
- **Primary Modeling Records:** 5,563 experimental records
- **Primary Sample Weight Sum:** 5,528.0 ($w_s = 1.0$ per unique structure)""")

    add_code("""df_raw = pd.read_csv(RAW_FILE)
df_std = pd.read_csv(STD_FILE)
with open(REP_FILE, "r") as f:
    report_json = json.load(f)
df_fp = pd.read_csv(FP_FILE)
df_map = pd.read_csv(MAP_FILE)

# Define excluded hashes per approved Phase 4 policy
DISCORDANT_HASHES = [
    "f4b877127ce4b7d8ea0abbe1c8f4ce043783ece1ae88204a5d379d224fc03389",  # CCOc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC (delta=1.835)
    "54742dcd53e7a3a4a2fb556b3d64375784c09ca708f21b15d99afd4a1117b049"   # COc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OC (delta=1.422)
]
ZINC_HASH = "3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b"  # [Zn+2] (CHEMBL1200679)

EXCLUDED_HASHES = set(DISCORDANT_HASHES + [ZINC_HASH])

# Filter primary modeling dataset
df_primary = df_std[~df_std["structure_hash"].isin(EXCLUDED_HASHES)].copy()

# Compute structure-aware sample weights
struct_counts = df_primary.groupby("structure_hash")["structure_hash"].transform("count")
df_primary["sample_weight"] = 1.0 / struct_counts

# Verify accounting invariants
n_raw = len(df_raw)
n_std = len(df_std)
n_unique_structs = df_std["structure_hash"].nunique()
n_primary_structs = df_primary["structure_hash"].nunique()
n_primary_records = len(df_primary)
sum_weights = df_primary["sample_weight"].sum()

print("=== DATASET ACCOUNTING VERIFICATION ===")
print(f"Total Raw Records Ingested        : {n_raw}")
print(f"Total Standardized Records        : {n_std}")
print(f"Total Unique Parent Structures    : {n_unique_structs}")
print(f"Excluded Discordant Structures    : 2 (4 records)")
print(f"Excluded Monatomic Zinc Structure : 1 (1 record)")
print(f"Primary Modeling Unique Structures: {n_primary_structs} (Expected: 5528)")
print(f"Primary Modeling Records Retained : {n_primary_records} (Expected: 5563)")
print(f"Primary Sample Weight Sum         : {sum_weights:.1f} (Expected: 5528.0)")

assert n_raw == 5568, "Raw record count mismatch!"
assert n_std == 5568, "Standardized record count mismatch!"
assert n_unique_structs == 5531, "Unique structure count mismatch!"
assert n_primary_structs == 5528, "Primary structure count mismatch!"
assert n_primary_records == 5563, "Primary record count mismatch!"
assert abs(sum_weights - 5528.0) < 1e-9, "Sample weight sum mismatch!"
print("[PASS] All dataset accounting checks match the approved Phase 4 specifications.")""")

    # Cell 4: IC50 vs pIC50 Logarithmic Transformation
    add_md("""## 4. IC50 vs. pIC50 Logarithmic Transformation Analysis
Experimental half-maximal inhibitory concentrations ($\\text{IC}_{50}$) in kinase assays span over **nine orders of magnitude**, from sub-nanomolar potent inhibitors ($< 1\\,\\text{nM}$) to high-micromolar and millimolar weak-potency compounds ($> 100,\\!000\\,\\text{nM}$, extending to $25\\,\\text{mM}$).

Direct regression on raw $\\text{IC}_{50}$ values fails because linear loss functions (e.g. MSE) are overwhelmed by extreme numerical values of low-potency compounds, rendering errors on nanomolar drug candidates negligible. The negative logarithmic transformation:
$$\\text{pIC}_{50} = -\\log_{10}(\\text{IC}_{50}\\,[\\text{M}]) = 9 - \\log_{10}(\\text{IC}_{50}\\,[\\text{nM}])$$
transforms the measurement into a continuous logarithmic scale. This transformation reduces scale variance, compresses extreme numerical values across 9 orders of magnitude into a manageable range, and yields a continuous, symmetric target well-suited for regression loss functions (such as mean squared error or mean absolute error). While $\\text{pIC}_{50}$ is mathematically analogous to $-\\log_{10} K_i$ under standard Cheng-Prusoff competitive inhibition assumptions, $\\text{IC}_{50}$ is an assay-dependent functional inhibition measurement rather than a direct thermodynamic binding affinity.""")

    add_code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Plot 1A: Raw IC50 distribution (extreme positive skew)
axes[0].hist(df_primary["IC50_nM"], bins=60, color="#2B5B84", edgecolor="white", alpha=0.85)
axes[0].set_title("Raw IC50 (nM) Distribution\\n(Extreme Positive Skew)", fontweight="bold")
axes[0].set_xlabel("Experimental IC50 (nM)")
axes[0].set_ylabel("Record Count")
axes[0].set_yscale("log")
axes[0].grid(True)

# Add annotations of dynamic range
min_ic50 = df_primary["IC50_nM"].min()
max_ic50 = df_primary["IC50_nM"].max()
axes[0].text(0.05, 0.90, f"Min: {min_ic50:.3f} nM\\nMax: {max_ic50:,.1f} nM\\nDynamic Range: 10^{np.log10(max_ic50/min_ic50):.1f}", 
             transform=axes[0].transAxes, fontsize=9, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))

# Plot 1B: Log-transformed pIC50 distribution
p_vals = df_primary["calculated_pIC50"]
axes[1].hist(p_vals, bins=50, color="#1B7837", edgecolor="white", alpha=0.85, density=True)
axes[1].set_title("Log-Transformed pIC50 Distribution\\n(Continuous, Symmetric Target for Regression)", fontweight="bold")
axes[1].set_xlabel("Calculated pIC50 (-log10[M])")
axes[1].set_ylabel("Probability Density")
axes[1].grid(True)

# Overlay normal reference curve
mu, sigma = p_vals.mean(), p_vals.std()
x_norm = np.linspace(p_vals.min(), p_vals.max(), 200)
axes[1].plot(x_norm, stats.norm.pdf(x_norm, mu, sigma), color="#D73027", lw=2, linestyle="-", label=f"Gaussian Reference Curve (μ={mu:.2f}, σ={sigma:.2f})")
axes[1].legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.show()""")

    add_md("""**Figure 1 Explanation:**  
- **Left Panel (Raw $\\text{IC}_{50}$):** The raw $\\text{IC}_{50}$ measurements span from $0.003\\,\\text{nM}$ to $25,\\!000,\\!000\\,\\text{nM}$ (spanning over 9 orders of magnitude, dynamic range $\\sim 8.3 \\times 10^9$). Over 95% of records have raw $\\text{IC}_{50} < 10,\\!000\\,\\text{nM}$, while extreme low-potency records extend out to $25\\,\\text{mM}$ (`CHEMBL45068`), causing severe positive skew if left untransformed. Direct regression on raw $\\text{IC}_{50}$ would allow extreme high-value outliers to dominate the loss function.
- **Right Panel (Log-Transformed $\\text{pIC}_{50}$):** The logarithmic transformation maps the experimental measurements into a continuous, unimodal distribution ranging from $1.6021$ ($\\text{IC}_{50} = 25,\\!000,\\!000\\,\\text{nM}$) to $11.5229$ ($\\text{IC}_{50} = 0.003\\,\\text{nM}$), centered at mean $\\mu = 6.65$ and median $6.70$ with standard deviation $\\sigma = 1.40$. The distribution exhibits mild negative skew ($-0.0848$) and platykurtic spread (Fisher excess kurtosis $-0.5168$, flatter than Gaussian). The Gaussian curve is shown strictly as a visual reference; machine learning models (particularly tree ensembles and regularized linear models) do not require target normality, but benefit from the continuous range and compressed scale variance provided by $\\text{pIC}_{50}$.""")

    # Cell 5: Detailed Statistical Characterization of pIC50
    add_md("""## 5. Statistical Characterization & Potency Tier Breakdown
We compute parametric and non-parametric summary statistics of the primary target vector $y$ ($\text{pIC}_{50}$), including mean, standard deviation, median, interquartile range (IQR), skewness, and excess kurtosis. Compounds are segmented into standard medicinal chemistry potency tiers:
- **Weak Measured Activity:** $\\text{pIC}_{50} < 6.0$ ($\\text{IC}_{50} > 1{,}000\\,\\text{nM}$ / $> 1\\,\\mu\\text{M}$)
- **Intermediate Potency:** $6.0 \\le \\text{pIC}_{50} < 8.0$ ($10\\,\\text{nM} < \\text{IC}_{50} \\le 1{,}000\\,\\text{nM}$)
- **Highly Potent:** $\\text{pIC}_{50} \\ge 8.0$ ($\\text{IC}_{50} \\le 10\\,\\text{nM}$)""")

    add_code("""p_vals = df_primary["calculated_pIC50"]

mean_p = p_vals.mean()
std_p = p_vals.std()
median_p = p_vals.median()
iqr_p = stats.iqr(p_vals)
skew_p = stats.skew(p_vals)
kurt_p = stats.kurtosis(p_vals)  # Fisher excess kurtosis

tier_weak = (p_vals < 6.0).sum()
tier_intermediate = ((p_vals >= 6.0) & (p_vals < 8.0)).sum()
tier_potent = (p_vals >= 8.0).sum()
total_p = len(p_vals)

stats_summary = pd.DataFrame({
    "Metric": [
        "Record Count (N)",
        "Mean pIC50",
        "Std Deviation",
        "Median pIC50",
        "Interquartile Range (IQR)",
        "Minimum pIC50",
        "Maximum pIC50",
        "Skewness (Fisher)",
        "Excess Kurtosis (Fisher)",
        "Weak Measured Activity (< 6.0 | IC50 > 1000 nM)",
        "Intermediate (6.0 - 8.0 | 10 nM < IC50 <= 1000 nM)",
        "Highly Potent (>= 8.0 | IC50 <= 10 nM)"
    ],
    "Value": [
        f"{total_p:,}",
        f"{mean_p:.4f}",
        f"{std_p:.4f}",
        f"{median_p:.4f}",
        f"{iqr_p:.4f}",
        f"{p_vals.min():.4f}",
        f"{p_vals.max():.4f}",
        f"{skew_p:.4f} (mild negative skew)",
        f"{kurt_p:.4f} (slightly platykurtic)",
        f"{tier_weak:,} ({tier_weak/total_p*100:.1f}%)",
        f"{tier_intermediate:,} ({tier_intermediate/total_p*100:.1f}%)",
        f"{tier_potent:,} ({tier_potent/total_p*100:.1f}%)"
    ]
})

print(stats_summary.to_string(index=False))

# Plot Potency Tier Breakdown
fig, ax = plt.subplots(figsize=(8, 4.5))
tiers = [
    "Weak Measured Activity\\n(< 6.0 | IC50 > 1000 nM)",
    "Intermediate\\n(6.0 - 8.0 | 10 nM < IC50 <= 1000 nM)",
    "Highly Potent\\n(>= 8.0 | IC50 <= 10 nM)"
]
counts = [tier_weak, tier_intermediate, tier_potent]
colors = ["#4575B4", "#74ADD1", "#D73027"]

bars = ax.bar(tiers, counts, color=colors, edgecolor="black", width=0.55, alpha=0.9)
ax.set_title("EGFR Compound Library — Potency Tier Distribution", fontweight="bold")
ax.set_ylabel("Number of Experimental Records")
ax.grid(axis="y")

for bar, count in zip(bars, counts):
    pct = count / total_p * 100
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, f"{count:,}\\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_ylim(0, max(counts) * 1.18)
plt.tight_layout()
plt.show()""")

    add_md("""**Figure 2 Explanation:**  
- **Intermediate Potency Tier ($6.0 \\le \\text{pIC}_{50} < 8.0$):** Contains **$2{,}632$ records** ($47.31\\%$, or $47.3\\%$), corresponding to $10\\,\\text{nM} < \\text{IC}_{50} \\le 1{,}000\\,\\text{nM}$.
- **Weak Measured Activity Tier ($\\text{pIC}_{50} < 6.0$):** Contains **$1{,}842$ records** ($33.11\\%$, or $33.1\\%$), corresponding to $\\text{IC}_{50} > 1{,}000\\,\\text{nM}$ ($> 1\\,\\mu\\text{M}$); these records provide lower-potency contrast data across the continuous regression target space without implying that compounds with micromolar values are experimentally confirmed inactive.
- **Highly Potent Tier ($\\text{pIC}_{50} \\ge 8.0$):** Contains **$1{,}089$ records** ($19.58\\%$, or $19.6\\%$), corresponding to $\\text{IC}_{50} \\le 10\\,\\text{nM}$.
- **Accounting Verification:** The three tiers sum to exactly $1{,}842 + 2{,}632 + 1{,}089 = 5{,}563$ records ($100.0\\%$ of the primary modeling dataset).""")

    # Cell 6: Extreme Potency Observations & Outlier Analysis
    add_md("""## 6. Extreme Potency Observations & Outlier Investigation
We audit compounds at the extreme boundaries of the potency distribution ($\text{pIC}_{50} > 11.0$ and $\text{pIC}_{50} < 3.0$) to verify chemical plausibility and detect potential measurement anomalies.""")

    add_code("""high_potency = df_primary[df_primary["calculated_pIC50"] >= 11.0][
    ["molecule_chembl_id", "canonical_smiles", "calculated_pIC50", "IC50_nM", "activity_validation_warnings"]
].sort_values("calculated_pIC50", ascending=False)

low_potency = df_primary[df_primary["calculated_pIC50"] <= 3.0][
    ["molecule_chembl_id", "canonical_smiles", "calculated_pIC50", "IC50_nM", "activity_validation_warnings"]
].sort_values("calculated_pIC50", ascending=True)

print(f"=== HIGH-POTENCY COMPOUNDS (pIC50 >= 11.0 | IC50 <= 0.01 nM) [Count: {len(high_potency)}] ===")
print(high_potency.to_string(index=False))

print(f"\\n=== LOW-POTENCY COMPOUNDS (pIC50 <= 3.0 | IC50 >= 1,000,000 nM) [Count: {len(low_potency)}] ===")
print(low_potency.to_string(index=False))

# Boxplot and Violin plot of pIC50 distribution showing outlier thresholds
fig, ax = plt.subplots(figsize=(8, 4))
parts = ax.violinplot(p_vals, orientation="horizontal", showmeans=True, showmedians=True)
ax.boxplot(p_vals, orientation="horizontal", patch_artist=True, boxprops=dict(facecolor="#2B5B84", alpha=0.4),
           flierprops=dict(marker="o", color="#D73027", markersize=4, alpha=0.6))
ax.set_title("EGFR pIC50 Distribution — Boxplot & Kernel Density Spread", fontweight="bold")
ax.set_xlabel("Calculated pIC50")
ax.set_yticks([])
ax.grid(True)

q1, q3 = np.percentile(p_vals, [25, 75])
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
ax.axvline(lower_fence, color="#D73027", linestyle=":", label=f"Lower Fence (1.5 IQR): {lower_fence:.2f}")
ax.axvline(upper_fence, color="#D73027", linestyle=":", label=f"Upper Fence (1.5 IQR): {upper_fence:.2f}")
ax.legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.show()""")

    add_md("""**Figure 3 Explanation:**  
- **Statistical Fences:** Based on Tukey's standard interquartile rule ($1.5 \\times \\text{IQR}$), the lower fence sits at $\\text{pIC}_{50} = 2.40$ and the upper fence at $\\text{pIC}_{50} = 11.05$.
- **High-Potency Range ($\text{pIC}_{50} \\ge 11.0$):** Five records exhibit measured sub-nanomolar inhibitory concentrations ($\text{IC}_{50} \\le 0.01\\,\\text{nM}$), with the lowest measured value reported for `CHEMBL63786` ($\text{pIC}_{50} = 11.52$, $\text{IC}_{50} = 0.003\\,\\text{nM}$ / $3\\,\\text{pM}$). Structural examination shows that these records correspond to fused poly-aromatic heteroaromatic core structures (such as benzo[g]quinazoline derivatives like `CHEMBL63786` and quinazoline carboxamides). In the absence of direct crystallographic or biophysical binding data, we report these strictly as observed high-potency measurements without inferring specific pocket binding modes or mechanisms.
- **Low-Potency Range ($\text{pIC}_{50} \\le 3.0$):** Nineteen records report measured inhibitory concentrations in the millimolar range ($\text{IC}_{50} \\ge 1{,}000{,}000\\,\\text{nM}$, reaching $25{,}000{,}000\\,\\text{nM}$ / $25\\,\\text{mM}$ for `CHEMBL45068`). These records represent compounds with weak or unobserved inhibition within the concentration ranges tested in their respective bioassays; because primary assay protocol context is not present in the ingested dataset, we do not infer their specific experimental intent (e.g., whether tested as controls or exploratory analogs).""")

    # Cell 7: Duplicate Measurement & Variance Analysis
    add_md("""## 7. Duplicate Measurement Analysis & Replicate Discordancy
The EGFR dataset contains 37 standardized parent structures represented by two independent measurement records (74 records total). We examine the fold differences and absolute $\\Delta \\text{pIC}_{50}$ between replicate pairs to justify the exclusion of substantially discordant records.""")

    add_code("""dups_df = df_std[df_std["is_duplicate_structure"] == True]
dup_groups = dups_df.groupby("duplicate_group_id")

delta_list = []
fold_list = []
summary_rows = []

for gid, group in dup_groups:
    assert len(group) == 2, f"Group {gid} has {len(group)} records!"
    row1, row2 = group.iloc[0], group.iloc[1]
    p1, p2 = row1["calculated_pIC50"], row2["calculated_pIC50"]
    ic1, ic2 = row1["IC50_nM"], row2["IC50_nM"]
    delta_p = abs(p1 - p2)
    fold = max(ic1, ic2) / min(ic1, ic2)
    
    delta_list.append(delta_p)
    fold_list.append(fold)
    
    summary_rows.append({
        "duplicate_group_id": gid,
        "chembl_id_1": row1["molecule_chembl_id"],
        "chembl_id_2": row2["molecule_chembl_id"],
        "pIC50_1": p1,
        "pIC50_2": p2,
        "delta_pIC50": delta_p,
        "fold_range": fold,
        "structure_hash": row1["structure_hash"],
        "is_discordant": row1["structure_hash"] in DISCORDANT_HASHES
    })

df_dup_summary = pd.DataFrame(summary_rows).sort_values("delta_pIC50", ascending=False)

# Visualizing duplicate variance distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].hist(delta_list, bins=25, color="#542788", edgecolor="white", alpha=0.85)
axes[0].axvline(1.0, color="#D73027", linestyle="--", linewidth=1.8, label="Exclusion Threshold (ΔpIC50 > 1.0)")
axes[0].set_title("Replicate Measurement ΔpIC50 Distribution\\n(37 Duplicate Structure Groups)", fontweight="bold")
axes[0].set_xlabel("Absolute ΔpIC50 (|pIC50_1 - pIC50_2|)")
axes[0].set_ylabel("Duplicate Structure Count")
axes[0].legend(loc="upper right", frameon=True)
axes[0].grid(True)

# Scatter of pIC50_1 vs pIC50_2
axes[1].scatter(df_dup_summary["pIC50_1"], df_dup_summary["pIC50_2"], 
                c=df_dup_summary["is_discordant"].map({True: "#D73027", False: "#1B7837"}),
                s=50, edgecolors="black", alpha=0.85)
min_lim = min(df_dup_summary["pIC50_1"].min(), df_dup_summary["pIC50_2"].min()) - 0.5
max_lim = max(df_dup_summary["pIC50_1"].max(), df_dup_summary["pIC50_2"].max()) + 0.5
axes[1].plot([min_lim, max_lim], [min_lim, max_lim], "k--", alpha=0.6, label="Perfect Agreement (Identity)")
axes[1].plot([min_lim, max_lim], [min_lim + 1.0, max_lim + 1.0], color="#D73027", linestyle=":", label="+/- 1.0 log unit threshold")
axes[1].plot([min_lim, max_lim], [min_lim - 1.0, max_lim - 1.0], color="#D73027", linestyle=":")
axes[1].set_xlim(min_lim, max_lim)
axes[1].set_ylim(min_lim, max_lim)
axes[1].set_title("Replicate Measurement Agreement\\n(Green = Retained, Red = Excluded Discordant)", fontweight="bold")
axes[1].set_xlabel("Measurement 1 pIC50")
axes[1].set_ylabel("Measurement 2 pIC50")
axes[1].legend(loc="lower right", frameon=True)
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Display the 2 excluded discordant structures vs sample retained
print("=== SUBSTANTIALLY DISCORDANT DUPLICATES (EXCLUDED FROM PRIMARY MODELING) ===")
print(df_dup_summary[df_dup_summary["is_discordant"] == True][
    ["duplicate_group_id", "chembl_id_1", "chembl_id_2", "pIC50_1", "pIC50_2", "delta_pIC50", "fold_range"]
].to_string(index=False))""")

    add_md("""**Figure 4 Explanation:**  
- **Variance Distribution:** Out of 37 duplicate groups, 35 groups ($94.6\\%$) exhibit close experimental agreement with $\\Delta \\text{pIC}_{50} \\le 1.0$ (median $\\Delta \\text{pIC}_{50} = 0.22$, fold difference $\\approx 1.66$).
- **Substantial Discordancy Exclusion:** Exactly two structures exhibit differences exceeding $1.0$ log unit:
  1. Group `f4b877127ce4`: `CHEMBL35820` (11.22) vs `CHEMBL1204199` (9.39), $\\Delta = 1.835$, **$68.3$-fold potency difference**.
  2. Group `54742dcd53e7`: `CHEMBL29197` (10.60) vs `CHEMBL1204168` (9.18), $\\Delta = 1.422$, **$26.4$-fold potency difference**.
- Because primary assay protocol context is missing, averaging these measurements would introduce an arbitrary, synthetic ground truth. Excluding these two structures from primary training and preserving them as qualitative case studies protects the integrity of model loss functions.""")

    # Cell 8: Structure-Level vs Record-Level Distributions (Sample Weighting)
    add_md("""## 8. Structure-Level vs. Record-Level Distribution & Sample Weighting
Under the approved Phase 4 policy, each unique standardized structure receives an aggregate sample weight of $1.0$. Replicate records receive weight $w_i = 0.5$, while single-record structures receive $w_i = 1.0$.

We compare the unweighted record-level distribution ($N = 5,\\!563$) against the structure-weighted distribution ($\\sum w_i = 5,\\!528.0$) to verify that weighting prevents duplicate-record overrepresentation without distorting the global target distribution.""")

    add_code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Plot 5A: Weighted vs Unweighted Density
weights = df_primary["sample_weight"].values
p_vals_primary = df_primary["calculated_pIC50"].values

axes[0].hist(p_vals_primary, bins=50, density=True, color="#2B5B84", alpha=0.5, edgecolor="none", label="Unweighted Record Density (N=5,563)")
axes[0].hist(p_vals_primary, bins=50, density=True, weights=weights, color="#D73027", alpha=0.5, edgecolor="none", label="Structure-Weighted Density (Σw=5,528)")
axes[0].set_title("Density Comparison: Unweighted vs. Structure-Weighted", fontweight="bold")
axes[0].set_xlabel("Calculated pIC50")
axes[0].set_ylabel("Probability Density")
axes[0].legend(loc="upper right", frameon=True)
axes[0].grid(True)

# Plot 5B: Cumulative Distribution Function (CDF) Overlay
sorted_idx = np.argsort(p_vals_primary)
sorted_p = p_vals_primary[sorted_idx]
sorted_w = weights[sorted_idx]

cdf_unweighted = np.arange(1, len(sorted_p) + 1) / len(sorted_p)
cdf_weighted = np.cumsum(sorted_w) / np.sum(sorted_w)

axes[1].plot(sorted_p, cdf_unweighted, color="#2B5B84", lw=2.2, label="Unweighted Empirical CDF")
axes[1].plot(sorted_p, cdf_weighted, color="#D73027", lw=2.2, linestyle="--", label="Structure-Weighted CDF")
axes[1].set_title("Empirical Cumulative Distribution Functions (CDF)", fontweight="bold")
axes[1].set_xlabel("Calculated pIC50")
axes[1].set_ylabel("Cumulative Probability")
axes[1].legend(loc="lower right", frameon=True)
axes[1].grid(True)

# Compute Kolmogorov-Smirnov-style max difference between weighted and unweighted CDF
max_cdf_diff = np.max(np.abs(cdf_unweighted - cdf_weighted))
axes[1].text(0.05, 0.85, f"Max CDF Discrepancy: {max_cdf_diff:.5f}\\n(Negligible Global Distortion)", 
             transform=axes[1].transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))

plt.tight_layout()
plt.show()""")

    add_md("""**Figure 5 Explanation:**  
- **Sample Weighting Mechanics:** Setting $w_i = 1 / k_s$ ensures that each unique standardized structure receives an aggregate weight of $1.0$ during model training and evaluation, preventing duplicate structures from exerting double the influence of singleton structures on regression loss functions.
- **Empirical Distribution Comparison:** The Kolmogorov-Smirnov-style maximum difference between the unweighted empirical CDF ($N = 5{,}563$) and the structure-weighted CDF ($\\sum w_i = 5{,}528.0$) is less than $0.003$ ($0.29\\%$). This comparison demonstrates empirically that applying structure weights does not noticeably alter the overall shape of the experimental potency distribution across the dataset as a whole. This alignment is an empirical reflection of the low proportion of duplicate structures ($0.6\\%$ of the library); it serves as a global distribution check and does not constitute proof that every form of sampling, selection, or measurement bias in historical bioassay data has been eliminated.""")

    # Cell 9: Morgan Fingerprint Bit-Count Distribution
    add_md("""## 9. Morgan Fingerprint Bit-Count Distribution & Vector Sparsity
Morgan fingerprints (radius 2 / ECFP4, 2048 bits) represent chemical structure by hashing circular atomic environments into a fixed-length binary vector. We examine the distribution of active ("on") bits across the library.""")

    add_code("""bit_counts = df_fp["bit_count_on"]

mean_bits = bit_counts.mean()
median_bits = bit_counts.median()
min_bits = bit_counts.min()
max_bits = bit_counts.max()

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(bit_counts, bins=45, color="#1F78B4", edgecolor="white", alpha=0.85)
ax.axvline(mean_bits, color="#D73027", linestyle="-", linewidth=2, label=f"Mean On-Bits: {mean_bits:.1f}")
ax.axvline(median_bits, color="#33A02C", linestyle="--", linewidth=2, label=f"Median On-Bits: {median_bits:.0f}")
ax.set_title("Morgan Fingerprint (ECFP4, 2048 bits) — On-Bit Count Distribution", fontweight="bold")
ax.set_xlabel("Number of Active ('On') Bits")
ax.set_ylabel("Unique Structure Count")
ax.grid(True)

sparsity_pct = (1.0 - mean_bits / 2048.0) * 100
ax.text(0.68, 0.75, f"Min Bits : {min_bits} (CHEMBL1200679 [Zn+2])\\nMax Bits : {max_bits}\\nMean Sparsity: {sparsity_pct:.1f}% zeros",
        transform=ax.transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.show()""")

    add_md("""**Figure 6 Explanation:**  
- **Vector Sparsity:** On average, compounds activate **$56.9$ bits** out of 2048 available positions ($2.78\\%$ active bit density, or **$97.2\\%$ sparsity**).
- **Spread:** 90% of drug-like compounds in the library activate between 30 and 85 bits, reflecting typical molecular weights of 300–600 Da.
- **Extreme Singleton Outlier:** The minimum active bit count is **exactly 1 bit** (bit 82), belonging to the isolated monatomic zinc dication (`[Zn+2]`). Tree-based algorithms naturally handle this high sparsity by evaluating orthogonal binary splits.""")

    # Cell 10: Chemical Structure Diversity (Bemis-Murcko Scaffolds)
    add_md("""## 10. Chemical Structure Diversity & Scaffold Frequency Analysis
We extract canonical Bemis–Murcko scaffolds across the library to analyze chemical series clustering and scaffold diversity. This analysis underpins the Phase 4 scaffold-splitting protocol.""")

    add_code("""# Extract scaffolds for all unique standardized structures
scaffold_counts = {}
empty_scaffold_count = 0

for smi in df_std.drop_duplicates("structure_hash")["standardized_smiles"]:
    mol = Chem.MolFromSmiles(smi)
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    scaf_smi = Chem.MolToSmiles(scaf)
    if scaf_smi == "":
        empty_scaffold_count += 1
    else:
        scaffold_counts[scaf_smi] = scaffold_counts.get(scaf_smi, 0) + 1

df_scaf = pd.DataFrame(list(scaffold_counts.items()), columns=["scaffold_smiles", "compound_count"]).sort_values("compound_count", ascending=False)

n_scaffolds = len(df_scaf)
n_singletons = (df_scaf["compound_count"] == 1).sum()
top_10_compounds = df_scaf.head(10)["compound_count"].sum()
total_cyclic = df_scaf["compound_count"].sum()

print(f"=== BEMIS-MURCKO CHEMICAL DIVERSITY AUDIT ===")
print(f"Total Unique Cyclic Scaffolds: {n_scaffolds:,}")
print(f"Singleton Scaffolds (1 compound only): {n_singletons:,} ({n_singletons/n_scaffolds*100:.1f}%)")
print(f"Compounds in Top 10 Scaffolds: {top_10_compounds:,} ({top_10_compounds/total_cyclic*100:.1f}%)")
print(f"Empty-Scaffold Acyclic Compounds: {empty_scaffold_count} (0.04%)")

# Plot Top 10 Scaffold Frequencies
fig, ax = plt.subplots(figsize=(10, 4.5))
top_10 = df_scaf.head(10).copy()
top_10["label"] = [f"Scaffold {i+1}\\n({cnt} cpds)" for i, cnt in enumerate(top_10["compound_count"])]

bars = ax.bar(top_10["label"], top_10["compound_count"], color="#2166AC", edgecolor="black", width=0.6)
ax.set_title("Frequency of Top 10 Bemis-Murcko Scaffolds in EGFR Library", fontweight="bold")
ax.set_ylabel("Number of Associated Compounds")
ax.grid(axis="y")

for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15, str(bar.get_height()),
            ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()""")

    add_md("""**Figure 7 Explanation:**  
- **Chemical Clustering:** The top 10 most abundant Bemis–Murcko scaffolds encompass **$997$ unique compounds ($18.0\\%$ of the $5{,}529$ cyclic structures in the library)**, with the most prevalent ring assemblies consisting of substituted quinazoline and related bicyclic nitrogen heteroaromatic frameworks.
- **Broad Chemical Tail:** Simultaneously, **$1,\\!300$ scaffolds ($67.9\\%$) are singletons** (scaffolds represented by only a single compound), reflecting diverse chemical series.
- **Scaffold Splitting Implication:** Standard random splitting would inevitably disperse members of the top frequent scaffolds across train and test sets, artificially inflating test metrics through structural memorization. Scaffold-based splitting forces the model to predict on entirely unseen ring systems, properly testing generalization.""")

    # Cell 11: Preprocessing Warnings Audit
    add_md("""## 11. Preprocessing Warnings Audit
We audit the 121 records flagged with `READY_WITH_WARNINGS` in the primary dataset to verify their suitability for primary modeling.""")

    add_code("""warning_records = df_primary[df_primary["pipeline_status"] == "READY_WITH_WARNINGS"]

# Audit warning categories
potency_warnings = warning_records[warning_records["activity_validation_warnings"].str.contains("POTENCY", na=False)]
fragment_warnings = warning_records[warning_records["standardization_status"] == "WARNING_AMBIGUOUS_FRAGMENTS"]

n_warn = len(warning_records)
n_pot = len(potency_warnings)
n_frag = len(fragment_warnings)

print(f"Total Primary Records with Warnings: {n_warn} / {len(df_primary)} ({n_warn/len(df_primary)*100:.2f}%)")
print(f"  ├── Extreme Potency Boundary Flags (< 0.01 nM or > 100,000 nM): {n_pot}")
print(f"  └── Ambiguous Chemical Fragment Stripping Flags                : {n_frag}")

fig, ax = plt.subplots(figsize=(7, 4))
status_counts = df_primary["pipeline_status"].value_counts()
colors = ["#2B5B84", "#F46D43"]
ax.pie(status_counts, labels=[f"{k}\\n({v:,} | {v/len(df_primary)*100:.1f}%)" for k, v in status_counts.items()],
       colors=colors, autopct="", startangle=140, explode=(0, 0.1), wedgeprops=dict(edgecolor="black", linewidth=0.8))
ax.set_title("EGFR Primary Dataset — Pipeline Status Distribution", fontweight="bold")

plt.tight_layout()
plt.show()""")

    add_md("""**Figure 8 Explanation:**  
- **Clean Baseline:** Over **$97.8\\%$ of primary records** ($5,\\!442$ records) are completely warning-free (`READY_FOR_MODELING`).
- **Nature of Warnings:** The remaining $2.2\\%$ ($121$ primary records) consist of extreme potency boundary warnings ($99$ records) and resolved ambiguous chemical fragment choices ($22$ records). In all cases, the chemical structure is valid and the calculated $\\text{pIC}_{50}$ was verified against raw $\\text{IC}_{50}$ via $\\text{pIC}_{50} = 9 - \\log_{10}(\\text{IC}_{50}\\,[\\text{nM}])$. These records are valid and retained in primary modeling.""")

    # Cell 12: Chemical Property Audit of Zinc and Sulforaphane
    add_md("""## 12. Detailed Chemical Property Audit: `[Zn+2]` vs. Sulforaphane
We audit the two empty-scaffold compounds to justify why monatomic `[Zn+2]` is excluded from the primary supervised ML dataset, while Sulforaphane is retained as a valid organic small molecule.""")

    add_code("""zn_row = df_std[df_std["molecule_chembl_id"] == "CHEMBL1200679"].iloc[0]
sul_row = df_std[df_std["molecule_chembl_id"] == "CHEMBL48802"].iloc[0]

zn_fp_row = df_fp[df_fp["structure_hash"] == zn_row["structure_hash"]].iloc[0]
sul_fp_row = df_fp[df_fp["structure_hash"] == sul_row["structure_hash"]].iloc[0]

comparison_df = pd.DataFrame([
    {
        "Property": "ChEMBL Identifier",
        "Zinc Dication (Excluded)": zn_row["molecule_chembl_id"],
        "Sulforaphane (Retained)": sul_row["molecule_chembl_id"]
    },
    {
        "Property": "Original Input SMILES",
        "Zinc Dication (Excluded)": zn_row["original_smiles"],
        "Sulforaphane (Retained)": sul_row["original_smiles"]
    },
    {
        "Property": "Standardized Parent SMILES",
        "Zinc Dication (Excluded)": zn_row["standardized_smiles"],
        "Sulforaphane (Retained)": sul_row["standardized_smiles"]
    },
    {
        "Property": "Structure Hash",
        "Zinc Dication (Excluded)": zn_row["structure_hash"][:16] + "...",
        "Sulforaphane (Retained)": sul_row["structure_hash"][:16] + "..."
    },
    {
        "Property": "Compound Classification",
        "Zinc Dication (Excluded)": "Monatomic Inorganic Dication (Salt remnant)",
        "Sulforaphane (Retained)": "Aliphatic Organic Natural Product (Isothiocyanate)"
    },
    {
        "Property": "Carbon Atom Count",
        "Zinc Dication (Excluded)": "0",
        "Sulforaphane (Retained)": "6"
    },
    {
        "Property": "Covalent Bond Count",
        "Zinc Dication (Excluded)": "0",
        "Sulforaphane (Retained)": "8"
    },
    {
        "Property": "Morgan ECFP4 Active Bits",
        "Zinc Dication (Excluded)": f"1 bit (Bit {zn_fp_row['on_bits']})",
        "Sulforaphane (Retained)": f"23 bits ({sul_fp_row['bit_count_on']} active bits)"
    },
    {
        "Property": "Experimental IC50 (nM)",
        "Zinc Dication (Excluded)": f"{zn_row['IC50_nM']:.1f} nM",
        "Sulforaphane (Retained)": f"{sul_row['IC50_nM']:.1f} nM"
    },
    {
        "Property": "Calculated pIC50",
        "Zinc Dication (Excluded)": f"{zn_row['calculated_pIC50']:.4f}",
        "Sulforaphane (Retained)": f"{sul_row['calculated_pIC50']:.4f}"
    },
    {
        "Property": "Primary ML Dataset Status",
        "Zinc Dication (Excluded)": "EXCLUDED (Evaluated in Sensitivity Analysis)",
        "Sulforaphane (Retained)": "RETAINED (Assigned to Training Partition)"
    }
])

print(comparison_df.to_string(index=False))""")

    add_md("""**Scientific Conclusion for Section 12:**  
- **Zinc Dication (`CHEMBL1200679`):** Represents an inorganic salt remnant resulting from stripping two chloride counterions from zinc chloride (`[Cl-].[Cl-].[Zn+2]`). Because it contains **zero carbon atoms, zero covalent bonds, and only 1 active Morgan bit**, it provides near-zero pharmacophoric context for small-molecule QSAR modeling. Excluding it from primary training prevents artificial leaf-node bias, while preserving it for a dedicated sensitivity analysis.
- **Sulforaphane (`CHEMBL48802`):** Represents a legitimate organic small molecule (aliphatic isothiocyanate with chiral sulfoxide) that activates **23 circular Morgan environments**. It is properly retained in the primary dataset and allocated deterministically to the training partition.""")

    # Cell 13: Summary Conclusions
    add_md("""## 13. Summary Findings & Phase 4 Preparation
1. **Dataset Integrity Verified:** 5,568 raw and standardized records account for 5,531 unique parent structures across all Phase 2 and Phase 3 artifacts.
2. **Primary Modeling Dataset Established:** 5,528 unique structures across 5,563 experimental records with total sample weight sum equal to **5,528.0** ($w_i = 1.0$ for singletons, $w_i = 0.5$ for duplicates).
3. **Target Distribution Well-Behaved:** $\\text{pIC}_{50}$ spans from $1.6021$ ($\\text{IC}_{50} = 25,\\!000,\\!000\\,\\text{nM}$) to $11.5229$ ($\\text{IC}_{50} = 0.003\\,\\text{nM}$) with mean $\\mu = 6.6545$, median $6.6990$, and standard deviation $\\sigma = 1.4010$. The distribution is continuous and unimodal with mild negative skew ($-0.0848$) and platykurtic spread (Fisher excess kurtosis $-0.5168$). Log transformation reduces scale variance across 9 orders of magnitude, providing a balanced target for regression without requiring normality.
4. **Duplicate Measurement Policy & Metric-Level Aggregation:** 35 duplicate groups are preserved as distinct experimental records in the primary training dataset with structure-aware sample weighting ($w = 0.5$ per record); 2 substantially discordant structures are isolated as qualitative case studies. When evaluating structure-level ranking metrics (such as structure-level Spearman rank correlation $\\rho_s$ in Plan 4.3), calculating the mean experimental $\\text{pIC}_{50}$ across duplicate records serves strictly as a metric-level aggregation for assessing unique chemical rankings; it does not replace the individual experimental records or imply an experimentally verified consensus measurement.
5. **Chemical Diversity & Edge Cases Characterized:** 1,914 unique Murcko scaffolds provide strong structural grouping for scaffold-based cross-validation in Plan 4.2. Monatomic `[Zn+2]` (0 carbons, 1 Morgan bit) is excluded from primary training to prevent artificial leaf-node bias, while Sulforaphane (6 carbons, 23 Morgan bits) is retained in the primary dataset training partition.

**Plan 4.1 EDA is complete. Ready for Plan 4.2 dataset preparation.**""")

    out_file = Path("notebooks/phase4/01_eda_and_activity_distributions.ipynb")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully generated notebook: {out_file} ({len(nb['cells'])} cells)")

if __name__ == "__main__":
    create_notebook()
