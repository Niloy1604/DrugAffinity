# GSD Phase 4 Proposal: Machine Learning Bioactivity Prediction & Generalization Evaluation

**Document Version:** 1.3.0 (Final Approved Amendments)  
**Date:** 2026-11-13  
**Status:** 📋 Proposed (Final Corrections Applied — Awaiting Implementation Authorization)  
**Parent Phase:** Phase 3 Complete (latest commit `41510b1`)  
**Target Focus:** Human EGFR (UniProt P00533, ChEMBL CHEMBL203)

---

## 1. Executive Summary & Architectural Overview

Phase 4 bridges cheminformatics preprocessing and molecular similarity screening (Phases 1–3) with predictive machine learning. The objective is to construct a rigorous, reproducible bioactivity prediction pipeline that estimates compound potency ($\text{pIC}_{50}$ and approximate $\text{IC}_{50}$) against EGFR, while establishing a scientifically honest assessment of model generalization on chemically unseen scaffolds.

### Core Architectural Principles
1. **Scientific Integrity Over Optimistic Metrics:** Bioactivity prediction must be evaluated on **Bemis–Murcko scaffold-split** test sets to prevent analog leakage. Random splits serve solely as a reference to quantify the generalization gap.
2. **Explicit Duplicate Resolution Without Silent Averaging:** 37 duplicate chemical structures (74 records) exist in the EGFR library. Because the TeachOpenCADD T001 dataset lacks primary assay protocol metadata, duplicate measurements cannot be assumed to be verified compatible replicates. We implement a **structure-aware sample weighting policy** that preserves every individual experimental record while weighting each unique structure equally ($w_s = 1.0$). Replicate structures with substantial discrepancies ($\Delta \text{pIC}_{50} > 1.0$) are excluded from primary model training and treated as qualitative case studies.
3. **Primary Exclusion & Sensitivity Analysis for Inorganic Remnant:** The monatomic zinc dication (`[Zn+2]`), isolated during salt-stripping of zinc chloride, contains zero carbon atoms, zero covalent bonds, and only one active Morgan bit. It is excluded from the primary supervised ML dataset, while preserved in existing Phase 2/3 assets and evaluated in a dedicated sensitivity analysis. Sulforaphane (`CHEMBL48802`) is retained as an eligible organic small molecule.
4. **Structure-Weighted Evaluation Protocol:** The evaluation protocol mirrors the training sample weighting. All primary performance metrics ($\text{MAE}_w$, $\text{RMSE}_w$, $R^2_w$, $\text{MedAE}_s$, $r_w$, $\rho_s$) assign equal aggregate weight to each unique standardized structure, preventing duplicate records from distorting validation or test conclusions.
5. **Scaffold-Aware Cross-Validation with Explicit Acyclic Policy:** Hyperparameter tuning uses a custom `ScaffoldGroupKFold` cross-validator strictly on the training partition. Non-empty Bemis–Murcko scaffolds and grouped duplicate structures never cross fold boundaries. Acyclic compounds remain in the fitting subsets and are excluded from validation scoring, ensuring CV metrics measure generalization across the cyclic scaffold population.
6. **Decoupled Architecture (Notebooks for Research, Python Packages for Production):** Jupyter notebooks drive exploratory research, distribution analysis, and diagnostic visualizations; the production training, validation, and inference pipelines reside entirely in versioned, testable Python modules under `backend/ml/`.
7. **Strict Provenance & Immutability:** All seven validated Phase 2 and Phase 3 scientific artifacts remain untouched. Serialized model artifacts embed the SHA-256 hash of the exact training dataset, feature extraction parameters, and library versions.
8. **Clear Separation of Concerns:** Experimental measurements, Tanimoto similarity scores, machine learning predictions, applicability domain scores, and ensemble disagreement indicators remain strictly distinct fields across storage, data models, and API responses.
9. **Formal Backend Deployment Gate:** REST API integration (Plan 4.6) will not begin until model selection, scaffold evaluation, explainability limits, and applicability domain metrics are documented and explicitly approved.

---

## 2. Initial Project State & Available Assay Metadata Audit

### Validated Scientific Foundations (Phases 1–3)
- **Raw Dataset:** 5,568 raw records from TeachOpenCADD T001 (`data/raw/egfr/EGFR_compounds.csv`, SHA-256 `58205d3f80e...`).
- **Standardized Library:** 5,568 standardized records (`data/processed/egfr/EGFR_compounds_standardized.csv`, SHA-256 `e90468a7f5...`), resolving to **5,531 unique standardized parent structures**.
- **Molecular Fingerprints:** 5,531 pre-computed 2048-bit Morgan fingerprints (radius 2, ECFP4, chirality enabled via `rdFingerprintGenerator`) serialized as Base64 strings (`data/fingerprints/egfr/EGFR_compounds_fingerprints.csv`, SHA-256 `7e012c0cb...`).
- **Record Mapping:** Complete 1-to-many relationship map between unique chemical structures and individual experimental measurements (`data/fingerprints/egfr/EGFR_compounds_record_map.csv`, SHA-256 `3c15e1e46...`).
- **Test Suite:** 223/223 passing automated tests across 12 modules.

### Audit of Available Assay Metadata
An empirical audit of `data/raw/egfr/EGFR_compounds.csv` and `data/processed/egfr/EGFR_compounds_standardized.csv` reveals the exact extent of available experimental metadata:
- **Columns in Raw CSV:** `['Unnamed: 0', 'molecule_chembl_id', 'IC50', 'units', 'smiles', 'pIC50']`.
- **Target Context:** Human EGFR (UniProt P00533, ChEMBL CHEMBL203), defined as the dataset's global scope.
- **Endpoint Context:** All 5,568 records report $\text{IC}_{50}$ with units normalized to `nM`, and all valid records have explicit relation `measurement_relation == '='`.
- **Critical Missing Metadata:** The curated TeachOpenCADD T001 CSV **does not include** primary ChEMBL assay metadata fields such as:
  - `assay_chembl_id` (individual assay identifier)
  - `assay_type` (e.g., binding 'B' vs. functional 'F')
  - `assay_test_type` (in vitro enzymatic kinase assay vs. whole-cell autophosphorylation/proliferation)
  - ATP concentration relative to kinase $K_m$
  - Incubation conditions, buffer composition, and substrate details
  - Protein construct details (wild-type catalytic domain, full-length receptor, or clinical mutant like T790M/L858R)
  - `document_chembl_id` or publication reference

**Scientific Consequence:** Within the boundaries of the available project files, we **cannot verify** whether replicate measurements sharing the same standardized structure were conducted under identical biochemical conditions or discordant assay formats. The dataset must be treated as potentially containing heterogeneous experimental assay conditions. This limitation must be explicitly documented in all reports.

---

## 3. Duplicate Measurement Policy, Structure-Aware Weighting & Dataset Accounting

### Fundamental Scientific Problem
The EGFR library contains 37 parent structures that each have two experimental measurement records (74 records total). Because primary assay metadata is absent, we cannot assume that these measurements were obtained under comparable experimental conditions.
- Simply averaging them silently synthesizes an ungrounded artificial label.
- Treating duplicate records as independent rows without weighting biases the model toward repeatedly tested chemical series.
- Splitting duplicate records across different partitions causes **catastrophic data leakage**.

### Explicit Duplicate Policy: Record-Level Labels with Structure-Aware Sample Weighting
1. **Preservation of All Original Records:** Every individual experimental record is retained with its original $\text{pIC}_{50}$ value, preserving complete experimental granularity and provenance.
2. **Exclusion of Substantially Discordant Structures ($\Delta \text{pIC}_{50} > 1.0$):**
   - Two structures exhibit differences exceeding $1.0$ log unit ($> 10$-fold potency variation):
     - Structure `f4b877127ce4` (SMILES `CCOc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC`): $\text{pIC}_{50} = 11.222$ vs. $9.387$ ($\Delta = 1.835$, $68.3$-fold).
     - Structure `54742dcd53e7` (SMILES `COc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OC`): $\text{pIC}_{50} = 10.602$ vs. $9.180$ ($\Delta = 1.422$, $26.4$-fold).
   - **Policy:** These two compounds (4 experimental records total) are **completely excluded from primary model training, validation, and testing**.
   - **Role:** They are preserved as **individual qualitative case studies** in `data/ml/egfr/EGFR_discordant_replicates.csv` to inspect model behavior on experimental anomalies, but they will **not** be used as a statistically sufficient uncertainty-evaluation dataset (since $N=2$ is statistically anecdotal).
3. **Exclusion of Inorganic Monatomic Singleton (`[Zn+2]`):**
   - Structure `3ca5ae58e1d6` (Zinc dication `[Zn+2]`, `CHEMBL1200679`): 1 record ($\text{pIC}_{50} = 5.660$).
   - **Policy:** Excluded from the primary supervised ML dataset due to chemical irrelevance to small-molecule organic QSAR (zero carbon atoms, zero covalent bonds, single active fingerprint bit). Preserved in existing Phase 2/3 artifacts and evaluated in a separate sensitivity analysis.
4. **Structure-Aware Sample Weighting for Retained Duplicates ($\Delta \text{pIC}_{50} \le 1.0$):**
   - For the remaining 35 duplicate structures (70 records), both experimental records are retained in the modeling dataset.
   - **Weighting Rule:** To prevent structures with multiple measurements from dominating the loss function or evaluation metrics, each unique standardized structure is assigned an aggregate sample weight of exactly $w_s = 1.0$.
     - For a structure with $m_s$ replicate records, each record receives sample weight $w = \frac{1.0}{m_s}$.
     - For single-record structures ($m_s=1$): $w = 1.0$.
     - For duplicate structures ($m_s=2$): each record receives $w = 0.5$.
   - **Total Weight Invariant:** The sum of all sample weights across the primary modeling dataset equals the exact number of unique primary structures:
     $$\sum_{i=1}^{5563} w_i = 5,493 \times 1.0 + 70 \times 0.5 = 5,493 + 35.0 = 5,528.0$$
5. **Grouped Partitioning Invariant:** All experimental records belonging to the same structure hash are strictly assigned to the **exact same data partition and cross-validation fold**. No structure's records will ever span across train, validation, or test sets.
6. **Sensitivity Analysis Alternatives:** 
   - A sensitivity experiment evaluating training with vs. without `[Zn+2]`.
   - A consensus-averaged dataset ($N = 5,528$ rows) evaluated as an alternative modeling strategy, explicitly labeled as a sensitivity analysis, not verified ground truth.

### Final Dataset Accounting & Matrix Dimensions
| Metric Category | Count | Methodological Significance |
|---|:---:|---|
| **Total Raw Ingested Records** | **5,568** | Complete TeachOpenCADD T001 starting records |
| **Total Unique Standardized Parent Structures** | **5,531** | Unique molecular graphs after salt-stripping |
| **Structures Excluded from Primary Training** | **3** | 2 discordant duplicates + 1 monatomic zinc dication |
| **Records Excluded from Primary Training** | **5** | 4 records from discordant duplicates + 1 zinc record |
| **Structures Retained for Primary Training** | **5,528** | Unique chemical structures in primary modeling dataset ($5,531 - 3$) |
| **Experimental Records Retained for Primary Training** | **5,563** | Individual experimental records in primary modeling dataset ($5,568 - 5$) |
| **Structures with Single Measurements in Primary** | **5,493** | Single-record structures ($m=1$, sample weight $w=1.0$, 5,493 records) |
| **Structures with Multiple Measurements in Primary** | **35** | Duplicate structures ($m=2$, sample weight $w=0.5$ per record, 70 records) |
| **Primary Feature Matrix Dimensions ($X$)** | **$5563 \times 2048$** | 5,563 record rows, 2,048 Morgan ECFP4 bit columns |
| **Primary Target Vector Dimensions ($y$)** | **$5563$** | Individual un-averaged experimental $\text{pIC}_{50}$ values |
| **Sample Weight Vector Dimensions ($w$)** | **$5563$** | Structure-normalized weights ($\sum_{i=1}^{5563} w_i = 5528.0$) |
| **Structure Grouping Vector Dimensions ($g$)** | **$5563$** | Standardized structure hash for grouped splitting |

---

## 4. Chemical-Quality Audit of Isolated Acyclic & Empty-Scaffold Compounds

Empirical inspection of the 5,531 unique standardized structures reveals exactly **2 compounds with empty Bemis–Murcko scaffolds (`""`)**:

```
1. CHEMBL1200679: Zinc Dication [Zn+2]
2. CHEMBL48802:    Sulforaphane C[S+]([O-])CCCCN=C=S
```

These two compounds possess fundamentally distinct chemical characteristics and must not be treated as chemically equivalent.

### A. Chemical Audit of Isolated Zinc Dication (`CHEMBL1200679`)
- **Original SMILES:** `[Cl-].[Cl-].[Zn+2]` (Zinc chloride).
- **Canonical SMILES:** `[Cl-].[Cl-].[Zn+2]`.
- **Standardized SMILES:** `[Zn+2]`.
- **Structure Hash:** `3ca5ae58e1d62b3b92768768dbbc0e0db68f214c1b63441804429208f034662b`.
- **Bioactivity in Dataset:** $\text{IC}_{50} = 2,188.4\,\text{nM}$, $\text{pIC}_{50} = 5.660$.
- **Standardization Transformations Applied:** Salt-stripping removed two chloride counterions (`[Cl-]`), isolating the monoatomic zinc dication `[Zn+2]`.
- **Morgan Fingerprint Audit (2048 bits):**
  - **On-Bit Count:** **Exactly 1 on-bit** (bit index `82`) out of 2048 bits.
  - **Identical Fingerprint Collision:** 0 other compounds in the library share this fingerprint.
- **RDKit Properties & Chemical Quality Assessment:**
  - `[Zn+2]` is a monoatomic inorganic ion. It contains 0 carbon atoms, 0 covalent bonds, and 0 circular atomic environments.
  - In a 2048-bit Morgan circular fingerprint (ECFP4), it activates a single atomic identity bit (bit 82), offering virtually zero structural or pharmacophoric feature context.
- **Scientific Treatment & Rationale for Exclusion:**
  - **Exclusion from Primary ML Dataset:** In standard QSAR modeling, small-molecule models are designed for organic, covalently bonded ligands. A monoatomic metal ion with 1 active bit represents an inorganic artifact of salt-stripping rather than a drug-like small-molecule kinase inhibitor.
  - **Preservation & Provenance:** The record remains fully preserved in raw, processed, and record-mapping data assets to maintain 100% provenance.
  - **Sensitivity Analysis:** In Plan 4.2/4.3, an explicit sensitivity analysis will evaluate model training with and without `[Zn+2]` to determine whether this inorganic singleton distorts tree predictions.

### B. Chemical Audit of Sulforaphane (`CHEMBL48802`)
- **Original SMILES:** `C[S+]([O-])CCCCN=C=S`.
- **Standardized SMILES:** `C[S+]([O-])CCCCN=C=S`.
- **Structure Hash:** `9233d629f7b049d25379d72efe09981803c214fdc1661867920888f6c5f8103e`.
- **Bioactivity in Dataset:** $\text{IC}_{50} = 9,000.0\,\text{nM}$, $\text{pIC}_{50} = 5.046$.
- **Morgan Fingerprint Audit (2048 bits):**
  - **On-Bit Count:** **23 on-bits** (bits 80, 97, 144, 211, 339, 353, 362, 640, 674, 715, 725, 766, 914, 1057, 1259, 1281, 1325, 1395, 1522, 1911, 1912, 1938, 2004).
- **RDKit Properties & Chemical Quality Assessment:**
  - Sulforaphane is a legitimate organic natural product (an aliphatic isothiocyanate with a chiral sulfoxide group).
  - It contains a 4-carbon saturated chain and two reactive sulfur-containing functional groups, producing 23 circular Morgan environments.
  - It lacks rings, which is why its Murcko scaffold is empty (`""`).
- **Proposed Treatment:** Sulforaphane is a valid organic small molecule and is retained in the primary dataset. It will be assigned deterministically to the training partition.

---

## 5. Scaffold Cross-Validation & Explicit Acyclic Policy

### Custom `ScaffoldGroupKFold` Implementation Specification
Scikit-learn does **not** provide a native splitter named `ScaffoldGroupKFold`. To satisfy the mandatory requirement for scaffold-grouped cross-validation without ordinary random K-fold fallback, we specify a custom project class in `backend/ml/scaffold.py`:

```python
class ScaffoldGroupKFold:
    """
    Custom deterministic cross-validator ensuring zero scaffold and zero structure leakage.
    
    Guarantees:
    1. Zero non-empty scaffold overlap across folds.
    2. Zero identical standardized structure overlap across folds.
    3. All experimental records belonging to the same structure hash remain in the same fold.
    4. Deterministic assignment using a fixed seed (default 42).
    5. Explicit acyclic compound handling (remains in fitting subset, excluded from validation scoring).
    6. No silent fallback to ordinary random K-fold under any circumstance.
    """
    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
```

### Explicit Policy for Acyclic Compounds in Cross-Validation
Because acyclic molecules lack ring frameworks, scaffold splitting cannot test unseen-scaffold generalization for them.
- **Outer Split Policy:** Sulforaphane (`CHEMBL48802`) is assigned deterministically to the **outer training partition**. It is **never** placed in the held-out test partition.
- **Cross-Validation Policy:** Within the 5 folds of `ScaffoldGroupKFold`:
  - Sulforaphane is allocated to a designated training fold fitting subset.
  - When that fold serves as the validation fold, Sulforaphane is **filtered out of validation metric calculation**.
  - **Methodological Impact:** Cross-validation metrics strictly measure generalizability across the **cyclic-scaffold validation population**. The evaluation report will separately document this limitation and report Sulforaphane's individual prediction residual as a case study.

---

## 6. Structure-Weighted Evaluation Protocol

To prevent structures with duplicate experimental measurements from disproportionately influencing reported performance, all primary evaluation metrics must give equal aggregate weight to each unique standardized structure.

### Primary Structure-Weighted Metrics Suite (in $\text{pIC}_{50}$ Log Units)
1. **Weighted Mean Absolute Error ($\text{MAE}_w$):**
   $$\text{MAE}_w = \frac{\sum_{i=1}^N w_i |y_i - \hat{y}_i|}{\sum_{i=1}^N w_i}$$
2. **Weighted Root Mean Squared Error ($\text{RMSE}_w$):**
   $$\text{RMSE}_w = \sqrt{\frac{\sum_{i=1}^N w_i (y_i - \hat{y}_i)^2}{\sum_{i=1}^N w_i}}$$
3. **Weighted Coefficient of Determination ($R^2_w$):**
   $$R^2_w = 1 - \frac{\sum_{i=1}^N w_i (y_i - \hat{y}_i)^2}{\sum_{i=1}^N w_i (y_i - \bar{y}_w)^2}, \quad \text{where } \bar{y}_w = \frac{\sum_{i=1}^N w_i y_i}{\sum_{i=1}^N w_i}$$
4. **Structure-Level Median Absolute Error ($\text{MedAE}_s$):**
   - For single-record structures: error is $|y_i - \hat{y}_i|$.
   - For duplicate-record structures: error is the mean absolute error for that structure: $\frac{1}{m_s}\sum_{j=1}^{m_s} |y_{s,j} - \hat{y}_s|$.
   - Compute the median across all unique standardized structures $s \in S$, ensuring an exact 1-vote-per-structure median error.
5. **Weighted Pearson Correlation ($r_w$):**
   $$r_w = \frac{\sum w_i (y_i - \bar{y}_w)(\hat{y}_i - \bar{\hat{y}}_w)}{\sqrt{\sum w_i (y_i - \bar{y}_w)^2 \sum w_i (\hat{y}_i - \bar{\hat{y}}_w)^2}}$$
6. **Structure-Level Spearman Rank Correlation ($\rho_s$):**
   - Computed at the unique structure level by ranking compounds according to predicted $\hat{y}_s$ against consensus experimental potency $\bar{y}_s$, preventing duplicate records from distorting rank metrics.

*Supplementary Reporting:* Ordinary unweighted record-level metrics may be reported alongside for comparison, but they **must not replace** the primary structure-weighted evaluation.

---

## 7. Machine Learning Model Progression & Acceptance Criteria

### Model Progression Hierarchy
We evaluate a structured progression from baseline heuristics to regularized and ensemble regressors:

1. **Level 0: Dummy Baselines**
   - `DummyRegressor(strategy='mean')`
   - `DummyRegressor(strategy='median')`
   - Establishes the empirical floor for MAE, RMSE, and $R^2 = 0.0$.
2. **Level 1: Regularized Linear Baseline**
   - `RidgeCV` (L2-regularized linear regression across 2048 bits with sample weights)
   - Evaluates whether target potency can be captured by simple additive bit contributions.
3. **Level 2: Tree Ensemble Baseline**
   - `RandomForestRegressor`
   - Primary non-linear baseline; robust to binary feature vectors, invariant to scale, resilient against overfitting.
4. **Level 3: Randomized Orthogonal Ensemble**
   - `ExtraTreesRegressor`
   - Evaluates whether extreme random thresholding reduces prediction variance on sparse binary fingerprints.
5. **Level 4: Histogram-Based Gradient Boosting**
   - `HistGradientBoostingRegressor`
   - Scikit-learn's native, multi-threaded boosted tree algorithm; evaluates sequential residual reduction.

### Revised Model Selection & Acceptance Criteria
- **Honest Reporting of All Models:** Acceptance does **not** require every candidate model to outperform the Dummy baseline. All models will be reported fully, including negative or inconclusive results.
- **Comparative Improvement Evaluation:** Candidate models will be evaluated based on their relative improvement over the Dummy baseline on the **scaffold-grouped cross-validation folds**.
- **Selection Criteria:** The final model will be selected based on:
  1. Lowest validation $\text{RMSE}_w$ and $\text{MAE}_w$ under scaffold-grouped cross-validation.
  2. Highest rank correlation ($\rho_s$).
  3. Resistance to severe overfitting (comparing training fit vs. scaffold validation error).
- **Test Set Sanctity:** The held-out scaffold test set will never be used to guide model choice, select hyperparameters, or choose random seeds.

---

## 8. Explainability Limitations & Methodological Cautions

### Corrected Terminology
- **Impurity-Based Feature Importance (MDI):** For Random Forest regression, feature importances are computed via Mean Decrease in Impurity (variance reduction across tree splits). **The term "Gini importance" is strictly avoided**, as Gini impurity applies exclusively to categorical classification.
- **Permutation Importance:** Computed on held-out validation folds to assess how feature shuffling degrades performance on unseen scaffolds.
- **Substructure Mapping:** RDKit's `AdditionalOutput` / `bitInfo` will map top predictive bits back to root atoms and atomic radii.

### Critical Methodological Limitations & Cautions
1. **Bit Collision Ambiguity:** A 2048-bit Morgan fingerprint hashes circular atom environments into 2048 buckets. Multiple chemically distinct substructures frequently hash to the exact same bit index (bit collision). A high-importance bit cannot be attributed to a single chemical fragment with certainty without verifying collision frequencies across the dataset.
2. **Non-Causal Interpretation:** High feature importance indicates that a bit was statistically useful for reducing variance in the tree ensemble. It **does not prove** that the corresponding chemical group directly participates in binding, hydrogen bonding, or van der Waals interactions with EGFR kinase residues.
3. **Language Standard:** The report and codebase will use strictly cautious terminology:
   - Use: *"model-associated structural patterns"*, *"candidate substructure associations"*, *"statistically prioritized fingerprint bits"*.
   - Never use: *"EGFR pharmacophore confirmation"*, *"proven binding mechanism"*, *"causal bioactivity driver"*.

---

## 9. Applicability Domain Calibration & Separate Uncertainty Estimation

### Applicability Domain (AD) Specification
The applicability domain defines the chemical space boundary within which the model was trained, based strictly on training set structural coverage:

1. **Distance Metric:** For any query compound $q$, compute its Tanimoto similarity to all training set compounds. Let $S_{\text{max}}(q)$ be the maximum similarity to the nearest training neighbor, and define the distance:
   $$D(q) = 1 - S_{\text{max}}(q)$$
2. **Threshold Calibration Strictly from Training Data (Excluding Self-Similarity):**
   - For every compound $i$ in the training partition, compute its nearest-neighbor distance to all *other* compounds in the training partition:
     $$D(i) = 1 - \max_{j \in \text{Train}, j \ne i} S(i, j)$$
   - **Self-similarity ($S(i, i) = 1.0$) is strictly excluded.**
   - From this empirical distribution $\{D(i)\}_{i \in \text{Train}}$, compute the 90th percentile ($D_{90}$) and 99th percentile ($D_{99}$).
   - The held-out scaffold test set **never influences** these thresholds.
3. **Exact Categorization Boundaries:**
   - **`INSIDE_DOMAIN`:** $D(q) \le D_{90}$ (query is structurally well-represented in training space).
   - **`BORDERLINE`:** $D_{90} < D(q) \le D_{99}$ (query is at the structural periphery of training data).
   - **`OUTSIDE_DOMAIN`:** $D(q) > D_{99}$ (query is structurally remote from training data; high extrapolation risk).
4. **Methodological Caveat:** High chemical similarity ($D \le D_{90}$) indicates structural proximity, **not** guaranteed prediction accuracy. Activity cliffs (where minor structural changes produce large potency shifts) frequently occur within the applicability domain.

### Separate Prediction Uncertainty Estimation
Uncertainty estimation will be evaluated as a distinct metric from applicability domain distance:
- **Ensemble Disagreement Indicator:** For Random Forest and Extra Trees, calculate the standard deviation across individual tree predictions:
  $$\sigma_{\text{trees}}(x) = \sqrt{\frac{1}{T}\sum_{t=1}^T \left(f_t(x) - \bar{f}(x)\right)^2}$$
- **Terminology:** This will be designated an **ensemble disagreement indicator**, **not a calibrated confidence interval**.
- **Optional Prediction Interval:** If a formal prediction interval is proposed, we will evaluate split-conformal regression calibrated strictly on held-out validation folds, verifying empirical coverage on test data. If not empirically justified, it will remain optional.

---

## 10. Jupyter & Developer Environment Setup

### Kernel Configuration
- **Kernel Name:** `drugaffinity-venv`
- **Display Name:** `Python 3.13 (DrugAffinity .venv)`
- **Environment Parity:** Uses the existing `.venv` (`D:\DrugAffinity\.venv\Scripts\python.exe`), ensuring 100% bitwise parity with backend services.
- **Dependency Policy:** Install `ipykernel` into `.venv`. Matplotlib 3.11.2 is already installed and fully capable of generating scientific plots; `seaborn` will **not** be installed unless a specific, justified requirement emerges.

### Kernel Registration & Verification Commands
```powershell
# 1. Install ipykernel in project virtual environment
.\.venv\Scripts\python -m pip install ipykernel

# 2. Register the kernel in user Jupyter configuration
.\.venv\Scripts\python -m ipykernel install --user --name drugaffinity-venv --display-name "Python 3.13 (DrugAffinity .venv)"

# 3. Verification inside JupyterLab:
# Run in first notebook cell to confirm correct interpreter:
import sys
assert "DrugAffinity\\.venv" in sys.executable, f"Incorrect kernel: {sys.executable}"
print("Verified Kernel:", sys.executable)
```

### Notebook Execution Standards
- All notebooks must execute top-to-bottom without manual intervention.
- All file access uses relative paths via repository root discovery.
- All reusable data cleaning, splitting, training, and evaluation logic will be imported from `backend/ml/`, avoiding copy-pasted code blocks across notebook cells.

---

## 11. Backend Deployment Approval Gate

**Mandatory Restriction:** Plan 4.6 (FastAPI prediction endpoints) will **not** be initiated until a formal evaluation checkpoint is completed and approved.

### Formal Approval Gate Requirements:
1. Final dataset and sample-weighted duplicate policy are fully documented and audited.
2. Automated tests confirm **0% scaffold leakage** and **0% structure leakage**.
3. Scaffold-grouped cross-validation of all candidate models is complete.
4. Generalization gap on the held-out scaffold test set is documented.
5. Explainability limitations, bit collision caveats, and applicability domain boundaries are documented.
6. A formal Model Selection & Evaluation Report is reviewed and **explicitly approved by the user**.

### API Architecture Requirements (for Plan 4.6):
- Strict field separation: `predicted_pic50`, `estimated_ic50_nm`, `applicability_domain_status`, `ensemble_disagreement` ($\sigma_{\text{trees}}$), `max_reference_similarity` (Tanimoto to Gefitinib), and `experimental_records` (if input matches an existing library compound).
- Model provenance metadata exposed: model type, training timestamp, training dataset SHA-256 hash.
- Prominent scientific disclaimer on all responses:
  > *"Predicted pIC50 and estimated IC50 values are statistical machine learning approximations derived from historical in vitro EGFR assay datasets. Computational predictions do not confirm biological activity, target binding, selectivity, or clinical efficacy."*

---

## 12. Phase 4 Implementation Plan Breakdown

```
Phase 4: Machine Learning Bioactivity Pipeline & Generalization Evaluation
│
├── Plan 4.1: Jupyter Integration, Environment Setup & Exploratory Data Analysis
│     ├── Install ipykernel in .venv and register kernel (drugaffinity-venv)
│     ├── Create notebooks/phase4/01_eda_and_activity_distributions.ipynb
│     ├── Analyze potency distribution, dynamic range, and duplicate structure variance
│     └── Deliverables: Registered kernel, verified reproducible EDA notebook.
│
├── Plan 4.2: ML Dataset Construction, Sample Weighting & Scaffold Splitting
│     ├── Implement backend/ml/dataset_prep.py (sample-weighted records, discordant & zinc exclusion)
│     ├── Implement backend/ml/scaffold.py (custom ScaffoldGroupKFold & acyclic CV isolation)
│     ├── Chemical audit & sensitivity design for [Zn+2] and Sulforaphane
│     ├── Generate data/ml/egfr/ manifests (weighted dataset, scaffold splits, random splits)
│     ├── Create notebooks/phase4/02_scaffold_analysis_and_splits.ipynb
│     ├── Implement tests/test_ml_dataset_and_splits.py (scaffold and structure leakage tests)
│     └── Deliverables: Tested dataset preparation and zero-leakage scaffold splitting.
│
├── Plan 4.3: Model Training Framework & Scaffold-Aware Cross-Validation
│     ├── Implement backend/ml/models.py (Dummy, RidgeCV, RandomForest, ExtraTrees, HistGradientBoosting)
│     ├── Implement backend/ml/training.py with custom ScaffoldGroupKFold hyperparameter tuning
│     ├── Compare sample-weighted record training vs. sensitivity training with [Zn+2] and consensus averaging
│     ├── Create notebooks/phase4/03_baseline_model_comparisons.ipynb
│     ├── Implement tests/test_ml_training.py (reproducibility and fold isolation tests)
│     └── Deliverables: Tested model training framework; CV benchmark comparison.
│
├── Plan 4.4: Generalization Evaluation Suite, Residual Diagnostics & Error Analysis
│     ├── Implement backend/ml/evaluation.py (structure-weighted MAE, RMSE, R2, MedAE, Pearson, Spearman)
│     ├── Implement backend/ml/plots.py (parity plots, residual plots, generalization gap charts)
│     ├── Create notebooks/phase4/04_generalization_and_residual_diagnostics.ipynb
│     ├── Generate models/egfr/evaluation_report.json documenting generalization gap
│     ├── Implement tests/test_ml_evaluation.py
│     └── Deliverables: Tested evaluation suite; documented generalization gap report.
│
├── Plan 4.5: Feature Importance, Substructure Attribution & Applicability Domain
│     ├── Implement backend/ml/explainability.py (MDI, permutation importance, bit-to-fragment mapping)
│     ├── Implement backend/ml/applicability_domain.py (k-NN Tanimoto D90/D99 & ensemble disagreement)
│     ├── Create notebooks/phase4/05_feature_importance_and_explainability.ipynb
│     ├── Document bit collision caveats and non-causal interpretation guidelines
│     ├── Implement tests/test_ml_explainability.py
│     └── Deliverables: Explainability & applicability domain modules; documentation of limitations.
│
└── [FORMAL APPROVAL GATE: User review of Model Evaluation Report before deployment]
      │
      └── Plan 4.6: Model Serialization, Inference Service & FastAPI Endpoints
            ├── Serialize finalized model, metadata, and feature configuration under models/egfr/
            ├── Implement backend/ml/inference.py (thread-safe BioactivityInferenceService)
            ├── Implement backend/api/routers/predictions.py & backend/api/schemas/predictions.py
            ├── Register prediction router in backend/main.py
            ├── Implement tests/test_api_predictions.py
            ├── Verify all 7 scientific artifact SHA-256 hashes remain 100% bitwise intact
            ├── Verify full regression suite passes (223 existing + new Phase 4 tests)
            └── Update README.md, .gsd/ROADMAP.md, and .gsd/STATE.md.
```

---

## 13. Deliverables & Measurable Acceptance Criteria

### Tangible Deliverables
1. **Python Modules:**
   - `backend/ml/dataset_prep.py`
   - `backend/ml/scaffold.py`
   - `backend/ml/models.py`
   - `backend/ml/training.py`
   - `backend/ml/evaluation.py`
   - `backend/ml/plots.py`
   - `backend/ml/explainability.py`
   - `backend/ml/applicability_domain.py`
   - `backend/ml/inference.py`
   - `backend/api/routers/predictions.py`
   - `backend/api/schemas/predictions.py`
2. **Jupyter Notebooks:**
   - Five documented, reproducible notebooks under `notebooks/phase4/`.
3. **Data & Model Artifacts:**
   - `data/ml/egfr/EGFR_ml_dataset.csv` (sample-weighted records)
   - `data/ml/egfr/EGFR_scaffold_splits.json`
   - `data/ml/egfr/EGFR_random_splits.json`
   - `data/ml/egfr/EGFR_replicate_weighting_manifest.json`
   - `data/ml/egfr/EGFR_discordant_replicates.csv`
   - `data/ml/egfr/EGFR_zinc_sensitivity_manifest.json`
   - `models/egfr/random_forest/model.joblib`
   - `models/egfr/random_forest/model_metadata.json`
   - `models/egfr/random_forest/evaluation_report.json`
4. **Test Suites:**
   - Comprehensive pytest tests covering dataset preparation, structure-aware sample weighting, scaffold leakage prevention, training fold isolation, structure-weighted evaluation metrics, explainability, applicability domain boundaries, and prediction API endpoints.

### Mandatory Acceptance Criteria
- [ ] **Artifact Preservation:** All 7 core dataset and fingerprint SHA-256 baselines remain 100% bitwise identical.
- [ ] **Zero Structure Leakage:** Zero identical standardized structures appear across train, validation, or test partitions.
- [ ] **Zero Scaffold Leakage:** Mathematically 0% of cyclic Bemis–Murcko scaffolds in the validation or test sets appear in the training set.
- [ ] **Sample Weight Sum Invariant:** Total sample weight across the 5,563 retained primary records equals exactly 5,528.0 ($w_s = 1.0$ per unique structure).
- [ ] **Structure-Weighted Evaluation:** Primary evaluation metrics ($\text{MAE}_w$, $\text{RMSE}_w$, $R^2_w$, $\text{MedAE}_s$, $r_w$, $\rho_s$) assign equal aggregate weight to each unique standardized structure.
- [ ] **Acyclic CV Policy Enforced:** Acyclic compounds remain in the fitting subset and are excluded from validation scoring.
- [ ] **Scaffold-Grouped Cross-Validation:** Hyperparameter tuning is conducted strictly using custom `ScaffoldGroupKFold` on the training partition without test set leakage.
- [ ] **Chemical Audit & Sensitivity Analysis:** Zinc dication is excluded from the primary dataset with documented rationale; sensitivity analysis evaluates model training with vs. without it.
- [ ] **Honest Model Reporting:** All evaluated models (including baselines that fail to improve) are reported.
- [ ] **Scientific Terminology:** Regression feature importances are identified as MDI (never Gini); bit collisions and non-causal limitations are explicitly documented; tree variance is labeled as an ensemble disagreement indicator.
- [ ] **Applicability Domain Calibration:** AD thresholds ($D_{90}$, $D_{99}$) are derived strictly from training data excluding self-similarity; test set never influences thresholds.
- [ ] **Regression Test Invariant:** All 223 pre-existing tests continue to pass with zero regressions.
- [ ] **Approval Gate Enforcement:** Plan 4.6 implementation does not commence until the Model Evaluation Report is approved.

---

## 14. Scope Boundaries & Explicit Exclusions

- **No Deep Learning / GNNs / PLMs:** Excluded from Phase 4; focused exclusively on tabular/ensemble modeling on verified Morgan fingerprints.
- **No Molecular Docking or Dynamics:** Physical simulation is excluded from Milestone v1.0.
- **No Generative AI / De Novo Molecule Generation:** Generative modeling is reserved for future phases.
- **Single Target Focus:** Implementation is verified on human EGFR, while maintaining target-agnostic interfaces.
- **Zero Production Implementation During Planning:** No production files modified or created during this planning turn.

---

**Standing by for user review and explicit approval of this final amended Phase 4 proposal before proceeding with Plan 4.1.**
