---
phase: 4
plan: 4.4
version: 1.3.4
updated: 2026-11-14T00:05:00+05:30
status: proposal_revision_awaiting_user_approval
title: Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain
prerequisites:
  - Plan 4.1 (Jupyter Integration, Environment Setup & Exploratory Data Analysis)
  - Plan 4.2 (ML Dataset Construction, Sample Weighting & Bemis–Murcko Scaffold Splitting)
  - Plan 4.3 (Model Progression Hierarchy & Scaffold-Aware Cross-Validation - CLOSED & APPROVED)
baseline_tests: 246 passed (0 failed, 1 warning)
target_tests: 260+ passed
---

# Plan 4.4 — Scientific & Architectural Proposal (Version 1.3.4)

**Plan Title:** Held-Out Scaffold Test Evaluation, Model Selection, Explainability & Applicability Domain  
**Target Focus:** Human Epidermal Growth Factor Receptor (EGFR, UniProt P00533, ChEMBL CHEMBL203)  
**Parent Phase:** Phase 4 — Machine Learning Bioactivity Pipeline & Generalization Evaluation  
**Status:** **PROPOSAL REVISION / AWAITING USER APPROVAL**  
**Strict Safeguard:** The outer test set ($N = 1,131$ records, 1,105 unique structures, 238 scaffolds, aggregate weight $= 1,105.0$) remains **STRICTLY LOCKED, UNSEEN, AND UNTOUCHED** throughout this revision. No model fitting on the outer train partition, no prediction generation on test compounds, and no test evaluation has occurred.

---

## Revision History

| Version | Date | Status | Description of Revisions |
|---|---|---|---|
| **1.0.0** | 2026-11-13 | Draft | Initial proposal for Plan 4.4 generalization evaluation and model selection. |
| **1.3.0** | 2026-11-13 | Revised | Removed non-rigorous monotonic RF claims; corrected regression MDI terminology; adopted 5-fold inner CV permutation importance; formulated auditable pre-test freeze manifest; added scaffold-level bootstrap CIs; established Plan 3 parity for Morgan substructure extraction. |
| **1.3.1** | 2026-11-13 | Revised | Incorporated final scientific review corrections: non-circular manifest sequence, `scipy.stats.spearmanr` tie-handling, frozen activity tiers, Preferred Option A permutation on all 2,048 bits, regression MDI mathematical formula, reordered explainability, RDKit collision auditing, and bootstrap CI scope. |
| **1.3.2** | 2026-11-13 | Revised | Reconciled pre-test implementation sequence before manifest generation against $H_{\text{code}}$; defined 5-fold cross-validated MDI across inner fold models; formulated structure-weighted permutation importance; refined operational potency tiers; established valid-bootstrap-replicate acceptance rule ($P_{\text{min}} = 0.95$); clarified binary MDI limitations. |
| **1.3.3** | 2026-11-13 | Revised | Preserved structure cohesion during permutation importance across unique molecules; reconciled Git ancestry verification between $H_{\text{code}}$ and approval commit $H_{\text{approval}}$; refined MDI prevalence cautions. |
| **1.3.4** | 2026-11-14 | Current (Awaiting Approval) | **Centralized Evaluation-Critical Paths & Comprehensive Provenance Verification:**<br>1. *Centralized Critical Paths List:* Formally defined evaluation-critical paths: `backend/ml/`, `tests/`, `scripts/`, `requirements.txt`, and `pytest.ini`.<br>2. *Six-Point Provenance Verification:* Enforced explicit checks covering: commit existence ($H_{\text{code}}$), commit ancestry ($H_{\text{code}} \rightarrow H_{\text{approval}} \rightarrow \text{HEAD}$), tracked file clean diffs ($H_{\text{code}}$ vs $H_{\text{approval}}$ and $H_{\text{code}}$ vs HEAD across all critical paths), zero staged/unstaged/untracked changes in critical paths, and SHA-256 match for manifest and all referenced artifacts. |

---

## 1. Executive Summary & Scientific Objectives

Plan 4.4 represents the definitive empirical evaluation milestone for Phase 4. Having established our model progression hierarchy and selected Random Forest as the lead architecture during Plan 4.3 ($\text{Val MAE}_w = 0.6904 \pm 0.0381, \text{Val RMSE}_w = 0.8973 \pm 0.0459, \text{Val } R^2_w = 0.5860 \pm 0.0452, \text{Val } \rho_s = 0.7712 \pm 0.0285$), Plan 4.4 determines whether and how effectively this architecture generalizes to genuinely unseen molecular scaffolds.

### Scientific Objectives:
1. **Objective 1 — Enforce the Pre-Test Freeze Workflow Gate:**  
   Implement all pre-test evaluation and explainability tooling, commit the code to git ($H_{\text{code}}$), calibrate applicability domain thresholds strictly on training structures, and record an immutable pre-test freeze manifest before outer test evaluation is initiated.
2. **Objective 2 — Unbiased Generalization Evaluation on Unseen Scaffolds:**  
   Evaluate the frozen model on the untouched outer scaffold test set ($N=1,131$ records, 1,105 structures, 238 scaffolds) to measure true extrapolative generalization on unseen chemotypes without data snooping, test-set tuning, or selection bias.
3. **Objective 3 — Scaffold-Level Bootstrap Uncertainty Quantification:**  
   Estimate 95% percentile confidence intervals for test $\text{MAE}_w, \text{RMSE}_w, R^2_w$, and $\rho_s$ via scaffold-grouped bootstrap resampling ($B=1{,}000$), preserving compound series grouping and structure weights, with an explicit valid-replicate acceptance rule ($P_{\text{min}} = 0.95$).
4. **Objective 4 — Training-Calibrated Applicability Domain (AD):**  
   Implement a nearest-neighbor Tanimoto distance applicability domain $D(q) = 1 - S_{\max}(q, \text{Train})$ calibrated exclusively on the 4,423 training structures ($D_{90}, D_{99}$, excluding self-similarity). Classify test molecules into *Inside*, *Borderline*, and *Outside* AD, evaluating the empirical relationship between structural novelty and prediction error.
5. **Objective 5 — Leakage-Safe Feature Importance & Substructure Attribution:**  
   Quantify feature importance via 5-fold cross-validated MDI across inner training models and 5-fold inner validation structure-weighted permutation importance across all 2,048 fingerprint bits (enforcing molecular structure cohesion). Map top predictive bits back to chemical substructures via RDKit with bit collision auditing, avoiding unsupported pharmacophore or causal binding claims.
6. **Objective 6 — Standalone Production Model Serialization:**  
   Serialize the finalized trained model and comprehensive metadata bundle (`models/egfr_bioactivity_rf_v1.joblib` and `.meta.json`) with embedded SHA-256 provenance for downstream Phase 5 inference services.

---

## 2. Pre-Test Freeze Manifest Integrity & Provenance Protocol

The Pre-Test Freeze Manifest is an **auditable scientific provenance and workflow-control mechanism**, not a security boundary or tamper-proof barrier. Its sole purpose is to guarantee that model architecture, hyperparameters, feature extraction settings, and applicability-domain thresholds are permanently fixed and verified before the held-out scaffold test labels are accessed.

### Centralized Evaluation-Critical Paths Specification
To ensure unambiguous and exhaustive verification across all stages of the workflow, we define the centralized list of evaluation-critical paths:

```
EVALUATION_CRITICAL_PATHS = [
    ".gsd/PLAN-4.4.md",         # Approved evaluation protocol, scientific safeguards, and unlock conditions
    "backend/ml/",              # Core ML modeling, training, evaluation, domain, and freeze logic
    "backend/cheminformatics/", # Molecular fingerprinting, vector storage, and constants
    "backend/preprocessing/",   # Chemical standardization, cleaning, and activity pipelines
    "backend/datasets/",        # Dataset loaders, compound models, and schemas
    "backend/core/",            # Application settings and platform configuration
    "tests/",                   # Automated test suites verifying leakage, reproducibility, metrics
    "scripts/",                 # Benchmark runners, consensus fold auditors, and notebook generators
    "requirements.txt",         # Pipeline dependency and environment package specifications
    "pytest.ini",               # Test execution configuration and runner options
    "VERSION",                  # Platform release version specification
]
```

### Two-Stage Git Provenance Architecture
To eliminate circular commit dependencies while guaranteeing that no evaluation-critical files drift between the code freeze, the manifest approval, and test execution, we establish two explicit commit references:
- **$H_{\text{code}}$ (Frozen Evaluation-Critical Source-Code Commit):** The exact Git commit hash resulting from completing and committing all pre-test implementation code and unit tests.
- **$H_{\text{approval}}$ (Manifest Approval-Record Commit):** The subsequent Git commit recording the generated pre-test freeze manifest and its independently calculated SHA-256 checksum ($H_{\text{manifest}}$).

```
[Phase A: Implementation & Code Freeze — Sub-Plan 4.4.1]
  1. Implement all pre-test modules: domain.py, freeze.py, explainability.py, evaluation.py, artifacts.py
  2. Implement comprehensive unit tests for all modules
  3. Execute automated test suite; verify 100% pass rate
  4. Commit implementation to Git repository
  5. Record exact Git Commit Hash: H_code
      │
      ▼
[Phase B: Training Execution & Manifest Generation — Sub-Plan 4.4.2]
  6. Calibrate training-only applicability domain thresholds (D90, D99) on 4,423 training structures
  7. Compute 5-fold inner CV MDI and structure-cohesive weighted permutation importance across all 2,048 bits
  8. Execute RDKit Morgan bit environment extraction & collision audit on supporting training molecules
  9. Generate data/ml/egfr/pre_test_freeze_manifest.json embedding H_code, artifact hashes, and AD thresholds
 10. Calculate cryptographic checksum: H_manifest = SHA256(pre_test_freeze_manifest.json)
 11. Record H_manifest independently in version-controlled approval document and commit (Commit: H_approval)
      │
      ▼
[Phase C: Verification Gate & Outer Test Access — Sub-Plan 4.4.3]
 12. Automated Execution Gate executes the Six-Point Provenance Verification:
     (1) The frozen source-code commit H_code exists in Git history (git cat-file -e H_code^{commit})
     (2) Approval commit H_approval descends from H_code (git merge-base --is-ancestor H_code H_approval)
     (3) Zero evaluation-critical tracked files changed between H_code and H_approval:
         git diff --quiet H_code H_approval -- backend/ml/ backend/cheminformatics/ tests/ scripts/ requirements.txt pytest.ini
     (4) Zero evaluation-critical tracked files changed between H_code and current HEAD:
         git diff --quiet H_code HEAD -- backend/ml/ backend/cheminformatics/ tests/ scripts/ requirements.txt pytest.ini
     (5) Zero staged, unstaged, or untracked changes exist in evaluation-critical paths:
         git status --porcelain -- backend/ml/ backend/cheminformatics/ tests/ scripts/ requirements.txt pytest.ini is empty
     (6) The manifest SHA-256 and all referenced artifact hashes match approved disk state
 13. Fit final Random Forest model on full outer training partition (N=4,432)
 14. Unlock outer test set (N=1,131) and evaluate generalization metrics & bootstrap CIs
```

### Manifest Specifications & Documented Fields
The generated `data/ml/egfr/pre_test_freeze_manifest.json` will capture:
1. **Source-Code Provenance:** Frozen pre-test implementation commit hash ($H_{\text{code}}$).
2. **Dataset & Fingerprint Artifact Checksums (SHA-256):**
   - Raw dataset (`data/raw/egfr/EGFR_compounds.csv`): `58205d3f80e2a3157a00ff4cfcca3a8a05e7d0e662c99e701497deb486b34016`
   - Standardized dataset (`data/processed/egfr/EGFR_compounds_standardized.csv`): `e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792`
   - Fingerprint matrix (`data/fingerprints/egfr/EGFR_compounds_fingerprints.csv`): `7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702`
   - Record map (`data/fingerprints/egfr/EGFR_compounds_record_map.csv`): `3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402`
   - Dataset metadata manifest (`data/ml/egfr/dataset_metadata.json`): SHA-256 verification documenting sample weights and duplicate policy.
3. **Scaffold Split Manifest Checksum:**
   - Scaffold split file (`data/ml/egfr/scaffold_split_indices.json`): `5fc7e2ba8bf10a01e1ba78058f12b393f88d9b7c165721d20c1aa0736e73d10e` (guaranteeing $N_{\text{train}} = 4,432$, $N_{\text{test}} = 1,131$).
4. **Model Class & Frozen Hyperparameters:**
   - Class: `sklearn.ensemble.RandomForestRegressor`
   - `n_estimators`: `100`
   - `max_depth`: `None`
   - `min_samples_split`: `2`
   - `min_samples_leaf`: `1`
   - `max_features`: `1.0` (all 2,048 features evaluated per split)
   - `criterion`: `"squared_error"`
   - `random_state`: `42`
   - `n_jobs`: `-1` (with thread lock parity)
5. **Training Population & Structure Weighting Policy:**
   - Total training records: $4,432$
   - Total unique standardized training structures: $4,423$
   - Structure weight invariant: $\sum w_i = 4,423.0$ ($w=1.0$ for singletons, $w=0.5$ for duplicates)
6. **Fingerprint Configuration (Plan 3 Parity):**
   - Type: Morgan (ECFP4 equivalent)
   - Radius: `2`
   - Number of bits: `2048`
   - Chirality: `includeChirality=True`
   - Generator: `rdFingerprintGenerator.GetMorganGenerator`
7. **Applicability Domain Calibration Method & Thresholds:**
   - Metric: k-NN Tanimoto distance $D(q) = 1 - S_{\max}(q, \text{Train})$
   - Training calibration population: 4,423 unique training structures (excluding self-similarity)
   - Calibrated 90th percentile threshold: $D_{90}$
   - Calibrated 99th percentile threshold: $D_{99}$
8. **Runtime Environment & Random Seeds:**
   - Python version, scikit-learn version, RDKit version, numpy version.
   - Master random seed: `42`.

---

## 3. Pre-Test Frozen Operational Potency Tiers

To prevent post-hoc bias or threshold manipulation after viewing test distributions, activity tiers are defined, mathematically bounded, and frozen prior to test evaluation.

### Potency Tier Boundaries
We establish three predefined operational potency tiers based on measured or predicted $\text{pIC}_{50}$ ($\text{pIC}_{50} = 9 - \log_{10}(\text{IC}_{50}\text{ in nM})$):

| Operational Potency Tier | $\text{pIC}_{50}$ Range | Equivalent $\text{IC}_{50}$ Range | Boundary Assignment Rule |
|---|:---:|:---:|---|
| **Weak Measured Activity** | $\text{pIC}_{50} < 6.0$ | $\text{IC}_{50} > 1{,}000\text{ nM}$ ($> 1\,\mu\text{M}$) | Half-open interval: $(-\infty, 6.0)$ |
| **Intermediate Potency** | $6.0 \le \text{pIC}_{50} < 8.0$ | $10\text{ nM} < \text{IC}_{50} \le 1{,}000\text{ nM}$ | Half-open interval: $[6.0, 8.0)$ |
| **High Potency** | $\text{pIC}_{50} \ge 8.0$ | $\text{IC}_{50} \le 10\text{ nM}$ | Half-open interval: $[8.0, \infty)$ |

### Methodological Justification & Study-Specific Convention
1. **Predefined Operational Convention:**  
   These tiers are designated as **predefined operational potency tiers adopted specifically for this study** to structure residual error analyses across dynamic ranges. They are not asserted as universal regulatory or biological constants.
2. **Empirical Consistency with Plan 4.1 EDA:**  
   An empirical code audit confirms that Plan 4.1 EDA (`scripts/generate_eda_notebook.py`, Section 5) established and reported these exact numerical thresholds to characterize the EGFR compound distribution:
   - Weak: $1{,}842$ records ($33.1\%$)
   - Intermediate: $2{,}632$ records ($47.3\%$)
   - Highly Potent: $1{,}089$ records ($19.6\%$)
   - Total: $5{,}563$ primary records ($100.0\%$)
3. **Kinase Screening Context:**  
   In early kinase medicinal chemistry screening, $1\,\mu\text{M}$ ($\text{pIC}_{50} = 6.0$) is a common heuristic cutoff separating primary screening hits from inactive molecules, while $10\,\text{nM}$ ($\text{pIC}_{50} = 8.0$) represents a standard nanomolar potency milestone for optimized kinase lead compounds.
4. **Deterministic Boundary Assignment Rule:**  
   Exact boundary points are resolved deterministically using half-open intervals $[a, b)$. A compound with measured $\text{pIC}_{50} = 6.000$ maps to **Intermediate Potency**; a compound with $\text{pIC}_{50} = 8.000$ maps to **High Potency**.
5. **Pre-Evaluation Freeze:**  
   These boundaries are hard-coded in `backend/ml/evaluation.py` and frozen before test labels are accessed.

---

## 4. Structure-Weighted Held-Out Scaffold Generalization Evaluation

All outer test evaluations strictly mirror the structure-aware sample weighting policy defined in Plan 4.2 and audited in Plan 4.3.

### Test Partition Composition
- Total test records: $N_{\text{test}} = 1,131$
- Unique standardized test structures: $S_{\text{test}} = 1,105$
- Non-empty Bemis–Murcko scaffolds: $238$
- Aggregate structure weight: $\sum_{i=1}^{1131} w_i = 1,105.0$ ($w=1.0$ for singletons, $w=0.5$ for duplicate records)
- Zero scaffold leakage: $0\%$ overlap between test scaffolds and training scaffolds.

### Primary Structure-Weighted Metric Equations
For $N$ records belonging to $S$ unique structures, where record $i$ has experimental label $y_i$, model prediction $\hat{y}_i = \hat{y}_{s(i)}$ (since identical structures yield identical fingerprints), and structure-normalized sample weight $w_i \in \{1.0, 0.5\}$ with $W = \sum_{i=1}^N w_i = S$:

1. **Weighted Mean Absolute Error ($\text{MAE}_w$):**
   $$\text{MAE}_w = \frac{1}{W} \sum_{i=1}^N w_i \left| y_i - \hat{y}_i \right|$$
2. **Weighted Root Mean Squared Error ($\text{RMSE}_w$):**
   $$\text{RMSE}_w = \sqrt{\frac{1}{W} \sum_{i=1}^N w_i \left( y_i - \hat{y}_i \right)^2}$$
3. **Weighted Coefficient of Determination ($R^2_w$):**
   $$R^2_w = 1 - \frac{\sum_{i=1}^N w_i \left( y_i - \hat{y}_i \right)^2}{\sum_{i=1}^N w_i \left( y_i - \bar{y}_w \right)^2}, \quad \text{where } \bar{y}_w = \frac{1}{W} \sum_{i=1}^N w_i y_i$$
4. **Structure-Level Median Absolute Error ($\text{MedAE}_s$):**
   For each unique structure $s \in \{1, \dots, S\}$, let its mean experimental label be $\bar{y}_s = \frac{1}{m_s} \sum_{k=1}^{m_s} y_{s,k}$. The structure-level absolute error is $E_s = |\bar{y}_s - \hat{y}_s|$.
   $$\text{MedAE}_s = \text{median}\left(\{E_s\}_{s=1}^S\right)$$
   *(Note: $\text{MedAE}_s$ is reported as a primary robust point estimate).*
5. **Weighted Pearson Correlation Coefficient ($r_w$):**
   $$r_w = \frac{\sum_{i=1}^N w_i (y_i - \bar{y}_w)(\hat{y}_i - \bar{\hat{y}}_w)}{\sqrt{\sum_{i=1}^N w_i (y_i - \bar{y}_w)^2} \sqrt{\sum_{i=1}^N w_i (\hat{y}_i - \bar{\hat{y}}_w)^2}}$$
6. **Structure-Level Spearman Rank Correlation ($\rho_s$):**
   To correctly handle potential tied ranks in experimental structure-level mean labels $\bar{y}_s$ or Random Forest predictions $\hat{y}_s$, the simplified formula ($1 - \frac{6 \sum d^2}{n(n^2-1)}$) is **strictly rejected**.  
   The implementation mandates `scipy.stats.spearmanr` (which computes Pearson correlation on fractional average ranks):
   $$\rho_s = \text{spearmanr}\left(\{\bar{y}_s\}_{s=1}^S, \{\hat{y}_s\}_{s=1}^S\right).\text{statistic}$$
   This exact calculation is applied to the primary test evaluation, every bootstrap replicate, and all ranking analyses.

---

## 5. Scaffold-Grouped Bootstrap Uncertainty Quantification & Acceptance Rule

To provide rigorous, non-parametric 95% confidence intervals reflecting chemical series sampling variance, we utilize **Scaffold-Grouped Bootstrap Resampling**.

### Resampling Protocol
1. **Cluster Definition:** Resampling is performed over intact Bemis–Murcko scaffold clusters. The $238$ test scaffolds constitute the resampling clusters $\{C_1, C_2, \dots, C_{238}\}$.
2. **Requested Replicates:** $B_{\text{requested}} = 1{,}000$ independent bootstrap iterations.
3. **Resampling with Replacement:** For iteration $b \in \{1, \dots, 1000\}$, sample 238 scaffold clusters with replacement:
   $$C^{(b)} = \{C_{k_1}, C_{k_2}, \dots, C_{k_{238}}\}, \quad k_j \sim \text{Uniform}(\{1, \dots, 238\})$$
4. **Preservation of Structure Weights & Multiplicities:** When scaffold cluster $C_k$ is selected $m$ times, all member records are replicated $m$ times, retaining their intrinsic structure-normalized sample weights $w_i$.
5. **Metric Calculation on Resampled Partitions:** On each resampled partition, evaluate:
   $$\theta^{(b)} = \left[ \text{MAE}_w^{(b)}, \text{RMSE}_w^{(b)}, {R^2_w}^{(b)}, \rho_s^{(b)} \right]$$

### Valid-Bootstrap-Replicate Acceptance Rule
To guarantee statistical rigor and prevent distorted confidence intervals caused by resample degeneracy:
1. **Tracking Replicate Validity:** For each metric $m \in \{ \text{MAE}_w, \text{RMSE}_w, R^2_w, \rho_s \}$, record:
   - $B_{\text{valid}}(m)$: Number of bootstrap replicates where metric evaluates to a valid finite real number (not NaN, not Inf, non-zero target variance for $R^2_w$ and $\rho_s$).
   - $B_{\text{invalid}}(m)$: Number of replicates where metric is undefined.
2. **Minimum Valid Proportion ($P_{\text{min}}$):**
   - We establish $P_{\text{min}} = 0.95$ (at least 950 valid replicates out of 1,000, or $95.0\%$).
3. **Interval Calculation vs. Unavailability Threshold:**
   - **If $B_{\text{valid}}(m) / B_{\text{requested}} \ge P_{\text{min}}$:** The 95% percentile confidence interval is calculated strictly from the valid replicates:
     $$\text{CI}_{95\%} = \left[ Q_{0.025}\left(\{\theta^{(b)}\}_{b \in \text{valid}}\right), \; Q_{0.975}\left(\{\theta^{(b)}\}_{b \in \text{valid}}\right) \right]$$
   - **If $B_{\text{valid}}(m) / B_{\text{requested}} < P_{\text{min}}$:** The confidence interval is reported as **UNAVAILABLE** due to excessive sample degeneracy, reporting the exact valid count and explaining the cause.
4. **No Silent Discarding:** $B_{\text{requested}}, B_{\text{valid}}$, and $B_{\text{invalid}}$ are reported explicitly in the evaluation report; invalid replicates are never silently dropped or imputed.

### Primary Reporting Scope
- **Formal 95% Bootstrap CIs:** $\text{MAE}_w, \text{RMSE}_w, R^2_w$, and $\rho_s$.
- **Primary Point Estimates:** Structure-level $\text{MedAE}_s$ and weighted Pearson $r_w$ are reported as canonical point estimates.

---

## 6. Training-Calibrated Applicability Domain (AD) Specification

The applicability domain (AD) quantifies structural novelty relative to the training space and establishes whether prediction errors correlate with chemical distance.

### Distance Metric Formulation
For any query molecule $q$ with 2048-bit Morgan fingerprint $x_q$, define the structural distance as the complement of the maximum Tanimoto similarity to any compound in the training partition:
$$D(q) = 1 - \max_{j \in \text{Train}} T(x_q, x_j)$$

### Training Calibration Protocol (Strict Exclusion of Self-Similarity)
Thresholds are calibrated exclusively on the $S_{\text{train}} = 4,423$ unique training structures:
1. For each training structure $i \in \{1, \dots, 4423\}$, calculate its nearest-neighbor distance to all *other* training structures:
   $$D(i) = 1 - \max_{j \in \text{Train}, j \ne i} T(x_i, x_j)$$
   **Self-similarity ($T(x_i, x_i) = 1.0$) is strictly excluded.**
2. Compute empirical percentiles from the resulting training distance distribution $\{D(i)\}_{i=1}^{4423}$:
   - $D_{90}$: 90th percentile of training nearest-neighbor distances.
   - $D_{99}$: 99th percentile of training nearest-neighbor distances.
3. The outer test set has **zero influence** on $D_{90}$ and $D_{99}$.

### Domain Categorization Boundaries
Test compounds are classified based on their nearest training neighbor distance $D(q)$:
- **`IN_DOMAIN`:** $D(q) \le D_{90}$ (structurally well-represented; standard interpolation regime).
- **`BORDERLINE`:** $D_{90} < D(q) \le D_{99}$ (structural periphery of training space; mild extrapolation).
- **`OUT_OF_DOMAIN`:** $D(q) > D_{99}$ (chemically remote from training data; high extrapolation risk).

### Separate Ensemble Disagreement Indicator
For each test compound, calculate the standard deviation across individual tree predictions:
$$\sigma_{\text{trees}}(x) = \sqrt{\frac{1}{T}\sum_{t=1}^T \left(f_t(x) - \bar{f}(x)\right)^2}$$
- **Designation:** Formally designated as an **ensemble disagreement indicator**, **not a calibrated predictive uncertainty, prediction confidence, Bayesian credible interval, or conformal prediction interval**. Structural similarity to the training set does not establish calibrated prediction confidence.

---

## 7. 5-Fold Cross-Validated MDI & Structure-Cohesive Permutation Framework

Feature importance analysis provides transparency into the trained ensemble's decision surface while adhering strictly to scientific limits.

### 1. 5-Fold Cross-Validated Mean Decrease in Impurity (MDI)
To evaluate MDI feature importance consistently before final model fitting:
1. **Fold-Level MDI Extraction:** Fit Random Forest models independently on each of the 5 approved inner training folds from Plan 4.3 (using each fold's inner training partition).
2. **Impurity Metric Formulation:** In scikit-learn `RandomForestRegressor` with `criterion="squared_error"`, node impurity $H(Q_m)$ at node $m$ with weighted samples $Q_m$ is the sample-weighted variance:
   $$H(Q_m) = \frac{1}{W_m} \sum_{i \in Q_m} w_i (y_i - \bar{y}_m)^2, \quad \bar{y}_m = \frac{1}{W_m} \sum_{i \in Q_m} w_i y_i, \quad W_m = \sum_{i \in Q_m} w_i$$
   When node $m$ splits on feature $j$ into left child $Q_L$ and right child $Q_R$, the weighted impurity decrease is:
   $$\Delta H(m) = \frac{W_m}{W_{\text{total}}} \left[ H(Q_m) - \frac{W_L}{W_m} H(Q_L) - \frac{W_R}{W_m} H(Q_R) \right]$$
   For fold model $k$, total importance for feature $j$ is aggregated across all $T=100$ trees:
   $$\text{MDI}_{k, j} = \frac{1}{T} \sum_{t=1}^T \sum_{m \in t, v(m) = j} \Delta H(m), \quad \sum_{j=1}^{2048} \text{MDI}_{k, j} = 1.0$$
3. **Cross-Validated Aggregation:** Aggregate across the 5 inner fold models:
   $$\overline{\text{MDI}}_j = \frac{1}{5} \sum_{k=1}^5 \text{MDI}_{k, j}, \quad \text{SD}(\text{MDI}_j) = \sqrt{\frac{1}{4}\sum_{k=1}^5 \left(\text{MDI}_{k, j} - \overline{\text{MDI}}_j\right)^2}$$
4. **Distinction from Final Full-Model MDI:** This cross-validated MDI analysis is clearly distinguished from any optional descriptive MDI analysis of the final full-training model fit in Sub-Plan 4.4.3. Final-model MDI will **never** be described as a cross-validation result.

### 2. Methodological MDI Feature-Prevalence & Collinearity Cautions
Because all 2,048 Morgan fingerprint features are binary (0 or 1), they share identical cardinality. Scientifically rigorous interpretation of MDI requires noting:
- **Prevalence Influences Splitting Opportunities:** Differences in fingerprint-bit prevalence can influence the frequency with which features are available for useful tree splits throughout ensemble induction. However, the exact relationship between bit prevalence and impurity reduction is model- and dataset-dependent; high prevalence does not universally guarantee high MDI.
- **Correlated / Overlapping Environments:** Circular atom environments with overlapping radii (e.g., radius 1 sub-environment vs. radius 2 extended environment) often activate together, distributing and diluting impurity reduction across related bits.
- **Ranking Instability:** Individual bit rankings may therefore be unstable or difficult to interpret in isolation without examining feature correlations and collision frequencies.
- **Statistical vs. Causal:** Impurity-based importance is an internal model-dependent metric of variance reduction, not a physical or causal explanation of ligand-receptor interactions.

### 3. Structure-Cohesive Inner Validation Permutation Importance
The primary dataset contains multiple experimental records for some unique molecular structures. Independent record-level permutation would break the fundamental principle that identical chemical structures yield identical Morgan fingerprints, synthesizing physically impossible artificial observations. 

To preserve molecular structure cohesion, permutation importance is evaluated across **unique structures** in each inner validation fold:

1. **Structure Grouping:** In inner validation fold $k$, identify all unique molecular structures using the approved structure identifier/hash. Let $S_k$ be the set of unique structures in fold $k$.
2. **Baseline Calculation:** Calculate baseline validation error $\text{MAE}_{w, k}(\text{baseline})$ using validation-fold structure weights $w_i$.
3. **Structure-Level Permutation Protocol:** For every bit $j \in \{0, \dots, 2047\}$:
   - Permute the bit values of bit $j$ across the unique structures $S_k$.
   - **Propagate Permuted Bit Values:** For each unique structure $s \in S_k$, assign its permuted bit value $x_{s, j}^{(\text{perm})}$ to **all experimental replicate records** belonging to structure $s$.
   - Keep all other 2,047 fingerprint bits completely unchanged.
   - Compute permuted validation error $\text{MAE}_{w, k}(\text{permuted bit } j)$ across all records using structure weights $w_i$.
   - Measure weighted error degradation:
     $$\Delta \text{MAE}_{w, k}(j) = \text{MAE}_{w, k}(\text{permuted bit } j) - \text{MAE}_{w, k}(\text{baseline})$$
4. **Cross-Fold Aggregation:** Aggregate across the 5 inner validation folds:
   $$\overline{\Delta \text{MAE}}_w(j) = \frac{1}{5} \sum_{k=1}^5 \Delta \text{MAE}_{w, k}(j), \quad \text{SD}_w(j) = \sqrt{\frac{1}{4}\sum_{k=1}^5 \left(\Delta \text{MAE}_{w, k}(j) - \overline{\Delta \text{MAE}}_w(j))^2\right)}$$
5. **Bit Sign Consistency Reporting:** Report the number of folds (out of 5) where bit $j$ yields positive ($\Delta \text{MAE}_w > 0$), zero ($\Delta \text{MAE}_w = 0$), or negative ($\Delta \text{MAE}_w < 0$) importance.
6. **Collinearity Caveat:** Document that collinearity between circular fingerprint bits can dilute permutation importance across correlated features.
7. **Outer Test Isolation:** Outer test data is **never accessed** or permuted for feature selection.

---

## 8. RDKit Morgan Bit-Environment Extraction Rigor & Collision Auditing

To visually and chemically interpret statistically prioritized bits, we map folded Morgan bits back to circular atom environments using RDKit with exact Plan 3 parity.

### Exact Plan 3 Configuration Parity
- **Generator:** `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)`
- **Radius:** 2 (capturing atom environments up to 4 bonds across; ECFP4 equivalent).
- **Bit Space:** 2,048 bits.
- **Chirality:** Explicitly enabled.

### Bit Extraction Protocol
For each prioritized bit $b$:
1. **Extraction via `AdditionalOutput`:** Re-generate fingerprints on supporting training molecules using `AdditionalOutput` / `bitInfoMap` to capture `(central_atom_idx, radius)` tuples activating bit $b$.
2. **Bit Collision Auditing:**
   - Multiple chemically distinct substructures frequently hash to the exact same folded bit index (bit collision).
   - The extraction tool will iterate over all supporting training compounds activating bit $b$, extract the canonical SMILES/SMARTS of the underlying fragment, and calculate the **collision frequency** (number of distinct chemical environments hashing to bit $b$).
3. **Representative Environment Selection:**
   - Record the `molecule_chembl_id`, central atom, and radius for all instances.
   - Designate the most frequently occurring environment as the **representative environment**, while reporting the total number of distinct colliding environments.
4. **2D Depiction Generation:**
   - Render 2D SVG/PNG depictions of the representative environment using `rdkit.Chem.Draw.DrawMorganBit`.
5. **Mandatory Scientific Disclaimer:**
   > *"A folded Morgan fingerprint bit represents a hashed circular environment and does not possess a single unique chemical interpretation. Statistical association of a bit with potency does not establish a causal pharmacophore or physical binding mechanism with EGFR kinase residues."*

---

## 9. Architectural Design & Implementation Sequencing

The workflow is organized into four distinct, non-overlapping phases, ensuring complete implementation code freeze precedes manifest generation:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Sub-Plan 4.4.1: Pre-Test Core Modules Implementation & Unit Tests      │
│ - Implement backend/ml/domain.py (AD distance, D90/D99, no self-sim)   │
│ - Implement backend/ml/freeze.py (PreTestManifestBuilder, Git verifier)│
│ - Implement backend/ml/explainability.py (MDI CV, perm MAE_w, RDKit)   │
│ - Implement backend/ml/evaluation.py (metrics, spearmanr, bootstrap)   │
│ - Implement backend/ml/artifacts.py (model serialization utilities)    │
│ - Implement all unit tests in tests/test_ml_*.py                       │
│ - Commit entire implementation to Git repository (Git Hash: H_code)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Sub-Plan 4.4.2: Training Execution & Pre-Test Freeze Manifest          │
│ - Calibrate training-only AD thresholds (D90, D99) on 4,423 structures │
│ - Compute 5-fold inner CV MDI and structure-cohesive permutation imp   │
│ - Execute RDKit Morgan bit extraction & collision audit on train data  │
│ - Generate data/ml/egfr/pre_test_freeze_manifest.json using H_code     │
│ - Compute SHA-256(manifest) = H_manifest; record in approval doc       │
│ - Commit approval record to Git repository (Git Hash: H_approval)      │
│ - Outer test set remains STRICTLY LOCKED AND UNTOUCHED                 │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Sub-Plan 4.4.3: Six-Point Provenance Verification & Outer Test Access  │
│ - Automated Execution Gate:                                            │
│     * (1) Verify H_code exists in Git history                          │
│     * (2) Verify H_approval descends from H_code                       │
│     * (3) Verify clean diff H_code vs H_approval across critical paths │
│     * (4) Verify clean diff H_code vs HEAD across critical paths       │
│     * (5) Verify zero staged/unstaged/untracked in critical paths      │
│     * (6) Verify H_manifest matches pre_test_freeze_manifest.json      │
│ - Fit final Random Forest on full outer training partition (N=4,432)   │
│ - Unlock outer test evaluation workflow (N=1,131 records, 1,105 comps) │
│ - Compute structure-weighted metrics (MAE_w, RMSE_w, R2_w, MedAE_s)    │
│ - Compute structure-level Spearman (scipy.stats.spearmanr)             │
│ - Execute 1,000 scaffold bootstrap replicates; apply P_min >= 0.95 rule│
│ - Conduct residual diagnostics, error vs AD distance, operational tiers│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Sub-Plan 4.4.4: Serialization, Research Notebook & Full Regression     │
│ - Serialize finalized model artifact models/egfr/random_forest/        │
│ - Execute notebooks/phase4/04_held_out_scaffold_test_evaluation.ipynb  │
│ - Run full regression test suite (246 baseline + new tests)            │
│ - Verify bitwise immutability of 7 canonical Phase 2/3 artifacts       │
│ - Compile comprehensive Plan 4.4 Completion & Verification Report      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 10. Methodology Flowchart

```mermaid
flowchart TD
    subgraph S1["Sub-Plan 4.4.1: Pre-Test Implementation & Code Freeze"]
        CODE["Implement domain.py, freeze.py,\nexplainability.py, evaluation.py, artifacts.py"] --> UNIT["Execute Unit Test Suite\ntest_ml_*.py"]
        UNIT --> COMMIT["Commit Implementation to Git\nRecord Commit Hash: H_code"]
    end

    subgraph S2["Sub-Plan 4.4.2: Training Execution & Manifest Generation"]
        COMMIT --> AD["Calibrate AD Thresholds (D90, D99)\non 4,423 Training Structures"]
        COMMIT --> CV_MDI["5-Fold Cross-Validated MDI\nMean & SD across 5 Inner Fold Models"]
        COMMIT --> PERM["5-Fold Inner Validation Permutation\nStructure-Cohesive MAE_w on 2,048 Bits"]
        COMMIT --> RDK["RDKit Morgan Bit Extraction\nCollision Audit & 2D Depictions"]
        AD --> MANIFEST["Build pre_test_freeze_manifest.json\nEmbed H_code, Hyperparameters, Checksums"]
        MANIFEST --> SHA["Compute Manifest SHA-256 (H_manifest)\nRecord in Approval Document & Commit (H_approval)"]
    end

    subgraph S3["Sub-Plan 4.4.3: Provenance Verification & Outer Test Access"]
        SHA --> GATE{"Six-Point Verification Gate\n(1) H_code exists\n(2) H_approval descends from H_code\n(3) Clean diff H_code vs H_approval\n(4) Clean diff H_code vs HEAD\n(5) Clean critical path status\n(6) Manifest SHA-256 match"}
        GATE -->|Pass| FIT["Fit Final Random Forest\non Outer Train (N=4,432)"]
        FIT --> UNLOCK["Unlock Outer Test Partition\n(N=1,131 records, 238 scaffolds)"]
        UNLOCK --> EVAL["Structure-Weighted Evaluation\nMAE_w, RMSE_w, R2_w, MedAE_s"]
        UNLOCK --> SPEAR["Structure-Level Spearman\nscipy.stats.spearmanr (Ties Handled)"]
        UNLOCK --> BOOT["1,000 Scaffold-Cluster Bootstraps\nValid-Replicate Rule (P_min >= 0.95)"]
        UNLOCK --> DIAG["Residual Diagnostics\nError vs AD Distance, Operational Tiers"]
    end

    subgraph S4["Sub-Plan 4.4.4: Serialization & Verification"]
        DIAG --> SER["Serialize Model & Metadata\nmodels/egfr_bioactivity_rf_v1.joblib"]
        SER --> NB["Execute Research Notebook 04\nComplete Clean Execution"]
        NB --> REG["Run Full Test Suite\n246 Baseline Tests + New Tests"]
    end

    S1 --> S2
    S2 --> S3
    S3 --> S4
```

---

## 11. Sub-Plan Deliverables & File Changes

### Expected New Python Modules:
- `backend/ml/domain.py`: Applicability domain calibration, nearest-neighbor Tanimoto computation, $D_{90}/D_{99}$ classification, and ensemble disagreement.
- `backend/ml/freeze.py`: Pre-test manifest builder, SHA-256 verification utilities, Git ancestry & path-specific diff verifiers for `EVALUATION_CRITICAL_PATHS`, and audit logger.
- `backend/ml/evaluation.py`: Structure-weighted metrics ($\text{MAE}_w, \text{RMSE}_w, R^2_w, \text{MedAE}_s$), `scipy.stats.spearmanr`, scaffold bootstrap engine with valid-replicate tracking, operational potency tier assignments, and residual diagnostics.
- `backend/ml/explainability.py`: 5-fold cross-validated MDI extraction, 5-fold inner validation structure-cohesive permutation importance across 2,048 bits with sign consistency tracking, RDKit Morgan bit environment extractor with collision auditing.
- `backend/ml/artifacts.py`: Production model bundle serialization with embedded provenance.

### Expected New Test Modules:
- `tests/test_ml_domain.py`: Verifies $D_{90}/D_{99}$ calculation, self-similarity exclusion, edge cases.
- `tests/test_ml_freeze.py`: Verifies manifest generation, checksum validation, Git ancestry / path-specific diff verifiers, and execution gate.
- `tests/test_ml_evaluation.py`: Verifies structure-weighted metrics, `spearmanr` tie-handling, bootstrap reproducibility, and valid-replicate threshold logic.
- `tests/test_ml_explainability.py`: Verifies 5-fold MDI aggregation, structure-cohesive permutation importance (verifying duplicate records retain identical bits), Plan 3 bit extraction parity.
- `tests/test_ml_artifacts.py`: Verifies model serialization, deserialization, and prediction consistency.

### Expected Research Notebook:
- `notebooks/phase4/04_held_out_scaffold_test_evaluation.ipynb`: Top-to-bottom executable notebook presenting the complete evaluation, parity plots, residual distributions, bootstrap CIs, AD error analysis, and 2D bit depictions.

### Expected Serialized Artifacts:
- `data/ml/egfr/pre_test_freeze_manifest.json`
- `models/egfr/random_forest/model.joblib`
- `models/egfr/random_forest/model_metadata.json`
- `models/egfr/random_forest/evaluation_report.json`

---

## 12. Measurable Acceptance Criteria & Verification Invariants

- [ ] **Pre-Test Code Freeze:** All pre-test code is completed and committed to git ($H_{\text{code}}$) in Sub-Plan 4.4.1 before manifest generation.
- [ ] **Six-Point Provenance Verification:** Sub-Plan 4.4.3 verifies:
  1. $H_{\text{code}}$ exists in Git history.
  2. $H_{\text{approval}}$ descends from $H_{\text{code}}$.
  3. No evaluation-critical tracked files changed between $H_{\text{code}}$ and $H_{\text{approval}}$ (`backend/ml/`, `backend/cheminformatics/`, `tests/`, `scripts/`, `requirements.txt`, `pytest.ini`).
  4. No evaluation-critical tracked files changed between $H_{\text{code}}$ and HEAD.
  5. Zero staged, unstaged, or untracked changes exist in evaluation-critical paths.
  6. Pre-test manifest SHA-256 and referenced artifact hashes match approved disk state.
- [ ] **Outer Test Set Isolation:** Outer test set ($N=1,131$ records, 1,105 structures, 238 scaffolds) is never read or evaluated until Sub-Plan 4.4.3 execution gate passes.
- [ ] **Structure-Weighted Metrics:** Primary metrics assign equal weight to each unique structure ($\sum w_i = S$).
- [ ] **Spearman Rank Correlation:** Computed strictly via `scipy.stats.spearmanr` across primary evaluation and all 1,000 bootstrap iterations to handle tied ranks.
- [ ] **Operational Potency Tier Immutability:** Bounded by frozen cutoffs: Weak ($<6.0$), Intermediate ($[6.0, 8.0)$), High ($\ge 8.0$).
- [ ] **Applicability Domain Calibration:** $D_{90}$ and $D_{99}$ calibrated strictly on 4,423 training structures excluding self-similarity; outer test has 0% influence.
- [ ] **5-Fold Cross-Validated MDI:** Extracted across the 5 inner fold models, reporting mean and fold standard deviation; strictly distinguished from final full-model MDI.
- [ ] **Structure-Cohesive Permutation Importance:** Permutation operates across unique structures, and all replicate records belonging to the same structure retain 100% identical fingerprint bit values after each permutation iteration.
- [ ] **RDKit Substructure Attribution:** Morgan radius 2, 2,048 bits, `includeChirality=True`; bit collisions audited and reported; non-causal disclaimer displayed.
- [ ] **Bootstrap Uncertainty Quantification:** 1,000 scaffold-cluster replicates; valid-replicate threshold ($P_{\text{min}} = 0.95$) enforced; $B_{\text{valid}}$ and $B_{\text{invalid}}$ explicitly reported.
- [ ] **Model Serialization:** Final model bundle serialized with full provenance metadata under `models/egfr/random_forest/`.
- [ ] **Regression Test Invariant:** All 246 existing tests pass with zero regressions.
- [ ] **Canonical Artifact Invariant:** All 7 Phase 2/3 canonical scientific artifacts remain 100% bitwise immutable.

---

## 13. Methodological Risks, Cautions & Mitigations

| Identified Risk | Severity | Scientific Consequence | Enforced Mitigation |
|---|:---:|---|---|
| **Data Snooping / Test Leakage** | Critical | Over-optimistic test metrics; invalidated generalization claims. | Pre-test freeze manifest gate; strict sub-plan sequencing; automated test verification before test label access. |
| **Post-Manifest Code Drift** | Critical | Manifest references out-of-date or uncommitted code state. | Reconciled sequence: complete and commit all pre-test code in Sub-Plan 4.4.1 ($H_{\text{code}}$) before generating manifest in Sub-Plan 4.4.2. |
| **Approval Commit Git HEAD Mismatch** | Moderate | False verification failure due to Git HEAD pointing to approval commit rather than $H_{\text{code}}$. | Enforce Git ancestry verification (`merge-base --is-ancestor`) and path-specific clean diff on centralized `EVALUATION_CRITICAL_PATHS`. |
| **Replicate Structure Inconsistency in Permutation** | High | Unphysical artificial observations created by permuting identical structures independently. | Enforce structure-level permutation: permute bit values across unique structures and propagate to all replicate records. |
| **Tied Ranks in Spearman Calculation** | Moderate | Distorted or incorrect rank correlation coefficients. | Mandated `scipy.stats.spearmanr` across primary evaluation and bootstrap iterations; rejected simplified formula. |
| **Bootstrap Sample Degeneracy** | Moderate | Distorted confidence intervals due to zero-variance resampled partitions. | Enforced valid-replicate acceptance rule ($P_{\text{min}} = 0.95$); explicitly record and report $B_{\text{valid}}$ and $B_{\text{invalid}}$; mark CI unavailable if threshold breached. |
| **Collinearity in Morgan Bits** | Moderate | Dilution of permutation importance across correlated circular fragments. | Explicit documentation of collinearity limits; pairing MDI with inner validation permutation importance. |
| **Bit Collision Misinterpretation** | High | False attribution of predictive importance to an irrelevant chemical moiety. | Automated bit collision audit extracting all supporting environments; 2D depiction of representative fragment; mandatory non-causal disclaimer. |
| **MDI Prevalence Misinterpretation** | Moderate | Over-interpreting bit rankings without accounting for feature prevalence and collinearity. | Scientifically cautious wording: MDI reflects variance reduction, influenced by prevalence and correlation, not causal binding. |
| **Ensemble Variance Misinterpretation** | Moderate | Overconfident user reliance on tree disagreement as true Bayesian error. | Formally labeled as an *ensemble disagreement indicator*, not a calibrated confidence interval. |

---

**Standing by for user review and explicit approval of this final amended Plan 4.4 Proposal (Version 1.3.4) before proceeding with Sub-Plan 4.4.1.**
