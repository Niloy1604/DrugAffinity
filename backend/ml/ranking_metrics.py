"""
Plan 6.7 v1.3.0 — Level 1 & Level 2 Ranking Evaluation Metrics,
Deterministic Training-Split Tertiles, AD Stratification, and
Multiplicity-Preserving Structure-/Scaffold-Aware Bootstrap CIs.

Strictly observational on untouched held-out test splits. Never retrains models,
refits calibrators, or modifies frozen artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import kendalltau, spearmanr

DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_MIN_VALID_BOOTSTRAP = 1_000
EGFR_RANKING_K_VALUES = (10, 20, 50, 100)
ENDPOINT_RANKING_K_VALUES = (10, 20, 50)


@dataclass(frozen=True)
class TrainingTertileBoundaries:
    """Deterministic training-split-only tertile boundaries for regression NDCG."""

    q33: float
    q67: float
    quantile_method: str
    boundary_rule: str
    units: str
    directionality: str
    n_train: int
    duplicate_tertile_boundary_fallback: bool
    status: Literal["VALID", "TWO_TIER_FALLBACK", "UNAVAILABLE_DEGENERATE_TRAINING_TERTILES"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "q33": self.q33,
            "q67": self.q67,
            "quantile_method": self.quantile_method,
            "boundary_rule": self.boundary_rule,
            "units": self.units,
            "directionality": self.directionality,
            "n_train": self.n_train,
            "duplicate_tertile_boundary_fallback": self.duplicate_tertile_boundary_fallback,
            "status": self.status,
        }


def compute_bemis_murcko_scaffold_key(smiles: str, structure_hash: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES, or EMPTY_SCAFFOLD:{structure_hash}."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return f"EMPTY_SCAFFOLD:{structure_hash}"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if not scaf:
        return f"EMPTY_SCAFFOLD:{structure_hash}"
    return scaf


def derive_training_tertile_boundaries(
    train_y: Sequence[float],
    *,
    units: str,
    directionality: str,
) -> TrainingTertileBoundaries:
    """
    Derive deterministic tertile boundaries exclusively from training-split values
    using numpy.quantile(..., method="linear").
    """
    arr = np.asarray(train_y, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_train = int(len(arr))
    if n_train == 0 or float(np.min(arr)) == float(np.max(arr)):
        val = float(arr[0]) if n_train > 0 else 0.0
        return TrainingTertileBoundaries(
            q33=val,
            q67=val,
            quantile_method="numpy.quantile(..., [1/3, 2/3], method='linear')",
            boundary_rule="UNAVAILABLE_DEGENERATE_TRAINING_TERTILES",
            units=units,
            directionality=directionality,
            n_train=n_train,
            duplicate_tertile_boundary_fallback=False,
            status="UNAVAILABLE_DEGENERATE_TRAINING_TERTILES",
        )

    q33, q67 = [float(v) for v in np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0], method="linear")]
    if q33 == q67:
        return TrainingTertileBoundaries(
            q33=q33,
            q67=q67,
            quantile_method="numpy.quantile(..., [1/3, 2/3], method='linear')",
            boundary_rule="rel=0 if y<=q33 else rel=2 (duplicate tertile boundary 2-tier fallback)",
            units=units,
            directionality=directionality,
            n_train=n_train,
            duplicate_tertile_boundary_fallback=True,
            status="TWO_TIER_FALLBACK",
        )

    return TrainingTertileBoundaries(
        q33=q33,
        q67=q67,
        quantile_method="numpy.quantile(..., [1/3, 2/3], method='linear')",
        boundary_rule="rel=0 if y<=q33; rel=1 if q33<y<=q67; rel=2 if y>q67",
        units=units,
        directionality=directionality,
        n_train=n_train,
        duplicate_tertile_boundary_fallback=False,
        status="VALID",
    )


def assign_tertile_relevance(
    y_values: Sequence[float],
    boundaries: TrainingTertileBoundaries,
) -> Optional[np.ndarray]:
    """Assign integer relevance grades (0, 1, 2) using pre-derived training boundaries."""
    if boundaries.status == "UNAVAILABLE_DEGENERATE_TRAINING_TERTILES":
        return None
    arr = np.asarray(y_values, dtype=np.float64)
    rel = np.zeros(len(arr), dtype=np.int64)
    if boundaries.status == "TWO_TIER_FALLBACK":
        rel[arr > boundaries.q33] = 2
        return rel
    rel[(arr > boundaries.q33) & (arr <= boundaries.q67)] = 1
    rel[arr > boundaries.q67] = 2
    return rel


def assign_egfr_graded_relevance(y_values: Sequence[float]) -> np.ndarray:
    """
    Threshold-based EGFR graded relevance:
      - pIC50 < 6.0 -> 0 (Weak)
      - 6.0 <= pIC50 < 8.0 -> 1 (Intermediate)
      - pIC50 >= 8.0 -> 2 (High)
    """
    arr = np.asarray(y_values, dtype=np.float64)
    rel = np.zeros(len(arr), dtype=np.int64)
    rel[(arr >= 6.0) & (arr < 8.0)] = 1
    rel[arr >= 8.0] = 2
    return rel


def compute_spearman_rho(y_true: Sequence[float], y_score: Sequence[float]) -> Optional[float]:
    """Compute Spearman rho, returning None when variance is zero or sample size < 2."""
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(yt) < 2 or np.std(yt) <= 1e-12 or np.std(ys) <= 1e-12:
        return None
    stat = float(spearmanr(yt, ys).statistic)
    return stat if np.isfinite(stat) else None


def compute_kendall_tau_b(y_true: Sequence[float], y_score: Sequence[float]) -> Optional[float]:
    """Compute tie-adjusted Kendall tau-b, returning None when undefined."""
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(yt) < 2 or np.std(yt) <= 1e-12 or np.std(ys) <= 1e-12:
        return None
    stat = float(kendalltau(yt, ys, variant="b").statistic)
    return stat if np.isfinite(stat) else None


def _deterministic_order_indices(y_score: np.ndarray, tie_keys: Optional[Sequence[str]] = None) -> np.ndarray:
    """Sort indices by y_score descending, then tie_key ascending for deterministic ties."""
    n = len(y_score)
    keys = list(tie_keys) if tie_keys is not None else [f"{i:09d}" for i in range(n)]
    order = sorted(range(n), key=lambda idx: (-float(y_score[idx]), str(keys[idx])))
    return np.asarray(order, dtype=np.int64)


def compute_ndcg_at_k(
    y_true_rel: Sequence[int],
    y_score: Sequence[float],
    k: int,
    *,
    tie_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute graded NDCG@K using gain(rel) = 2^rel - 1 and 1/log2(rank + 1).
    Explicitly returns UNAVAILABLE_GROUP_SMALLER_THAN_K if n < k.
    """
    rel = np.asarray(y_true_rel, dtype=np.int64)
    score = np.asarray(y_score, dtype=np.float64)
    n = len(score)
    if n < k:
        return {"value": None, "status": "UNAVAILABLE_GROUP_SMALLER_THAN_K", "k": k, "n": n}

    order = _deterministic_order_indices(score, tie_keys)[:k]
    gains = (2.0 ** rel[order]) - 1.0
    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum(gains / discounts))

    ideal_rel = np.sort(rel)[::-1][:k]
    ideal_gains = (2.0 ** ideal_rel) - 1.0
    idcg = float(np.sum(ideal_gains / discounts))
    if idcg <= 0.0:
        return {"value": None, "status": "UNDEFINED_ZERO_IDEAL_DCG", "k": k, "n": n}
    return {"value": float(dcg / idcg), "status": "VALID", "k": k, "n": n}


def compute_precision_recall_at_k(
    y_binary: Sequence[int],
    y_score: Sequence[float],
    k: int,
    *,
    tie_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute Precision@K and Recall@K with explicit n < K and zero-positive guards.
    """
    yb = np.asarray(y_binary, dtype=np.int64)
    score = np.asarray(y_score, dtype=np.float64)
    n = len(score)
    if n < k:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "status": "UNAVAILABLE_GROUP_SMALLER_THAN_K",
            "k": k,
            "n": n,
        }

    order = _deterministic_order_indices(score, tie_keys)[:k]
    tp_k = int(np.sum(yb[order] == 1))
    total_pos = int(np.sum(yb == 1))
    prec = float(tp_k / k)
    rec = float(tp_k / total_pos) if total_pos > 0 else None
    return {
        "precision_at_k": prec,
        "recall_at_k": rec,
        "status": "VALID" if total_pos > 0 else "VALID_PRECISION_ZERO_POSITIVES_RECALL_UNDEFINED",
        "k": k,
        "n": n,
        "n_positives": total_pos,
    }


def _summarize_bootstrap_values(
    point_estimate: Optional[float],
    boot_values: List[float],
    n_replicates: int,
    min_valid: int = DEFAULT_MIN_VALID_BOOTSTRAP,
) -> Dict[str, Any]:
    n_valid = len(boot_values)
    if point_estimate is None or n_valid < min_valid:
        return {
            "point_estimate": point_estimate,
            "ci_95_low": None,
            "ci_95_high": None,
            "n_valid": n_valid,
            "n_replicates": n_replicates,
            "ci_status": "UNAVAILABLE",
        }
    low, high = np.percentile(np.asarray(boot_values, dtype=np.float64), [2.5, 97.5])
    return {
        "point_estimate": float(point_estimate),
        "ci_95_low": float(low),
        "ci_95_high": float(high),
        "n_valid": n_valid,
        "n_replicates": n_replicates,
        "ci_status": "AVAILABLE",
    }


def evaluate_ranking_with_bootstrap(
    *,
    y_true: Sequence[float],
    y_score: Sequence[float],
    structure_hashes: Sequence[str],
    scaffold_keys: Sequence[str],
    task_type: Literal["egfr_regression", "admet_regression", "binary"],
    k_values: Tuple[int, ...],
    tertile_boundaries: Optional[TrainingTertileBoundaries] = None,
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_valid: int = DEFAULT_MIN_VALID_BOOTSTRAP,
) -> Dict[str, Any]:
    """
    Evaluate continuous agreement + threshold-based NDCG@K + Precision@K/Recall@K
    on unique structure_hash representations (preserving Phase 4.4 structure-level
    aggregation) with multiplicity-preserving structure-aware and scaffold-aware
    95% percentile bootstrap CIs.
    """
    df_rec = pd.DataFrame(
        {
            "structure_hash": list(structure_hashes),
            "scaffold": list(scaffold_keys),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_score": np.asarray(y_score, dtype=np.float64),
        }
    )
    n_records = int(len(df_rec))
    if n_records == 0:
        return {
            "n_records": 0,
            "n_unique_structures": 0,
            "n_scaffolds": 0,
            "status": "EMPTY_POPULATION",
        }

    # Aggregate to unique structure_hash level (matching Phase 4.4 groupby("hash").mean())
    df_struct = (
        df_rec.groupby("structure_hash", sort=True, as_index=False)
        .agg({"y_true": "mean", "y_score": "mean", "scaffold": "first"})
    )
    n_unique = int(len(df_struct))
    unique_scaffolds = df_struct["scaffold"].unique()
    n_scaffolds = int(len(unique_scaffolds))

    yt_s = df_struct["y_true"].to_numpy(dtype=np.float64)
    ys_s = df_struct["y_score"].to_numpy(dtype=np.float64)
    sh_s = df_struct["structure_hash"].tolist()

    def _compute_point(yt_arr: np.ndarray, ys_arr: np.ndarray, keys: List[str]) -> Dict[str, Any]:
        n_arr = len(yt_arr)
        out: Dict[str, Any] = {
            "kendall_tau_b": compute_kendall_tau_b(yt_arr, ys_arr),
        }
        if task_type in ("egfr_regression", "admet_regression"):
            out["spearman_rho"] = compute_spearman_rho(yt_arr, ys_arr)
        else:
            out["spearman_rho"] = None

        need_k = [k for k in k_values if n_arr >= k]
        order_all = (
            np.lexsort((np.arange(n_arr, dtype=np.int64), -ys_arr))
            if need_k
            else np.empty(0, dtype=np.int64)
        )

        def _ndcg_k(rel_v: np.ndarray, k: int) -> Optional[float]:
            if n_arr < k:
                return None
            discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
            dcg = float(np.sum(((2.0 ** rel_v[order_all[:k]]) - 1.0) / discounts))
            ideal_rel = np.sort(rel_v)[::-1][:k]
            idcg = float(np.sum(((2.0 ** ideal_rel) - 1.0) / discounts))
            return float(dcg / idcg) if idcg > 0.0 else None

        if task_type == "egfr_regression":
            rel_arr = assign_egfr_graded_relevance(yt_arr)
            yb6 = (yt_arr >= 6.0).astype(int)
            yb8 = (yt_arr >= 8.0).astype(int)
            for k in k_values:
                if n_arr < k:
                    out[f"ndcg_at_{k}"] = None
                    out[f"precision_ge6_at_{k}"] = None
                    out[f"precision_ge8_at_{k}"] = None
                else:
                    top_k = order_all[:k]
                    out[f"ndcg_at_{k}"] = _ndcg_k(rel_arr, k)
                    out[f"precision_ge6_at_{k}"] = float(np.sum(yb6[top_k] == 1) / k)
                    out[f"precision_ge8_at_{k}"] = float(np.sum(yb8[top_k] == 1) / k)
        elif task_type == "admet_regression":
            rel_opt = assign_tertile_relevance(yt_arr, tertile_boundaries) if tertile_boundaries else None
            for k in k_values:
                out[f"ndcg_at_{k}"] = _ndcg_k(rel_opt, k) if rel_opt is not None else None
        else:
            yb = (yt_arr >= 0.5).astype(int)
            total_pos = int(np.sum(yb == 1))
            for k in k_values:
                if n_arr < k:
                    out[f"ndcg_at_{k}"] = None
                    out[f"precision_at_{k}"] = None
                    out[f"recall_at_{k}"] = None
                else:
                    top_k = order_all[:k]
                    tp_k = int(np.sum(yb[top_k] == 1))
                    out[f"ndcg_at_{k}"] = _ndcg_k(yb, k)
                    out[f"precision_at_{k}"] = float(tp_k / k)
                    out[f"recall_at_{k}"] = float(tp_k / total_pos) if total_pos > 0 else None
        return out

    point = _compute_point(yt_s, ys_s, sh_s)

    def _run_cluster_bootstrap(cluster_col: str, boot_seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(boot_seed)
        clusters = df_struct[cluster_col].unique()
        n_clusters = len(clusters)
        if n_clusters < 2:
            return {m: _summarize_bootstrap_values(v, [], n_replicates, min_valid) for m, v in point.items()}
        cluster_to_idx = {
            c: df_struct.index[df_struct[cluster_col] == c].to_numpy(dtype=np.int64)
            for c in clusters
        }
        boot_lists: Dict[str, List[float]] = {m: [] for m in point}
        for _ in range(n_replicates):
            if cluster_col == "structure_hash":
                sel = rng.integers(0, n_unique, size=n_unique, dtype=np.int64)
            else:
                sampled = rng.choice(clusters, size=n_clusters, replace=True)
                sel = np.concatenate([cluster_to_idx[cl] for cl in sampled])
            m_res = _compute_point(yt_s[sel], ys_s[sel], [])
            for m_name, m_val in m_res.items():
                if m_val is not None and np.isfinite(m_val):
                    boot_lists[m_name].append(float(m_val))
        return {
            m: _summarize_bootstrap_values(v, boot_lists[m], n_replicates, min_valid)
            for m, v in point.items()
        }

    struct_ci = _run_cluster_bootstrap("structure_hash", seed)
    scaffold_ci = (
        _run_cluster_bootstrap("scaffold", seed + 1)
        if n_scaffolds >= 10
        else {"status": "UNAVAILABLE_FEWER_THAN_10_SCAFFOLDS", "n_scaffolds": n_scaffolds}
    )

    # Explicit n < K guard annotations on point estimates
    k_availability: Dict[str, str] = {}
    for k in k_values:
        k_availability[f"at_{k}"] = "AVAILABLE" if n_unique >= k else "UNAVAILABLE_GROUP_SMALLER_THAN_K"

    prevalence = float(np.mean(yt_s >= 0.5)) if task_type == "binary" else None
    random_baseline: Optional[Dict[str, Any]] = None
    if task_type == "binary" and prevalence is not None:
        random_baseline = {
            "class_prevalence": prevalence,
            "pr_auc_random": prevalence,
            **{f"precision_at_{k}_random": prevalence for k in k_values},
            **{
                f"recall_at_{k}_random": (float(k / n_unique) if n_unique >= k else None)
                for k in k_values
            },
        }

    return {
        "n_records": n_records,
        "n_unique_structures": n_unique,
        "n_scaffolds": n_scaffolds,
        "k_availability": k_availability,
        "random_baseline": random_baseline,
        "structure_aware_bootstrap": struct_ci,
        "scaffold_aware_sensitivity": scaffold_ci,
    }
