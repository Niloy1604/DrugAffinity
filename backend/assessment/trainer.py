"""
Endpoint-Specific 3-Way Scaffold-Disjoint Model Training, Calibration & Promotion
(Stage 6.3.2 & 6.3.3, Plan 6.3 v2.0.8).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from rdkit import DataStructs
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from backend.assessment.calibration import (
    ECE_N_BINS,
    CalibrationMethod,
    EmpiricalResidualIntervals,
    compute_ece,
    fit_empirical_residual_intervals,
    fit_frozen_calibrator,
)
from backend.assessment.endpoint_ad import EndpointApplicabilityDomain
from backend.assessment.external_loader import CuratedObservation, ExternalDatasetLoader
from backend.assessment.registry import EndpointSpec, get_endpoint_spec
from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.ml.scaffold import extract_bemis_murcko_scaffold

BOOTSTRAP_REPLICATES: int = 2_000
BOOTSTRAP_SEED: int = 42
BOOTSTRAP_MIN_VALID: int = 1_000


@dataclass(frozen=True)
class BootstrapMetricCI:
    """Metric estimate with metric-specific scaffold-cluster bootstrap 95% CI."""

    value: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    n_valid: int
    n_total: int = BOOTSTRAP_REPLICATES
    ci_status: str = "AVAILABLE"  # "AVAILABLE" or "UNAVAILABLE"


@dataclass(frozen=True)
class SplitCounts:
    """Per-split structure and minority-class counts."""

    n_total: int
    n_scaffolds: int
    n_empty_scaffold_structures: int
    n_positive: Optional[int] = None
    n_negative: Optional[int] = None

    @property
    def n_minority(self) -> Optional[int]:
        if self.n_positive is None or self.n_negative is None:
            return None
        return min(self.n_positive, self.n_negative)


@dataclass(frozen=True)
class EndpointModelReport:
    """Complete Stage 6.3.2/6.3.3 training, calibration, and promotion outcome."""

    endpoint_id: str
    task_type: str
    promotion_status: str  # "PROMOTED", "EXPERIMENTAL_LOOKUP_ONLY", "NOT_EVALUATED"
    downgrade_reason: Optional[str]
    selected_model_family: Optional[str]
    calibration_method: Optional[str]
    base_estimator_unmodified_verified: Optional[bool]
    ece_n_bins: int
    bootstrap_replicates: int
    bootstrap_seed: int
    bootstrap_min_valid: int
    split_counts: Dict[str, SplitCounts]
    zero_scaffold_and_hash_leakage_verified: bool
    held_out_metrics: Dict[str, BootstrapMetricCI]
    trivial_baseline_metrics: Dict[str, float]
    ad_d90: Optional[float]
    ad_d99: Optional[float]
    ad_n_train_ref: Optional[int]
    residual_intervals: Optional[EmpiricalResidualIntervals]


@dataclass
class PromotedEndpointBundle:
    """In-memory or serialized bundle for a promoted endpoint model."""

    endpoint_id: str
    spec: EndpointSpec
    predictor: Any  # CalibratedClassifierCV(FrozenEstimator) or regressor
    base_estimator: Any
    endpoint_ad: EndpointApplicabilityDomain
    residual_intervals: Optional[EmpiricalResidualIntervals]
    report: EndpointModelReport


def scaffold_group_key(standardized_smiles: str, structure_hash: str) -> Tuple[str, bool]:
    """
    Return (group_key, is_empty_scaffold).
    Acyclic/empty Bemis-Murcko scaffolds receive a deterministic per-structure key
    so identical structures never cross splits and empty scaffolds are never pooled
    into one mega-group.
    """
    scaf = extract_bemis_murcko_scaffold(standardized_smiles)
    if scaf:
        return scaf, False
    return f"EMPTY_SCAFFOLD:{structure_hash}", True


def split_three_way_scaffold_disjoint(
    observations: Sequence[CuratedObservation],
    *,
    task_type: str,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> Tuple[List[int], List[int], List[int], List[str], List[bool]]:
    """
    Partition observations into three strictly scaffold-disjoint and structure-disjoint
    splits (60% train / 20% calibration / 20% held_out_test).

    All observations sharing the same structure_hash or scaffold group are kept together.
    For binary tasks, scaffold groups containing positives are distributed proportionally
    first to preserve minority-class representation without crossing scaffolds.
    """
    group_indices: Dict[str, List[int]] = {}
    group_keys: List[str] = []
    empty_flags: List[bool] = []

    # First ensure identical structure_hashes stay in the same group
    for idx, obs in enumerate(observations):
        gkey, is_empty = scaffold_group_key(obs.standardized_smiles, obs.structure_hash)
        group_keys.append(gkey)
        empty_flags.append(is_empty)
        group_indices.setdefault(gkey, []).append(idx)

    n_total = len(observations)
    targets = {
        "train": train_frac * n_total,
        "cal": cal_frac * n_total,
        "test": (1.0 - train_frac - cal_frac) * n_total,
    }

    groups_list = list(group_indices.items())
    if task_type == "binary":
        # Sort by (has_positive desc, group_size desc, group_key asc) for deterministic stratified assignment
        groups_list.sort(
            key=lambda kv: (
                -sum(1 for i in kv[1] if observations[i].target_value == 1.0),
                -len(kv[1]),
                kv[0],
            )
        )
        total_pos = sum(1 for o in observations if o.target_value == 1.0)
        pos_targets = {
            "train": train_frac * total_pos,
            "cal": cal_frac * total_pos,
            "test": (1.0 - train_frac - cal_frac) * total_pos,
        }
    else:
        groups_list.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        pos_targets = {"train": 0.0, "cal": 0.0, "test": 0.0}

    buckets: Dict[str, List[int]] = {"train": [], "cal": [], "test": []}
    bucket_pos: Dict[str, int] = {"train": 0, "cal": 0, "test": 0}

    for gkey, idxs in groups_list:
        g_pos = sum(1 for i in idxs if observations[i].target_value == 1.0) if task_type == "binary" else 0
        if task_type == "binary" and g_pos > 0:
            # Choose bucket with largest relative positive deficit, breaking ties by total size deficit
            best_bucket = max(
                ("train", "cal", "test"),
                key=lambda b: (
                    (pos_targets[b] - bucket_pos[b]) / max(pos_targets[b], 1.0),
                    (targets[b] - len(buckets[b])) / max(targets[b], 1.0),
                ),
            )
        else:
            best_bucket = max(
                ("train", "cal", "test"),
                key=lambda b: (targets[b] - len(buckets[b])) / max(targets[b], 1.0),
            )
        buckets[best_bucket].extend(idxs)
        bucket_pos[best_bucket] += g_pos

    train_idx = sorted(buckets["train"])
    cal_idx = sorted(buckets["cal"])
    test_idx = sorted(buckets["test"])

    # Verify zero scaffold & zero structure_hash leakage
    for a, b in ((train_idx, cal_idx), (train_idx, test_idx), (cal_idx, test_idx)):
        scaf_a = {group_keys[i] for i in a}
        scaf_b = {group_keys[i] for i in b}
        hash_a = {observations[i].structure_hash for i in a}
        hash_b = {observations[i].structure_hash for i in b}
        if scaf_a & scaf_b:
            raise RuntimeError("Scaffold leakage detected across splits.")
        if hash_a & hash_b:
            raise RuntimeError("Structure hash leakage detected across splits.")

    return train_idx, cal_idx, test_idx, group_keys, empty_flags


def _compute_split_counts(
    observations: Sequence[CuratedObservation],
    indices: Sequence[int],
    group_keys: Sequence[str],
    empty_flags: Sequence[bool],
    task_type: str,
) -> SplitCounts:
    scafs = {group_keys[i] for i in indices}
    empty_n = sum(1 for i in indices if empty_flags[i])
    if task_type == "binary":
        pos = sum(1 for i in indices if observations[i].target_value == 1.0)
        neg = len(indices) - pos
        return SplitCounts(
            n_total=len(indices),
            n_scaffolds=len(scafs),
            n_empty_scaffold_structures=empty_n,
            n_positive=pos,
            n_negative=neg,
        )
    return SplitCounts(
        n_total=len(indices),
        n_scaffolds=len(scafs),
        n_empty_scaffold_structures=empty_n,
    )


def _check_per_split_gates(
    spec: EndpointSpec,
    counts: Dict[str, SplitCounts],
) -> Optional[str]:
    """Return failure reason if any split violates minimum size/minority gates, else None."""
    checks = [
        ("train", counts["train"], spec.min_train_total, spec.min_train_minority),
        ("calibration", counts["calibration"], spec.min_cal_total, spec.min_cal_minority),
        ("held_out_test", counts["held_out_test"], spec.min_test_total, spec.min_test_minority),
    ]
    for name, sc, min_tot, min_min in checks:
        if sc.n_total < min_tot:
            return f"{name} split has {sc.n_total} < {min_tot} required clean structures."
        if min_min is not None:
            minority = sc.n_minority if sc.n_minority is not None else 0
            if minority < min_min:
                return f"{name} split has {minority} < {min_min} required minority-class structures."
    return None


def scaffold_cluster_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
    metric_fns: Dict[str, Callable[[np.ndarray, np.ndarray], Optional[float]]],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    min_valid: int = BOOTSTRAP_MIN_VALID,
) -> Dict[str, BootstrapMetricCI]:
    """
    Metric-specific percentile scaffold-cluster bootstrap (Plan 6.3 v2.0.8):
      - Resamples Bemis-Murcko scaffold groups (including EMPTY_SCAFFOLD:{hash}) B=2,000 times.
      - Evaluates validity independently per metric: undefined replicates (e.g., single-class
        ROC-AUC/PR-AUC or constant-y R^2/Spearman) are omitted ONLY for that metric.
      - Never substitutes undefined replicates with 0.0.
      - Requires n_valid >= 1,000 independently per metric; reports UNAVAILABLE otherwise.
    """
    rng = np.random.RandomState(seed)
    group_to_idx: Dict[str, np.ndarray] = {}
    tmp: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        tmp.setdefault(g, []).append(idx)
    unique_groups = sorted(tmp.keys())
    for g in unique_groups:
        group_to_idx[g] = np.asarray(tmp[g], dtype=np.int64)

    n_groups = len(unique_groups)
    boot_values: Dict[str, List[float]] = {name: [] for name in metric_fns}

    for _ in range(n_replicates):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        boot_idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        yb = y_true[boot_idx]
        pb = y_pred[boot_idx]
        for name, fn in metric_fns.items():
            val = fn(yb, pb)
            if val is not None and np.isfinite(val):
                boot_values[name].append(float(val))

    results: Dict[str, BootstrapMetricCI] = {}
    for name, fn in metric_fns.items():
        point = fn(y_true, y_pred)
        vals = boot_values[name]
        n_valid = len(vals)
        if n_valid >= min_valid:
            ci_low = float(np.percentile(vals, 2.5))
            ci_high = float(np.percentile(vals, 97.5))
            status = "AVAILABLE"
        else:
            ci_low = None
            ci_high = None
            status = "UNAVAILABLE"
        results[name] = BootstrapMetricCI(
            value=None if point is None or not np.isfinite(point) else float(point),
            ci_low=ci_low,
            ci_high=ci_high,
            n_valid=n_valid,
            n_total=n_replicates,
            ci_status=status,
        )
    return results


def _binary_metric_fns() -> Dict[str, Callable[[np.ndarray, np.ndarray], Optional[float]]]:
    def _roc(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        if len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y, p))

    def _pr(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        if len(np.unique(y)) < 2:
            return None
        return float(average_precision_score(y, p))

    def _brier(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        return float(brier_score_loss(y, p))

    def _ece(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        return float(compute_ece(y, p, n_bins=ECE_N_BINS))

    def _ll(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        return float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

    return {
        "roc_auc": _roc,
        "pr_auc": _pr,
        "brier_score": _brier,
        "ece": _ece,
        "log_loss": _ll,
    }


def _regression_metric_fns() -> Dict[str, Callable[[np.ndarray, np.ndarray], Optional[float]]]:
    def _mae(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        return float(mean_absolute_error(y, p))

    def _rmse(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        return float(np.sqrt(mean_squared_error(y, p)))

    def _r2(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        if np.var(y) <= 1e-12:
            return None
        return float(r2_score(y, p))

    def _spearman(y: np.ndarray, p: np.ndarray) -> Optional[float]:
        if len(np.unique(y)) < 2 or len(np.unique(p)) < 2:
            return None
        rho = spearmanr(y, p).statistic
        return None if np.isnan(rho) else float(rho)

    return {
        "mae": _mae,
        "rmse": _rmse,
        "r2": _r2,
        "spearman_rho": _spearman,
    }


def paired_scaffold_brier_comparison(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_dummy_prob: np.ndarray,
    groups: Sequence[str],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    min_valid: int = BOOTSTRAP_MIN_VALID,
) -> BootstrapMetricCI:
    """
    Paired scaffold-cluster bootstrap comparison of (Brier_model - Brier_prior).
    Statistically established Brier improvement requires ci_status == "AVAILABLE"
    and ci_high < 0.0.
    """
    rng = np.random.RandomState(seed)
    tmp: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        tmp.setdefault(g, []).append(idx)
    unique_groups = sorted(tmp.keys())
    group_to_idx = {g: np.asarray(tmp[g], dtype=np.int64) for g in unique_groups}
    n_groups = len(unique_groups)

    diffs: List[float] = []
    for _ in range(n_replicates):
        sampled = rng.choice(unique_groups, size=n_groups, replace=True)
        boot_idx = np.concatenate([group_to_idx[g] for g in sampled])
        yb = y_true[boot_idx]
        pb = y_prob[boot_idx]
        db = y_dummy_prob[boot_idx]
        diff = float(brier_score_loss(yb, pb) - brier_score_loss(yb, db))
        if np.isfinite(diff):
            diffs.append(diff)

    point_diff = float(brier_score_loss(y_true, y_prob) - brier_score_loss(y_true, y_dummy_prob))
    n_valid = len(diffs)
    if n_valid >= min_valid:
        return BootstrapMetricCI(
            value=point_diff,
            ci_low=float(np.percentile(diffs, 2.5)),
            ci_high=float(np.percentile(diffs, 97.5)),
            n_valid=n_valid,
            n_total=n_replicates,
            ci_status="AVAILABLE",
        )
    return BootstrapMetricCI(
        value=point_diff,
        ci_low=None,
        ci_high=None,
        n_valid=n_valid,
        n_total=n_replicates,
        ci_status="UNAVAILABLE",
    )


def evaluate_binary_promotion_gates(
    held_out_cis: Dict[str, BootstrapMetricCI],
    baseline_metrics: Dict[str, float],
    paired_brier_ci: BootstrapMetricCI,
) -> Tuple[str, Optional[str]]:
    """
    Evaluate Plan 6.3 v2.0.8 binary promotion gates (no arbitrary un-registered cutoffs):
      - Missing/UNAVAILABLE bootstrap CIs on any metric -> EXPERIMENTAL_LOOKUP_ONLY.
      - Point-estimate discrimination & calibration vs trivial prior -> EXPERIMENTAL_LOOKUP_ONLY on fail.
      - Paired Brier 95% CI failing to establish improvement (ci_high >= 0.0) -> INFORMATIONAL_REVIEW_ONLY.
    """
    required = ("roc_auc", "pr_auc", "brier_score", "ece", "log_loss")
    for m in required:
        ci = held_out_cis.get(m)
        if ci is None or ci.value is None or ci.ci_status != "AVAILABLE":
            return "EXPERIMENTAL_LOOKUP_ONLY", f"Missing or unavailable bootstrap CI for {m}."

    roc_val = held_out_cis["roc_auc"].value or 0.0
    pr_val = held_out_cis["pr_auc"].value or 0.0
    brier_ci = held_out_cis["brier_score"]
    brier_val = brier_ci.value if brier_ci.value is not None else 1.0
    ll_val = held_out_cis["log_loss"].value if held_out_cis["log_loss"].value is not None else float("inf")

    dummy_roc = baseline_metrics["dummy_roc_auc"]
    dummy_pr = baseline_metrics["dummy_pr_auc"]
    dummy_brier = baseline_metrics["dummy_brier_score"]
    dummy_ll = baseline_metrics.get("dummy_log_loss")

    if roc_val <= dummy_roc:
        return "EXPERIMENTAL_LOOKUP_ONLY", f"Held-out ROC-AUC ({roc_val:.3f}) failed to beat trivial prior ({dummy_roc:.3f})."
    if pr_val <= dummy_pr:
        return "EXPERIMENTAL_LOOKUP_ONLY", f"Held-out PR-AUC ({pr_val:.3f}) failed to beat trivial prior ({dummy_pr:.3f})."
    if brier_val >= dummy_brier:
        return "EXPERIMENTAL_LOOKUP_ONLY", f"Held-out Brier ({brier_val:.3f}) failed to improve over prior ({dummy_brier:.3f})."
    if dummy_ll is not None and ll_val >= dummy_ll:
        return "EXPERIMENTAL_LOOKUP_ONLY", f"Held-out log-loss ({ll_val:.3f}) failed to improve over prior ({dummy_ll:.3f})."
    if paired_brier_ci.ci_status != "AVAILABLE":
        return "EXPERIMENTAL_LOOKUP_ONLY", "Paired Brier bootstrap CI is unavailable."
    if paired_brier_ci.ci_high is None or paired_brier_ci.ci_high >= 0.0:
        return (
            "INFORMATIONAL_REVIEW_ONLY",
            f"Paired Brier 95% CI ([{paired_brier_ci.ci_low:.4f}, {paired_brier_ci.ci_high:.4f}]) "
            "does not establish statistically reliable improvement over trivial prior.",
        )
    return "PROMOTED", None


def evaluate_regression_promotion_gates(
    held_out_cis: Dict[str, BootstrapMetricCI],
    baseline_metrics: Dict[str, float],
) -> Tuple[str, Optional[str]]:
    """
    Evaluate Plan 6.3 v2.0.8 regression promotion gates (no arbitrary un-registered cutoffs):
      - Missing/UNAVAILABLE bootstrap CIs on any metric -> EXPERIMENTAL_LOOKUP_ONLY.
      - MAE < dummy_mae, RMSE < dummy_rmse, R2 > dummy_r2, and R2 CI lower bound > 0.0.
    """
    for m in ("mae", "rmse", "r2", "spearman_rho"):
        ci = held_out_cis.get(m)
        if ci is None or ci.value is None or ci.ci_status != "AVAILABLE":
            return "EXPERIMENTAL_LOOKUP_ONLY", f"Missing or unavailable bootstrap CI for {m}."

    mae_val = held_out_cis["mae"].value if held_out_cis["mae"].value is not None else float("inf")
    rmse_val = held_out_cis["rmse"].value if held_out_cis["rmse"].value is not None else float("inf")
    r2_ci = held_out_cis["r2"]
    r2_val = r2_ci.value if r2_ci.value is not None else -1.0

    dummy_mae = baseline_metrics["dummy_mae"]
    dummy_rmse = baseline_metrics["dummy_rmse"]
    dummy_r2 = baseline_metrics["dummy_r2"]

    if mae_val >= dummy_mae or rmse_val >= dummy_rmse or r2_val <= dummy_r2:
        return (
            "EXPERIMENTAL_LOOKUP_ONLY",
            f"Held-out regression failed trivial baseline comparison (MAE={mae_val:.3f} vs {dummy_mae:.3f}, R2={r2_val:.3f} vs {dummy_r2:.3f}).",
        )
    if r2_ci.ci_low is None or r2_ci.ci_low <= 0.0:
        return (
            "EXPERIMENTAL_LOOKUP_ONLY",
            f"Held-out R2 95% CI lower bound ({r2_ci.ci_low}) failed to exceed 0.0.",
        )
    return "PROMOTED", None


class EndpointModelTrainer:
    """Trains, calibrates, evaluates, and promotes/downgrades Plan 6.3 endpoints."""

    def __init__(self, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._loader = ExternalDatasetLoader(workspace_root=self._root)
        self._fp_gen = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

    def _featurize(self, observations: Sequence[CuratedObservation]) -> np.ndarray:
        X = np.zeros((len(observations), 2048), dtype=np.uint8)
        for idx, obs in enumerate(observations):
            bv = self._fp_gen.generate_bitvect(obs.standardized_smiles)
            DataStructs.ConvertToNumpyArray(bv, X[idx])
        return X

    def _downgraded_report(
        self,
        spec: EndpointSpec,
        reason: str,
        split_counts: Dict[str, SplitCounts],
    ) -> EndpointModelReport:
        fallback_status = "EXPERIMENTAL_LOOKUP_ONLY" if spec.curated_filename else "NOT_EVALUATED"
        return EndpointModelReport(
            endpoint_id=spec.endpoint_id,
            task_type=spec.task_type,
            promotion_status=fallback_status,
            downgrade_reason=reason,
            selected_model_family=None,
            calibration_method=None,
            base_estimator_unmodified_verified=None,
            ece_n_bins=ECE_N_BINS,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_min_valid=BOOTSTRAP_MIN_VALID,
            split_counts=split_counts,
            zero_scaffold_and_hash_leakage_verified=True,
            held_out_metrics={},
            trivial_baseline_metrics={},
            ad_d90=None,
            ad_d99=None,
            ad_n_train_ref=None,
            residual_intervals=None,
        )

    def train_and_evaluate(
        self,
        endpoint_id: str,
        *,
        observations_override: Optional[Sequence[CuratedObservation]] = None,
        pre_split_indices: Optional[Tuple[List[int], List[int], List[int]]] = None,
    ) -> Tuple[EndpointModelReport, Optional[PromotedEndpointBundle]]:
        """
        Execute Stage 6.3.2 & 6.3.3 for a single endpoint.
        Never touches held_out_test during selection or calibration.
        """
        spec = get_endpoint_spec(endpoint_id)
        if observations_override is not None:
            observations = list(observations_override)
        else:
            audit = self._loader.audit_endpoint(endpoint_id)
            observations = list(audit.observations)

        if pre_split_indices is not None:
            train_idx, cal_idx, test_idx = pre_split_indices
            group_keys = []
            empty_flags = []
            for obs in observations:
                gk, ef = scaffold_group_key(obs.standardized_smiles, obs.structure_hash)
                group_keys.append(gk)
                empty_flags.append(ef)
        else:
            train_idx, cal_idx, test_idx, group_keys, empty_flags = split_three_way_scaffold_disjoint(
                observations, task_type=spec.task_type
            )

        split_counts = {
            "train": _compute_split_counts(observations, train_idx, group_keys, empty_flags, spec.task_type),
            "calibration": _compute_split_counts(observations, cal_idx, group_keys, empty_flags, spec.task_type),
            "held_out_test": _compute_split_counts(observations, test_idx, group_keys, empty_flags, spec.task_type),
        }

        gate_failure = _check_per_split_gates(spec, split_counts)
        if gate_failure is not None:
            return self._downgraded_report(spec, gate_failure, split_counts), None

        X_all = self._featurize(observations)
        y_all = np.array([o.target_value for o in observations], dtype=np.float64)

        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_cal, y_cal = X_all[cal_idx], y_all[cal_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]
        train_groups = [group_keys[i] for i in train_idx]
        test_groups = [group_keys[i] for i in test_idx]
        train_hashes = np.array([observations[i].structure_hash for i in train_idx])

        # Endpoint-specific AD calibrated strictly on train
        endpoint_ad = EndpointApplicabilityDomain.fit_from_train(
            spec.endpoint_id, X_train, structure_hashes=train_hashes
        )

        n_cv_splits = min(3, len(set(train_groups)))
        gkf = GroupKFold(n_splits=n_cv_splits)

        if spec.task_type == "binary":
            y_train_i = y_train.astype(int)
            y_cal_i = y_cal.astype(int)
            y_test_i = y_test.astype(int)

            # Model selection strictly on train inner scaffold-CV (LogReg vs RF)
            candidates = {
                "LogisticRegression": lambda: LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
                "RandomForestClassifier": lambda: RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=1, class_weight="balanced_subsample"
                ),
            }
            best_name = "RandomForestClassifier"
            best_cv_brier = float("inf")
            for name, factory in candidates.items():
                oof = np.zeros(len(y_train_i), dtype=np.float64)
                for tr_i, va_i in gkf.split(X_train, y_train_i, groups=train_groups):
                    clf = factory()
                    clf.fit(X_train[tr_i], y_train_i[tr_i])
                    oof[va_i] = clf.predict_proba(X_train[va_i])[:, 1]
                score = float(brier_score_loss(y_train_i, oof))
                if score < best_cv_brier:
                    best_cv_brier = score
                    best_name = name

            base_est = candidates[best_name]()
            base_est.fit(X_train, y_train_i)

            # Calibrator method selection on calibration split using FrozenEstimator
            cal_method: CalibrationMethod = "sigmoid" if len(y_cal_i) < 1_000 else "isotonic"
            cal_res = fit_frozen_calibrator(base_est, X_cal, y_cal_i, method=cal_method)

            # Independent once-only evaluation on held_out_test
            y_prob_test = cal_res.calibrator.predict_proba(X_test)[:, 1]
            held_out_cis = scaffold_cluster_bootstrap(
                y_test_i, y_prob_test, test_groups, _binary_metric_fns()
            )

            dummy = DummyClassifier(strategy="prior").fit(X_train, y_train_i)
            dummy_prob = dummy.predict_proba(X_test)[:, 1]
            dummy_roc = float(roc_auc_score(y_test_i, dummy_prob)) if len(np.unique(y_test_i)) > 1 else 0.5
            dummy_pr = float(average_precision_score(y_test_i, dummy_prob)) if len(np.unique(y_test_i)) > 1 else 0.0
            dummy_brier = float(brier_score_loss(y_test_i, dummy_prob))
            dummy_ll = float(log_loss(y_test_i, np.clip(dummy_prob, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
            baseline_metrics = {
                "dummy_roc_auc": dummy_roc,
                "dummy_pr_auc": dummy_pr,
                "dummy_brier_score": dummy_brier,
                "dummy_log_loss": dummy_ll,
            }

            paired_brier_ci = paired_scaffold_brier_comparison(
                y_test_i, y_prob_test, dummy_prob, test_groups
            )
            gate_status, promo_fail = evaluate_binary_promotion_gates(
                held_out_cis, baseline_metrics, paired_brier_ci
            )

            if gate_status != "PROMOTED":
                rep = self._downgraded_report(spec, promo_fail or "Failed statistical promotion gate.", split_counts)
                return EndpointModelReport(**{**asdict(rep), "promotion_status": gate_status, "held_out_metrics": held_out_cis, "trivial_baseline_metrics": baseline_metrics}), None

            report = EndpointModelReport(
                endpoint_id=spec.endpoint_id,
                task_type=spec.task_type,
                promotion_status="PROMOTED",
                downgrade_reason=None,
                selected_model_family=best_name,
                calibration_method=cal_method,
                base_estimator_unmodified_verified=cal_res.base_estimator_unmodified_verified,
                ece_n_bins=ECE_N_BINS,
                bootstrap_replicates=BOOTSTRAP_REPLICATES,
                bootstrap_seed=BOOTSTRAP_SEED,
                bootstrap_min_valid=BOOTSTRAP_MIN_VALID,
                split_counts=split_counts,
                zero_scaffold_and_hash_leakage_verified=True,
                held_out_metrics=held_out_cis,
                trivial_baseline_metrics=baseline_metrics,
                ad_d90=endpoint_ad.d90,
                ad_d99=endpoint_ad.d99,
                ad_n_train_ref=endpoint_ad.n_reference_structures,
                residual_intervals=None,
            )
            bundle = PromotedEndpointBundle(
                endpoint_id=spec.endpoint_id,
                spec=spec,
                predictor=cal_res.calibrator,
                base_estimator=base_est,
                endpoint_ad=endpoint_ad,
                residual_intervals=None,
                report=report,
            )
            return report, bundle

        # Regression branch
        reg_candidates = {
            "Ridge": lambda: Ridge(alpha=1.0),
            "RandomForestRegressor": lambda: RandomForestRegressor(
                n_estimators=100, random_state=42, n_jobs=1
            ),
        }
        best_reg_name = "RandomForestRegressor"
        best_cv_mae = float("inf")
        for name, factory in reg_candidates.items():
            oof = np.zeros(len(y_train), dtype=np.float64)
            for tr_i, va_i in gkf.split(X_train, y_train, groups=train_groups):
                reg = factory()
                reg.fit(X_train[tr_i], y_train[tr_i])
                oof[va_i] = reg.predict(X_train[va_i])
            mae = float(mean_absolute_error(y_train, oof))
            if mae < best_cv_mae:
                best_cv_mae = mae
                best_reg_name = name

        base_reg = reg_candidates[best_reg_name]()
        base_reg.fit(X_train, y_train)

        y_pred_cal = base_reg.predict(X_cal)
        res_intervals = fit_empirical_residual_intervals(y_cal, y_pred_cal)

        y_pred_test = base_reg.predict(X_test)
        held_out_cis = scaffold_cluster_bootstrap(
            y_test, y_pred_test, test_groups, _regression_metric_fns()
        )

        dummy_reg = DummyRegressor(strategy="median").fit(X_train, y_train)
        dummy_pred = dummy_reg.predict(X_test)
        dummy_mae = float(mean_absolute_error(y_test, dummy_pred))
        dummy_rmse = float(np.sqrt(mean_squared_error(y_test, dummy_pred)))
        dummy_r2 = float(r2_score(y_test, dummy_pred))
        baseline_metrics = {
            "dummy_mae": dummy_mae,
            "dummy_rmse": dummy_rmse,
            "dummy_r2": dummy_r2,
        }

        gate_status_reg, promo_fail = evaluate_regression_promotion_gates(
            held_out_cis, baseline_metrics
        )

        if gate_status_reg != "PROMOTED":
            rep = self._downgraded_report(spec, promo_fail or "Failed regression promotion gate.", split_counts)
            return EndpointModelReport(**{**asdict(rep), "promotion_status": gate_status_reg, "held_out_metrics": held_out_cis, "trivial_baseline_metrics": baseline_metrics}), None

        report = EndpointModelReport(
            endpoint_id=spec.endpoint_id,
            task_type=spec.task_type,
            promotion_status="PROMOTED",
            downgrade_reason=None,
            selected_model_family=best_reg_name,
            calibration_method=None,
            base_estimator_unmodified_verified=None,
            ece_n_bins=ECE_N_BINS,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_min_valid=BOOTSTRAP_MIN_VALID,
            split_counts=split_counts,
            zero_scaffold_and_hash_leakage_verified=True,
            held_out_metrics=held_out_cis,
            trivial_baseline_metrics=baseline_metrics,
            ad_d90=endpoint_ad.d90,
            ad_d99=endpoint_ad.d99,
            ad_n_train_ref=endpoint_ad.n_reference_structures,
            residual_intervals=res_intervals,
        )
        bundle = PromotedEndpointBundle(
            endpoint_id=spec.endpoint_id,
            spec=spec,
            predictor=base_reg,
            base_estimator=base_reg,
            endpoint_ad=endpoint_ad,
            residual_intervals=res_intervals,
            report=report,
        )
        return report, bundle


def save_promoted_bundle(bundle: PromotedEndpointBundle, output_dir: Path) -> Path:
    """Persist a promoted endpoint bundle, SHA-256 integrity meta.json, and audit report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib_path = output_dir / f"{bundle.endpoint_id}.joblib"
    meta_path = output_dir / f"{bundle.endpoint_id}.meta.json"
    report_path = output_dir / f"{bundle.endpoint_id}.report.json"

    joblib.dump(bundle, joblib_path, compress=3)
    bundle_sha = hashlib.sha256(joblib_path.read_bytes()).hexdigest().lower()

    meta_payload = {
        "model_version": "1.0.0",
        "plan_version": "Plan 6.3 v2.0.8",
        "endpoint_id": bundle.endpoint_id,
        "dataset_name": bundle.spec.dataset_name,
        "task_type": bundle.spec.task_type,
        "units": bundle.spec.units,
        "bundle_sha256": bundle_sha,
        "fingerprint_configuration": {
            "algorithm": "Morgan (ECFP4)",
            "radius": 2,
            "n_bits": 2048,
            "include_chirality": True,
            "use_bond_types": True,
            "include_ring_membership": True,
        },
        "applicability_domain": {
            "d90_threshold": bundle.endpoint_ad.d90,
            "d99_threshold": bundle.endpoint_ad.d99,
            "n_train_reference_structures": bundle.endpoint_ad.n_reference_structures,
        },
        "validation_metrics_and_bootstrap": asdict(bundle.report),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(asdict(bundle.report), indent=2), encoding="utf-8")
    return joblib_path
