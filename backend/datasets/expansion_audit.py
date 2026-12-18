"""
Phase 2 — Dataset Provenance, SHA-256 Manifest, and Split-Gate Expansion Audit.

Audits the existing 10 external TDC datasets and 21 external endpoints against
pre-registered scaffold-disjoint sample-size & minority-class gates, quantifying
exact expansion gaps for lookup-only endpoints (DILI, ClinTox, PPBR, Clearance).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.assessment.external_loader import ExternalDatasetLoader
from backend.assessment.registry import ENDPOINT_REGISTRY, get_endpoint_spec, get_operational_status
from backend.assessment.trainer import split_three_way_scaffold_disjoint


class ManifestFileVerification(BaseModel):
    dataset_name: str
    raw_path: str
    expected_sha256: str
    actual_sha256: Optional[str] = None
    sha256_match: bool


class SplitGateDetail(BaseModel):
    n_total: int
    n_positive: Optional[int] = None
    n_negative: Optional[int] = None
    n_minority: Optional[int] = None


class EndpointGateAuditItem(BaseModel):
    endpoint_id: str
    dataset_name: str
    operational_status: str
    task_type: str
    species_filter: Optional[str] = None
    n_curated_observations: int
    train: SplitGateDetail
    calibration: SplitGateDetail
    held_out_test: SplitGateDetail
    passes_sample_and_minority_gates: bool
    gate_failure_reasons: List[str] = Field(default_factory=list)


class Phase2DatasetAuditReport(BaseModel):
    raw_manifest_files_checked: int
    raw_manifest_sha256_mismatches: int
    manifest_verifications: List[ManifestFileVerification] = Field(default_factory=list)
    endpoint_audits: List[EndpointGateAuditItem] = Field(default_factory=list)
    eligible_count: int
    blocked_or_lookup_only_count: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_phase2_dataset_audit(*, workspace_root: Optional[Path] = None) -> Phase2DatasetAuditReport:
    """Verify raw external manifest SHA-256s and audit per-split sample/minority gates."""
    root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
    manifest_path = root / "data" / "external" / "manifest.json"
    verifications: List[ManifestFileVerification] = []
    mismatches = 0

    if manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        datasets = manifest_data.get("datasets", [])
        if isinstance(datasets, dict):
            iter_items = list(datasets.items())
        else:
            iter_items = [(d.get("dataset_name", d.get("dataset_id", d.get("name", f"ds_{i}"))), d) for i, d in enumerate(datasets)]

        for ds_name, entry in iter_items:
            raw_rel = entry.get("raw_file_path") or entry.get("raw_path") or entry.get("raw_file") or ""
            expected = str(entry.get("raw_sha256") or entry.get("sha256") or "").lower()
            raw_full = (root / raw_rel).resolve() if raw_rel else Path()
            if raw_rel and raw_full.exists() and raw_full.is_file():
                actual = _sha256_file(raw_full).lower()
                ok = (actual == expected) if expected else True
            else:
                actual = None
                ok = False
            if not ok:
                mismatches += 1
            verifications.append(
                ManifestFileVerification(
                    dataset_name=str(ds_name),
                    raw_path=str(raw_rel),
                    expected_sha256=expected,
                    actual_sha256=actual,
                    sha256_match=ok,
                )
            )

    loader = ExternalDatasetLoader(workspace_root=root)
    audits: List[EndpointGateAuditItem] = []

    for ep_id in ENDPOINT_REGISTRY:
        spec = get_endpoint_spec(ep_id)
        if not spec.curated_filename:
            continue
        op_status = get_operational_status(ep_id)
        audit = loader.audit_endpoint(ep_id)
        obs = list(audit.observations)
        train_idx, cal_idx, test_idx, _, _ = split_three_way_scaffold_disjoint(
            obs, task_type=spec.task_type
        )

        def _detail(indices: List[int]) -> SplitGateDetail:
            if spec.task_type == "binary":
                pos = sum(1 for i in indices if int(round(obs[i].target_value)) == 1)
                neg = len(indices) - pos
                return SplitGateDetail(
                    n_total=len(indices),
                    n_positive=pos,
                    n_negative=neg,
                    n_minority=min(pos, neg),
                )
            return SplitGateDetail(n_total=len(indices))

        tr_d = _detail(train_idx)
        ca_d = _detail(cal_idx)
        te_d = _detail(test_idx)

        reasons: List[str] = []
        if tr_d.n_total < spec.min_train_total:
            reasons.append(f"train n_total={tr_d.n_total} < {spec.min_train_total}")
        if ca_d.n_total < spec.min_cal_total:
            reasons.append(f"calibration n_total={ca_d.n_total} < {spec.min_cal_total}")
        if te_d.n_total < spec.min_test_total:
            reasons.append(f"held_out_test n_total={te_d.n_total} < {spec.min_test_total}")

        if spec.task_type == "binary":
            if spec.min_train_minority and (tr_d.n_minority or 0) < spec.min_train_minority:
                reasons.append(f"train minority={tr_d.n_minority} < {spec.min_train_minority}")
            if spec.min_cal_minority and (ca_d.n_minority or 0) < spec.min_cal_minority:
                reasons.append(f"calibration minority={ca_d.n_minority} < {spec.min_cal_minority}")
            if spec.min_test_minority and (te_d.n_minority or 0) < spec.min_test_minority:
                reasons.append(f"held_out_test minority={te_d.n_minority} < {spec.min_test_minority}")

        audits.append(
            EndpointGateAuditItem(
                endpoint_id=ep_id,
                dataset_name=spec.dataset_name,
                operational_status=op_status,
                task_type=spec.task_type,
                species_filter=spec.species_filter,
                n_curated_observations=len(obs),
                train=tr_d,
                calibration=ca_d,
                held_out_test=te_d,
                passes_sample_and_minority_gates=(len(reasons) == 0),
                gate_failure_reasons=reasons,
            )
        )

    eligible_cnt = sum(1 for a in audits if a.passes_sample_and_minority_gates)
    return Phase2DatasetAuditReport(
        raw_manifest_files_checked=len(verifications),
        raw_manifest_sha256_mismatches=mismatches,
        manifest_verifications=verifications,
        endpoint_audits=audits,
        eligible_count=eligible_cnt,
        blocked_or_lookup_only_count=len(audits) - eligible_cnt,
    )
