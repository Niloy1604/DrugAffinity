"""Layer 3 — Target-Specific Selection & Qualification Policy Builders + Cross-Target Isolation."""

from __future__ import annotations

from typing import List
from pydantic import BaseModel

from backend.physics.docking.runner import MultiTargetDockingProvenance
from backend.screening.qualification import QualificationPolicyConfig
from backend.screening.selection import SelectionPolicyConfig, TargetBenchmarkSpec
from backend.targets.target_profile import TargetProfile


class CrossTargetMixingError(ValueError):
    """Raised if results from unrelated targets/protocols are mixed into one ranking."""


class MultiTargetEvaluationProvenance(BaseModel):
    target_id: str
    target_variant: str
    protein_structure_id: str
    binding_site_id: str
    docking_protocol_id: str
    prediction_model_id: str
    dataset_version: str
    evaluation_run_id: str
    is_target_scientifically_validated: bool


def build_selection_policy_for_target(
    profile: TargetProfile,
    *,
    top_k: int = 20,
    max_per_scaffold: int = 2,
) -> SelectionPolicyConfig:
    """Build SelectionPolicyConfig from a TargetProfile without hardcoding EGFR."""
    bm = TargetBenchmarkSpec(
        target_id=profile.target_id,
        endpoint_name=profile.potency_endpoint_name,
        measurement_type="TARGET_SPECIFIC_POTENCY_ESTIMATE",
        units=profile.potency_units,
        direction=profile.potency_direction,
        threshold_value=profile.potency_threshold,
        threshold_justification=profile.potency_threshold_justification,
    )
    return SelectionPolicyConfig(
        target_id=profile.target_id,
        min_pic50_threshold=profile.potency_threshold,
        top_k=top_k,
        max_per_scaffold=max_per_scaffold,
        exclude_out_of_domain=profile.exclude_out_of_domain,
        benchmark_spec=bm,
    )


def build_qualification_policy_for_target(profile: TargetProfile) -> QualificationPolicyConfig:
    """Build 8-gate QualificationPolicyConfig from a TargetProfile."""
    return QualificationPolicyConfig(
        target_id=profile.target_id,
        min_pic50_threshold=profile.potency_threshold,
        max_herg_risk_probability=profile.max_herg_risk_probability,
        min_caco2_logPapp=profile.min_caco2_logPapp,
        max_sa_score=profile.max_sa_score,
        require_docking_pass=profile.require_docking_pass,
        exclude_out_of_domain=profile.exclude_out_of_domain,
        required_mandatory_endpoints=profile.required_mandatory_safety_endpoints,
    )


def assert_single_target_docking_cohort(
    records: List[MultiTargetDockingProvenance],
    *,
    expected_target_id: str,
) -> None:
    """Prevent docking results from unrelated targets or protocols from being mixed."""
    exp = expected_target_id.strip().lower()
    protocols = {r.docking_protocol_id for r in records}
    for r in records:
        if r.target_id.strip().lower() != exp:
            raise CrossTargetMixingError(
                f"Cannot mix target '{r.target_id}' docking result into '{expected_target_id}' ranking."
            )
    if len(protocols) > 1:
        raise CrossTargetMixingError(
            f"Cannot compare raw docking scores across different protocols: {sorted(protocols)}"
        )


def build_provenance_record(
    profile: TargetProfile,
    *,
    evaluation_run_id: str,
    structure_id: str | None = None,
    binding_site_id: str | None = None,
) -> MultiTargetEvaluationProvenance:
    struct = profile.get_structure(structure_id)
    site = profile.get_binding_site(binding_site_id)
    return MultiTargetEvaluationProvenance(
        target_id=profile.target_id,
        target_variant=struct.variant_id,
        protein_structure_id=struct.structure_id,
        binding_site_id=site.binding_site_id,
        docking_protocol_id=profile.docking_protocol_id,
        prediction_model_id=profile.prediction_model_id,
        dataset_version=profile.dataset_version,
        evaluation_run_id=evaluation_run_id,
        is_target_scientifically_validated=profile.is_scientifically_validated,
    )
