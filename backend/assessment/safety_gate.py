"""Evidence Integration & SafetyGateProtocol Implementation (Stage 6.3.5, Plan 6.3 v2.0.8)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
from rdkit import DataStructs

from backend.assessment.external_loader import ExternalAssayLookupRecord, ExternalDatasetLoader
from backend.assessment.models import (
    AdmetDevelopabilityAssessment,
    AdmetDevelopabilityState,
    EndpointAssessmentRecord,
    ExperimentalEvidenceItem,
    MolecularPropertiesSummary,
    MultiDimensionalAssessmentResult,
)
from backend.assessment.molecular_properties import compute_molecular_properties
from backend.assessment.registry import (
    ADMET_DEVELOPABILITY_ENDPOINTS,
    ENDPOINT_REGISTRY,
    MANDATORY_TOXICITY_ENDPOINTS,
    EndpointSpec,
    get_operational_status,
)
from backend.assessment.trainer import PromotedEndpointBundle
from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.ml.domain import compute_ensemble_disagreement
from backend.screening.models import AdmetStatus, ToxicityGateStatus
from backend.screening.safety_interface import SafetyGateOutcome


def _to_exp_item(rec: ExternalAssayLookupRecord) -> ExperimentalEvidenceItem:
    return ExperimentalEvidenceItem(
        dataset_name=rec.dataset_name,
        endpoint=rec.endpoint,
        experimental_value=rec.experimental_value,
        units=rec.units,
        activity_label=rec.activity_label,
        experimental_conditions=rec.experimental_conditions,
        source_citation=rec.source_citation,
    )


def _has_binary_conflict(records: List[ExternalAssayLookupRecord]) -> bool:
    vals = {int(round(r.experimental_value)) for r in records}
    return len(vals) > 1


def _has_regression_conflict(records: List[ExternalAssayLookupRecord], units: str) -> bool:
    if len(records) < 2:
        return False
    vals = [r.experimental_value for r in records]
    max_spread = 30.0 if units == "% bound" else 1.5
    return (max(vals) - min(vals)) > max_spread


class MultiDimensionalAssessmentService:
    """
    Integrates Plan 6.1.1 curated experimental lookups, promoted scaffold-validated
    models (if available on disk or injected), endpoint-specific AD, RDKit descriptors,
    and Plan 6.3 v2.0.8 SafetyGateProtocol / ADMET Developability policies.
    """

    def __init__(
        self,
        *,
        workspace_root: Optional[Path] = None,
        external_loader: Optional[ExternalDatasetLoader] = None,
        promoted_bundles: Optional[Dict[str, PromotedEndpointBundle]] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._loader = external_loader or ExternalDatasetLoader(workspace_root=self._root)
        self._bundles: Dict[str, PromotedEndpointBundle] = dict(promoted_bundles or {})

        if models_dir is not None:
            if not models_dir.exists():
                raise FileNotFoundError(f"Assessment models directory not found: {models_dir}")
            for path in sorted(models_dir.glob("*.joblib")):
                meta_path = path.with_suffix(".meta.json")
                if not meta_path.exists():
                    raise FileNotFoundError(f"Missing integrity metadata sidecar for bundle: {meta_path}")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                actual_sha = hashlib.sha256(path.read_bytes()).hexdigest().lower()
                expected_sha = str(meta.get("bundle_sha256", "")).lower()
                if not expected_sha or actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Bundle SHA-256 mismatch for {path.name}: expected {expected_sha}, got {actual_sha}."
                    )
                bundle = joblib.load(path)
                if not isinstance(bundle, PromotedEndpointBundle) or bundle.endpoint_id != meta.get("endpoint_id"):
                    raise RuntimeError(f"Incompatible or mismatched PromotedEndpointBundle in {path.name}.")
                self._bundles[bundle.endpoint_id] = bundle

        self._fp_gen = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

    def _assess_single_endpoint(
        self,
        spec: EndpointSpec,
        *,
        fp_array: np.ndarray,
        exp_records: List[ExternalAssayLookupRecord],
    ) -> EndpointAssessmentRecord:
        # Species filter for human ADMET experimental lookup
        if spec.species_filter is not None:
            relevant_exp = [
                r for r in exp_records if (r.experimental_conditions or "") == spec.species_filter
            ]
        else:
            relevant_exp = list(exp_records)

        exp_items = [_to_exp_item(r) for r in relevant_exp]
        if relevant_exp:
            conflict = (
                _has_binary_conflict(relevant_exp)
                if spec.task_type == "binary"
                else _has_regression_conflict(relevant_exp, spec.units)
            )
            return EndpointAssessmentRecord(
                endpoint_id=spec.endpoint_id,
                category=spec.category,
                task_type=spec.task_type,
                evidence_tier="EXPERIMENTAL_MEASURED",
                status="EXPERIMENTAL_MATCH",
                experimental_records=exp_items,
                has_conflicting_experimental_evidence=conflict,
                units=spec.units,
                biological_note=spec.biological_note,
            )

        op_status = get_operational_status(spec.endpoint_id)
        bundle = self._bundles.get(spec.endpoint_id)
        if bundle is None or op_status == "EXPERIMENTAL_LOOKUP_ONLY":
            return EndpointAssessmentRecord(
                endpoint_id=spec.endpoint_id,
                category=spec.category,
                task_type=spec.task_type,
                evidence_tier="UNAVAILABLE",
                status="NOT_EVALUATED",
                units=spec.units,
                biological_note=spec.biological_note,
            )

        ad_res = bundle.endpoint_ad.score(fp_array)
        if ad_res.ad_status == "OUT_OF_DOMAIN":
            return EndpointAssessmentRecord(
                endpoint_id=spec.endpoint_id,
                category=spec.category,
                task_type=spec.task_type,
                evidence_tier="UNAVAILABLE",
                status="OUT_OF_DOMAIN",
                units=spec.units,
                ad_distance=ad_res.ad_distance,
                ad_status=ad_res.ad_status,
                biological_note=spec.biological_note,
            )

        X_q = fp_array.reshape(1, -1)
        spread: Optional[float] = None
        if hasattr(bundle.base_estimator, "estimators_"):
            if spec.task_type == "binary":
                tree_probs = np.array(
                    [est.predict_proba(X_q)[0, 1] for est in bundle.base_estimator.estimators_],
                    dtype=np.float64,
                )
                spread = float(np.std(tree_probs, ddof=1)) if len(tree_probs) > 1 else 0.0
            else:
                spread = float(compute_ensemble_disagreement(bundle.base_estimator, X_q)[0])

        if op_status == "INFORMATIONAL_REVIEW_ONLY":
            status_label = "INFORMATIONAL_REVIEW_ONLY"
            ev_tier = "INFORMATIONAL_MODEL_SIGNAL"
            note = (
                f"{spec.biological_note} [INFORMATIONAL_REVIEW_ONLY: NOT an established, "
                "reliably calibrated predictive model; informational review signal only.]"
            )
        else:
            status_label = "PREDICTED_IN_DOMAIN" if ad_res.ad_status == "IN_DOMAIN" else "BORDERLINE"
            ev_tier = "CALIBRATED_MODEL_PREDICTION"
            note = spec.biological_note

        if spec.task_type == "binary":
            prob = float(bundle.predictor.predict_proba(X_q)[0, 1])
            return EndpointAssessmentRecord(
                endpoint_id=spec.endpoint_id,
                category=spec.category,
                task_type=spec.task_type,
                evidence_tier=ev_tier,  # type: ignore[arg-type]
                status=status_label,  # type: ignore[arg-type]
                predicted_probability=prob,
                units=spec.units,
                ensemble_spread=spread,
                ensemble_spread_note=(
                    "Empirical tree-prediction std (ddof=1); NOT calibrated uncertainty."
                    if spread is not None
                    else None
                ),
                ad_distance=ad_res.ad_distance,
                ad_status=ad_res.ad_status,
                biological_note=note,
            )

        pred_val = float(bundle.predictor.predict(X_q)[0])
        q80 = bundle.residual_intervals.q80_abs_residual if bundle.residual_intervals else None
        q95 = bundle.residual_intervals.q95_abs_residual if bundle.residual_intervals else None
        return EndpointAssessmentRecord(
            endpoint_id=spec.endpoint_id,
            category=spec.category,
            task_type=spec.task_type,
            evidence_tier="EMPIRICAL_REGRESSION_PREDICTION",
            status=status_label,  # type: ignore[arg-type]
            predicted_value=pred_val,
            units=spec.units,
            ensemble_spread=spread,
            ensemble_spread_note=(
                "Random Forest ensemble std (ddof=1); NOT calibrated uncertainty."
                if spread is not None
                else None
            ),
            empirical_residual_q80=q80,
            empirical_residual_q95=q95,
            uncertainty_method="EMPIRICAL_VALIDATION_RESIDUAL_INTERVAL",
            ad_distance=ad_res.ad_distance,
            ad_status=ad_res.ad_status,
            biological_note=spec.biological_note,
        )

    def assess_compound(
        self,
        *,
        structure_hash: str,
        standardized_smiles: str,
    ) -> MultiDimensionalAssessmentResult:
        """Produce a complete, evidence-separated multi-dimensional assessment."""
        fp_arr = np.zeros(2048, dtype=np.uint8)
        bv = self._fp_gen.generate_bitvect(standardized_smiles)
        DataStructs.ConvertToNumpyArray(bv, fp_arr)
        all_exp = self._loader.lookup_structure(structure_hash)
        by_ep: Dict[str, List[ExternalAssayLookupRecord]] = {}
        for r in all_exp:
            by_ep.setdefault(r.endpoint, []).append(r)

        mandatory_tox = [
            self._assess_single_endpoint(
                ENDPOINT_REGISTRY[ep],
                fp_array=fp_arr,
                exp_records=by_ep.get(ep, []),
            )
            for ep in MANDATORY_TOXICITY_ENDPOINTS
        ]

        tox21 = [
            self._assess_single_endpoint(
                spec,
                fp_array=fp_arr,
                exp_records=by_ep.get(spec.endpoint_id, []),
            )
            for spec in ENDPOINT_REGISTRY.values()
            if spec.category == "TOXICITY_TOX21"
        ]

        admet_records = [
            self._assess_single_endpoint(
                ENDPOINT_REGISTRY[ep],
                fp_array=fp_arr,
                exp_records=by_ep.get(ep, []),
            )
            for ep in ADMET_DEVELOPABILITY_ENDPOINTS
        ]

        # Preserve non-human animal observations separately for PPBR
        animal_records = [
            _to_exp_item(r)
            for r in by_ep.get("PPBR_plasma_protein_binding", [])
            if (r.experimental_conditions or "") != "Species=Homo sapiens"
        ]

        # Mutually exclusive ADMET Developability state precedence
        n_exp_admet = sum(1 for r in admet_records if r.status == "EXPERIMENTAL_MATCH")
        n_in_dom_admet = sum(1 for r in admet_records if r.status == "PREDICTED_IN_DOMAIN")
        n_covered_admet = n_exp_admet + n_in_dom_admet

        if n_covered_admet == len(ADMET_DEVELOPABILITY_ENDPOINTS):
            dev_state: AdmetDevelopabilityState = "ASSESSED"
        elif n_in_dom_admet >= 1:
            dev_state = "PARTIALLY_ASSESSED"
        elif n_exp_admet >= 1:
            dev_state = "EXPERIMENTAL_LOOKUP_ONLY"
        else:
            dev_state = "NOT_EVALUATED"

        admet_status: AdmetStatus = "ASSESSED" if dev_state == "ASSESSED" else "NOT_EVALUATED"

        props_raw = compute_molecular_properties(standardized_smiles)
        props = MolecularPropertiesSummary(
            standardized_smiles=props_raw.standardized_smiles,
            mw_da=props_raw.mw_da,
            clogp=props_raw.clogp,
            tpsa_angstrom2=props_raw.tpsa_angstrom2,
            hbd=props_raw.hbd,
            hba=props_raw.hba,
            rotatable_bonds=props_raw.rotatable_bonds,
            heavy_atoms=props_raw.heavy_atoms,
            ring_count=props_raw.ring_count,
            aromatic_rings=props_raw.aromatic_rings,
            fraction_csp3=props_raw.fraction_csp3,
            qed=props_raw.qed,
            lipinski_ro5_violations=props_raw.lipinski_ro5_violations,
            veber_violations=props_raw.veber_violations,
            pains_alerts=list(props_raw.pains_alerts),
            brenk_alerts=list(props_raw.brenk_alerts),
        )

        # SafetyGateProtocol decision policy:
        # PASS remains unavailable by default until mandatory criteria are explicitly approved.
        has_conflict = any(r.has_conflicting_experimental_evidence for r in mandatory_tox)
        has_exp_positive_mandatory = any(
            any(int(round(er.experimental_value)) == 1 for er in r.experimental_records)
            for r in mandatory_tox
        )
        has_tox21_active = any(
            any(int(round(er.experimental_value)) == 1 for er in r.experimental_records)
            for r in tox21
        )
        has_borderline_or_ood = any(
            r.status in ("BORDERLINE", "OUT_OF_DOMAIN") for r in mandatory_tox
        )
        has_structural_alerts = bool(props.pains_alerts or props.brenk_alerts)

        if (
            has_conflict
            or has_exp_positive_mandatory
            or has_tox21_active
            or has_borderline_or_ood
            or has_structural_alerts
        ):
            gate_status: ToxicityGateStatus = "REVIEW"
            gate_reason = (
                "Routed to REVIEW due to experimental toxicity/pathway/conflict/AD/structural-alert "
                "signal; PASS remains unavailable until mandatory clearance criteria are approved."
            )
        else:
            gate_status = "NOT_EVALUATED"
            gate_reason = (
                "Mandatory safety coverage incomplete or clearance criteria not yet approved; "
                "PASS is unavailable by default and missing evidence is never treated as safe."
            )

        return MultiDimensionalAssessmentResult(
            structure_hash=structure_hash,
            standardized_smiles=standardized_smiles,
            mandatory_toxicity=mandatory_tox,
            tox21_pathway_alerts=tox21,
            admet_developability=AdmetDevelopabilityAssessment(
                developability_state=dev_state,
                endpoints=admet_records,
                animal_experimental_records=animal_records,
            ),
            molecular_properties=props,
            toxicity_gate_status=gate_status,
            toxicity_gate_reason=gate_reason,
            admet_status=admet_status,
            preclinical_suitability_status="NOT_ESTIMABLE",
            preclinical_suitability_probability=None,
        )

    def evaluate(
        self,
        *,
        structure_hash: str,
        standardized_smiles: str,
        predicted_pic50: Optional[float],
    ) -> SafetyGateOutcome:
        """SafetyGateProtocol implementation compatible with Plan 6.2 TargetScreeningService."""
        res = self.assess_compound(
            structure_hash=structure_hash,
            standardized_smiles=standardized_smiles,
        )
        return SafetyGateOutcome(
            toxicity_gate_status=res.toxicity_gate_status,
            admet_status=res.admet_status,
            preclinical_suitability_status="NOT_ESTIMABLE",
            preclinical_suitability_probability=None,
            safety_gate_notes=res.toxicity_gate_reason,
        )
