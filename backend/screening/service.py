"""Target-based screening and candidate generation engine (Plan 6.2 v2.2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rdkit import DataStructs

from backend.cheminformatics.fingerprints import FingerprintConfig, MorganFingerprintGenerator
from backend.ml.inference import (
    DISAGREEMENT_INTERPRETATION_NOTE,
    BioactivityInferenceService,
)
from backend.preprocessing.cleaner import MolecularCleaner, StandardizationStatus
from backend.screening.candidate_filter import (
    compute_sensitivity_report,
    filter_prospective_candidates,
)
from backend.screening.dataset_loader import EgfrDatasetLoader
from backend.screening.models import (
    CohortType,
    DEFAULT_SAFETY_NOTICE,
    ExperimentalAssayRecord,
    ProvisionalCandidate,
    ReferenceLigandMetadata,
    ResolvedTargetMetadata,
    ScreeningRequest,
    ScreeningResult,
    ScreeningSummary,
)
from backend.screening.ranking import rank_provisional_candidates
from backend.screening.safety_interface import DefaultUnscreenedSafetyGate, SafetyGateProtocol
from backend.screening.target_resolver import TargetResolver

DEFAULT_REFERENCE_COMPOUND_ID = "CHEMBL939"
DEFAULT_REFERENCE_NAME = "Gefitinib"
DEFAULT_REFERENCE_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"


class InvalidReferenceSmilesError(ValueError):
    """Raised when a custom reference_smiles cannot be standardized."""


class ScreeningValidationError(ValueError):
    """Raised when a screening request violates operational boundaries."""


@dataclass
class _DeduplicatedInputGroup:
    """In-memory accumulation for deduplicating submitted candidates by structure_hash."""

    first_input_index: int
    structure_hash: str
    standardized_smiles: str
    primary_compound_id: Optional[str]
    associated_compound_ids: List[str]
    replicate_count: int = 1


def _has_conflicting_assays(records: List[ExperimentalAssayRecord]) -> bool:
    """Return True if any record carries a discordant-duplicate exclusion or >0.5 pIC50 spread."""
    if any(r.exclusion_reason and "discordant" in r.exclusion_reason.lower() for r in records):
        return True
    vals = [r.experimental_pic50 for r in records if r.experimental_pic50 is not None]
    if len(vals) >= 2 and (max(vals) - min(vals)) > 0.5:
        return True
    return False


class TargetScreeningService:
    """
    Coordinates target resolution, T001 historical overlap detection, frozen RF
    bioactivity prediction, applicability domain routing, Tanimoto similarity,
    and Plan 6.3 safety-gate hooks.
    """

    def __init__(
        self,
        *,
        inference_service: Optional[BioactivityInferenceService] = None,
        target_resolver: Optional[TargetResolver] = None,
        dataset_loader: Optional[EgfrDatasetLoader] = None,
        safety_gate: Optional[SafetyGateProtocol] = None,
    ) -> None:
        self._inference = inference_service or BioactivityInferenceService()
        self._target_resolver = target_resolver or TargetResolver()
        self._dataset_loader = dataset_loader or EgfrDatasetLoader()
        self._safety_gate: SafetyGateProtocol = safety_gate or DefaultUnscreenedSafetyGate()
        self._cleaner = MolecularCleaner(
            strip_salts=True,
            neutralize_charges=True,
            preserve_stereochemistry=True,
        )
        self._fp_gen = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

    def _resolve_target(self, target_name: str) -> ResolvedTargetMetadata:
        model_status = self._inference.get_model_status()
        return self._target_resolver.resolve(
            target_name,
            model_artifact_sha256=model_status["model_artifact_sha256"],
            manifest_sha256=model_status["manifest_sha256"],
        )

    def _resolve_reference(
        self, reference_smiles: Optional[str]
    ) -> Tuple[ReferenceLigandMetadata, Any]:
        if reference_smiles is None:
            raw_ref = DEFAULT_REFERENCE_SMILES
            ref_id: Optional[str] = DEFAULT_REFERENCE_COMPOUND_ID
            ref_name: Optional[str] = DEFAULT_REFERENCE_NAME
        else:
            raw_ref = reference_smiles
            ref_id = None
            ref_name = "Custom Reference Ligand"

        if not isinstance(raw_ref, str) or not raw_ref.strip():
            raise InvalidReferenceSmilesError("reference_smiles must be a non-empty SMILES string.")

        cleaned = self._cleaner.clean_smiles(raw_ref)
        if (
            cleaned.status
            in (
                StandardizationStatus.FAILED_INVALID_SMILES,
                StandardizationStatus.FAILED_VALENCE_ERROR,
            )
            or not cleaned.standardized_smiles
            or not cleaned.structure_hash
        ):
            raise InvalidReferenceSmilesError(
                cleaned.error_message or "Invalid reference_smiles."
            )

        ref_bv = self._fp_gen.generate_bitvect(cleaned.standardized_smiles)
        meta = ReferenceLigandMetadata(
            reference_compound_id=ref_id,
            reference_name=ref_name,
            reference_original_smiles=raw_ref,
            reference_standardized_smiles=cleaned.standardized_smiles,
            reference_structure_hash=cleaned.structure_hash,
        )
        return meta, ref_bv

    def _build_experimental_candidate(
        self,
        *,
        cohort: CohortType,
        structure_hash: str,
        standardized_smiles: str,
        primary_compound_id: Optional[str],
        associated_compound_ids: List[str],
        replicate_count: int,
        overlaps_train: bool,
        overlaps_test: bool,
        overlaps_neither: bool,
        exclusion_reasons: List[str],
        experimental_records: List[ExperimentalAssayRecord],
        ref_meta: ReferenceLigandMetadata,
    ) -> ProvisionalCandidate:
        return ProvisionalCandidate(
            provisional_rank=None,
            cohort=cohort,
            structure_hash=structure_hash,
            standardized_smiles=standardized_smiles,
            primary_compound_id=primary_compound_id,
            associated_compound_ids=associated_compound_ids,
            replicate_count=replicate_count,
            overlaps_t001_training=overlaps_train,
            overlaps_t001_test=overlaps_test,
            overlaps_t001_neither=overlaps_neither,
            historical_exclusion_reasons=exclusion_reasons,
            predicted_pIC50=None,
            estimated_ic50_nM=None,
            model_artifact_sha256=None,
            prediction_context="EXCLUDED_RETROSPECTIVE",
            is_in_sample_prediction=None,
            ensemble_disagreement=None,
            disagreement_interpretation_note=None,
            reference_compound_id=ref_meta.reference_compound_id,
            reference_name=ref_meta.reference_name,
            reference_original_smiles=ref_meta.reference_original_smiles,
            reference_standardized_smiles=ref_meta.reference_standardized_smiles,
            reference_structure_hash=ref_meta.reference_structure_hash,
            tanimoto_similarity_to_reference=None,
            ad_distance=None,
            ad_status=None,
            experimental_records=experimental_records,
            has_conflicting_experimental_assays=_has_conflicting_assays(experimental_records),
            toxicity_gate_status="NOT_EVALUATED",
            admet_status="NOT_EVALUATED",
            preclinical_suitability_probability=None,
            preclinical_suitability_status="NOT_ESTIMABLE",
            is_provisional_potency_only=True,
            safety_notice=DEFAULT_SAFETY_NOTICE,
        )

    def screen_prospective(self, request: ScreeningRequest) -> ScreeningResult:
        """
        Screen newly supplied prospective candidates for EGFR bioactivity, excluding any
        structure matching T001 OUTER_TRAIN, OUTER_TEST, or NEITHER historical cohorts.
        """
        target_meta = self._resolve_target(request.target_name)
        if request.candidates is None:
            raise ScreeningValidationError("candidates must be provided for prospective screening.")
        if len(request.candidates) > request.max_prospective_batch_size:
            raise ScreeningValidationError(
                f"Submitted candidate batch size {len(request.candidates)} exceeds "
                f"max_prospective_batch_size={request.max_prospective_batch_size}."
            )

        ref_meta, ref_bv = self._resolve_reference(request.reference_smiles)

        groups: Dict[str, _DeduplicatedInputGroup] = {}
        failed_records: List[Dict[str, Any]] = []
        succeeded_rows = 0

        for input_index, row in enumerate(request.candidates):
            cid_raw = row.get("compound_id") if row.get("compound_id") is not None else row.get("id")
            cid = str(cid_raw) if cid_raw is not None else None
            raw_smiles = row.get("smiles")

            if not isinstance(raw_smiles, str) or not raw_smiles.strip():
                failed_records.append(
                    {
                        "input_index": input_index,
                        "compound_id": cid,
                        "original_smiles": raw_smiles,
                        "error_message": "Missing or empty SMILES.",
                    }
                )
                continue

            cleaned = self._cleaner.clean_smiles(raw_smiles)
            if (
                cleaned.status
                in (
                    StandardizationStatus.FAILED_INVALID_SMILES,
                    StandardizationStatus.FAILED_VALENCE_ERROR,
                )
                or not cleaned.standardized_smiles
                or not cleaned.structure_hash
            ):
                failed_records.append(
                    {
                        "input_index": input_index,
                        "compound_id": cid,
                        "original_smiles": raw_smiles,
                        "error_message": cleaned.error_message or "Invalid SMILES structure.",
                    }
                )
                continue

            succeeded_rows += 1
            sh = cleaned.structure_hash
            if sh not in groups:
                assoc = [cid] if cid else []
                groups[sh] = _DeduplicatedInputGroup(
                    first_input_index=input_index,
                    structure_hash=sh,
                    standardized_smiles=cleaned.standardized_smiles,
                    primary_compound_id=cid,
                    associated_compound_ids=assoc,
                    replicate_count=1,
                )
            else:
                grp = groups[sh]
                grp.replicate_count += 1
                if cid and cid not in grp.associated_compound_ids:
                    grp.associated_compound_ids.append(cid)
                if grp.primary_compound_id is None and cid is not None:
                    grp.primary_compound_id = cid

        historical_overlap_review: List[ProvisionalCandidate] = []
        prospective_unseen: List[ProvisionalCandidate] = []
        min_input_index_map: Dict[str, int] = {}

        for grp in groups.values():
            min_input_index_map[grp.structure_hash] = grp.first_input_index
            cohorts = self._dataset_loader.get_cohorts_for_hash(grp.structure_hash)

            if cohorts:
                overlaps_train = "OUTER_TRAIN" in cohorts
                overlaps_test = "OUTER_TEST" in cohorts
                overlaps_neither = "NEITHER" in cohorts

                if overlaps_train:
                    primary_cohort: CohortType = "OUTER_TRAIN"
                elif overlaps_test:
                    primary_cohort = "OUTER_TEST"
                else:
                    primary_cohort = "NEITHER"

                reasons: List[str] = []
                if overlaps_train:
                    reasons.append("Matches T001 OUTER_TRAIN historical structure.")
                if overlaps_test:
                    reasons.append("Matches T001 OUTER_TEST held-out structure.")
                if overlaps_neither:
                    reasons.append("Matches T001 NEITHER excluded historical structure.")

                exp_records = self._dataset_loader.get_records_for_hash(grp.structure_hash)
                for rec in exp_records:
                    if rec.exclusion_reason and rec.exclusion_reason not in reasons:
                        reasons.append(rec.exclusion_reason)

                historical_overlap_review.append(
                    self._build_experimental_candidate(
                        cohort=primary_cohort,
                        structure_hash=grp.structure_hash,
                        standardized_smiles=grp.standardized_smiles,
                        primary_compound_id=grp.primary_compound_id,
                        associated_compound_ids=grp.associated_compound_ids,
                        replicate_count=grp.replicate_count,
                        overlaps_train=overlaps_train,
                        overlaps_test=overlaps_test,
                        overlaps_neither=overlaps_neither,
                        exclusion_reasons=reasons,
                        experimental_records=exp_records,
                        ref_meta=ref_meta,
                    )
                )
                continue

            # Unseen prospective candidate
            pred = self._inference.predict_smiles(
                grp.standardized_smiles,
                target_id=target_meta.target_id,
            )
            cand_bv = self._fp_gen.generate_bitvect(grp.standardized_smiles)
            tanimoto = float(DataStructs.TanimotoSimilarity(cand_bv, ref_bv))
            gate_outcome = self._safety_gate.evaluate(
                structure_hash=grp.structure_hash,
                standardized_smiles=grp.standardized_smiles,
                predicted_pic50=pred.predicted_pIC50,
            )

            prospective_unseen.append(
                ProvisionalCandidate(
                    provisional_rank=None,
                    cohort="PROSPECTIVE",
                    structure_hash=grp.structure_hash,
                    standardized_smiles=grp.standardized_smiles,
                    primary_compound_id=grp.primary_compound_id,
                    associated_compound_ids=grp.associated_compound_ids,
                    replicate_count=grp.replicate_count,
                    overlaps_t001_training=False,
                    overlaps_t001_test=False,
                    overlaps_t001_neither=False,
                    historical_exclusion_reasons=[],
                    predicted_pIC50=pred.predicted_pIC50,
                    estimated_ic50_nM=pred.estimated_ic50_nM,
                    model_artifact_sha256=target_meta.model_artifact_sha256,
                    prediction_context="PROSPECTIVE_UNSEEN",
                    is_in_sample_prediction=False,
                    ensemble_disagreement=pred.ensemble_disagreement,
                    disagreement_interpretation_note=DISAGREEMENT_INTERPRETATION_NOTE,
                    reference_compound_id=ref_meta.reference_compound_id,
                    reference_name=ref_meta.reference_name,
                    reference_original_smiles=ref_meta.reference_original_smiles,
                    reference_standardized_smiles=ref_meta.reference_standardized_smiles,
                    reference_structure_hash=ref_meta.reference_structure_hash,
                    tanimoto_similarity_to_reference=tanimoto,
                    ad_distance=pred.ad_distance,
                    ad_status=pred.ad_status,  # type: ignore[arg-type]
                    experimental_records=[],
                    has_conflicting_experimental_assays=False,
                    toxicity_gate_status=gate_outcome.toxicity_gate_status,
                    admet_status=gate_outcome.admet_status,
                    preclinical_suitability_probability=gate_outcome.preclinical_suitability_probability,
                    preclinical_suitability_status=gate_outcome.preclinical_suitability_status,
                    is_provisional_potency_only=True,
                    safety_notice=DEFAULT_SAFETY_NOTICE,
                )
            )

        filtered = filter_prospective_candidates(
            prospective_unseen,
            min_predicted_pic50=request.min_predicted_pic50,
            include_borderline=request.include_borderline,
        )
        shortlist = rank_provisional_candidates(
            filtered.eligible_for_shortlist,
            min_input_index_map=min_input_index_map,
            top_n=request.top_n,
        )
        sensitivity_report = compute_sensitivity_report(prospective_unseen)

        summary = ScreeningSummary(
            mode="prospective",
            total_submitted_or_loaded=len(request.candidates),
            succeeded=succeeded_rows,
            failed=len(failed_records),
            unique_structures=len(groups),
            prospective_eligible_count=len(prospective_unseen),
            shortlist_count=len(shortlist),
            historical_overlap_count=len(historical_overlap_review),
            borderline_review_count=len(filtered.borderline_review),
            out_of_domain_excluded_count=filtered.out_of_domain_excluded_count,
            in_domain=filtered.in_domain_count,
            borderline=filtered.borderline_count,
            out_of_domain=filtered.out_of_domain_count,
            min_predicted_pic50=request.min_predicted_pic50,
            top_n_requested=request.top_n,
            target_metadata=target_meta,
            reference_metadata=ref_meta,
            is_provisional_potency_only=True,
            preclinical_suitability_status="NOT_ESTIMABLE",
            safety_notice=DEFAULT_SAFETY_NOTICE,
        )

        return ScreeningResult(
            summary=summary,
            prospective_shortlist=shortlist,
            historical_overlap_review=historical_overlap_review,
            retrospective_outer_test=[],
            retrospective_outer_train_summary={},
            excluded_neither_records=[],
            borderline_review=filtered.borderline_review,
            failed_records=failed_records,
            sensitivity_report=sensitivity_report,
        )

    def audit_retrospective_t001(
        self,
        request: Optional[ScreeningRequest] = None,
        *,
        max_records: Optional[int] = None,
    ) -> ScreeningResult:
        """
        Retrospective audit of the T001 EGFR dataset keeping OUTER_TRAIN, OUTER_TEST,
        and NEITHER strictly separated. Never populates prospective_shortlist.
        """
        req = request or ScreeningRequest(target_name="egfr")
        target_meta = self._resolve_target(req.target_name)
        ref_meta, ref_bv = self._resolve_reference(req.reference_smiles)

        rows = self._dataset_loader.get_records_by_row()
        if max_records is not None:
            rows = rows[:max_records]

        train_hashes: set[str] = set()
        train_record_count = 0
        test_groups: Dict[str, Tuple[str, List[str], List[ExperimentalAssayRecord]]] = {}
        neither_groups: Dict[str, Tuple[str, List[str], List[ExperimentalAssayRecord]]] = {}
        unique_hashes: set[str] = set()

        for sh, rec in rows:
            unique_hashes.add(sh)
            cid = rec.source_record_id
            std_smiles = self._dataset_loader.get_standardized_smiles(sh) or rec.original_smiles

            if rec.partition_membership == "OUTER_TRAIN":
                train_record_count += 1
                train_hashes.add(sh)
            elif rec.partition_membership == "OUTER_TEST":
                if sh not in test_groups:
                    test_groups[sh] = (std_smiles, [cid] if cid else [], [rec])
                else:
                    _, cids, recs = test_groups[sh]
                    if cid and cid not in cids:
                        cids.append(cid)
                    recs.append(rec)
            else:  # NEITHER
                if sh not in neither_groups:
                    neither_groups[sh] = (std_smiles, [cid] if cid else [], [rec])
                else:
                    _, cids, recs = neither_groups[sh]
                    if cid and cid not in cids:
                        cids.append(cid)
                    recs.append(rec)

        retrospective_outer_test: List[ProvisionalCandidate] = []
        in_domain_count = 0
        borderline_count = 0
        out_of_domain_count = 0

        for sh, (std_smiles, cids, recs) in test_groups.items():
            pred = self._inference.predict_smiles(std_smiles, target_id=target_meta.target_id)
            cand_bv = self._fp_gen.generate_bitvect(std_smiles)
            tanimoto = float(DataStructs.TanimotoSimilarity(cand_bv, ref_bv))

            if pred.ad_status == "IN_DOMAIN":
                in_domain_count += 1
            elif pred.ad_status == "BORDERLINE":
                borderline_count += 1
            else:
                out_of_domain_count += 1

            retrospective_outer_test.append(
                ProvisionalCandidate(
                    provisional_rank=None,
                    cohort="OUTER_TEST",
                    structure_hash=sh,
                    standardized_smiles=std_smiles,
                    primary_compound_id=cids[0] if cids else None,
                    associated_compound_ids=cids,
                    replicate_count=len(recs),
                    overlaps_t001_training=(sh in self._dataset_loader.train_hashes),
                    overlaps_t001_test=True,
                    overlaps_t001_neither=(sh in self._dataset_loader.neither_hashes),
                    historical_exclusion_reasons=[],
                    predicted_pIC50=pred.predicted_pIC50,
                    estimated_ic50_nM=pred.estimated_ic50_nM,
                    model_artifact_sha256=target_meta.model_artifact_sha256,
                    prediction_context="HELD_OUT_RETROSPECTIVE",
                    is_in_sample_prediction=False,
                    ensemble_disagreement=pred.ensemble_disagreement,
                    disagreement_interpretation_note=DISAGREEMENT_INTERPRETATION_NOTE,
                    reference_compound_id=ref_meta.reference_compound_id,
                    reference_name=ref_meta.reference_name,
                    reference_original_smiles=ref_meta.reference_original_smiles,
                    reference_standardized_smiles=ref_meta.reference_standardized_smiles,
                    reference_structure_hash=ref_meta.reference_structure_hash,
                    tanimoto_similarity_to_reference=tanimoto,
                    ad_distance=pred.ad_distance,
                    ad_status=pred.ad_status,  # type: ignore[arg-type]
                    experimental_records=recs,
                    has_conflicting_experimental_assays=_has_conflicting_assays(recs),
                    toxicity_gate_status="NOT_EVALUATED",
                    admet_status="NOT_EVALUATED",
                    preclinical_suitability_probability=None,
                    preclinical_suitability_status="NOT_ESTIMABLE",
                    is_provisional_potency_only=True,
                    safety_notice=DEFAULT_SAFETY_NOTICE,
                )
            )

        excluded_neither_records: List[ProvisionalCandidate] = []
        for sh, (std_smiles, cids, recs) in neither_groups.items():
            reasons = [r.exclusion_reason for r in recs if r.exclusion_reason]
            excluded_neither_records.append(
                self._build_experimental_candidate(
                    cohort="NEITHER",
                    structure_hash=sh,
                    standardized_smiles=std_smiles,
                    primary_compound_id=cids[0] if cids else None,
                    associated_compound_ids=cids,
                    replicate_count=len(recs),
                    overlaps_train=(sh in self._dataset_loader.train_hashes),
                    overlaps_test=(sh in self._dataset_loader.test_hashes),
                    overlaps_neither=True,
                    exclusion_reasons=reasons,
                    experimental_records=recs,
                    ref_meta=ref_meta,
                )
            )

        summary = ScreeningSummary(
            mode="retrospective_t001",
            total_submitted_or_loaded=len(rows),
            succeeded=len(rows) - sum(len(v[2]) for v in neither_groups.values()),
            failed=sum(len(v[2]) for v in neither_groups.values()),
            unique_structures=len(unique_hashes),
            prospective_eligible_count=0,
            shortlist_count=0,
            historical_overlap_count=0,
            borderline_review_count=0,
            out_of_domain_excluded_count=0,
            in_domain=in_domain_count,
            borderline=borderline_count,
            out_of_domain=out_of_domain_count,
            min_predicted_pic50=req.min_predicted_pic50,
            top_n_requested=req.top_n,
            target_metadata=target_meta,
            reference_metadata=ref_meta,
            is_provisional_potency_only=True,
            preclinical_suitability_status="NOT_ESTIMABLE",
            safety_notice=DEFAULT_SAFETY_NOTICE,
        )

        return ScreeningResult(
            summary=summary,
            prospective_shortlist=[],
            historical_overlap_review=[],
            retrospective_outer_test=retrospective_outer_test,
            retrospective_outer_train_summary={
                "cohort": "OUTER_TRAIN",
                "record_count": train_record_count,
                "unique_structures": len(train_hashes),
                "prediction_context": "IN_SAMPLE",
                "excluded_from_prospective_shortlist": True,
                "note": (
                    "Outer-training records were used to fit the frozen Phase 4.4 Random Forest "
                    "and are excluded from prospective candidate ranking."
                ),
            },
            excluded_neither_records=excluded_neither_records,
            borderline_review=[],
            failed_records=[],
            sensitivity_report=[],
        )
