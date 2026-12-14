"""
Candidate Compound Prediction Service & Ranker (Plan 5.1).

Wraps the SHA-256-verified BioactivityInferenceService (never calling .fit()),
computes optional Tanimoto similarity against a user-supplied reference compound
using the frozen 2048-bit Morgan (ECFP4) configuration, enforces a shared
request-level max_batch_size, generates input_index internally from submission
order, and ranks valid candidates deterministically.
"""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from rdkit import DataStructs

from backend.cheminformatics.fingerprints import MorganFingerprintGenerator
from backend.cheminformatics.models import FingerprintConfig
from backend.ml.domain import ApplicabilityDomainStatus
from backend.ml.inference import (
    BioactivityInferenceService,
    InvalidSmilesError,
    UnsupportedTargetError,
)
from backend.prediction.models import (
    BatchPredictionResult,
    BatchPredictionSummary,
    CandidateInput,
    RankedCandidatePrediction,
    SortByField,
    SortDirection,
)
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus

DEFAULT_MAX_BATCH_SIZE = 1_000

SORT_DIRECTIONS: Dict[SortByField, SortDirection] = {
    "predicted_pIC50": "descending",
    "tanimoto_similarity": "descending",
    "ad_distance": "ascending",
}


class BatchSizeLimitExceededError(ValueError):
    """Raised when submitted candidate count exceeds the configured max_batch_size."""


class InvalidReferenceSmilesError(ValueError):
    """Raised when a supplied reference_smiles is empty, invalid, or fails valence checks."""


class MissingReferenceForSortError(ValueError):
    """Raised when sort_by='tanimoto_similarity' is requested without reference_smiles."""


class InvalidSortFieldError(ValueError):
    """Raised when sort_by is not one of the supported ranking fields."""


def _coerce_candidate(item: Any, input_index: int) -> CandidateInput:
    """
    Build an internal CandidateInput with `input_index` assigned strictly from
    submission position (ignoring any client-supplied input_index).
    """
    if isinstance(item, Mapping):
        compound_id = item.get("compound_id")
        smiles = item.get("smiles")
    elif isinstance(item, tuple) and len(item) == 2:
        compound_id, smiles = item
    else:
        compound_id = getattr(item, "compound_id", None)
        smiles = getattr(item, "smiles", None)

    return CandidateInput(
        compound_id=None if compound_id is None else str(compound_id),
        smiles="" if smiles is None else str(smiles),
        input_index=input_index,
    )


def _sort_key(
    row: RankedCandidatePrediction,
    sort_by: SortByField,
) -> Tuple[float, str, int]:
    """
    Mixed-direction deterministic ranking key:
    - Primary field uses the configured direction for `sort_by`
    - Ties ALWAYS sort by `compound_id` ascending, then `input_index` ascending.
    """
    tie_compound_id = row.compound_id or ""
    if sort_by == "predicted_pIC50":
        assert row.predicted_pIC50 is not None
        return (-row.predicted_pIC50, tie_compound_id, row.input_index)
    if sort_by == "tanimoto_similarity":
        assert row.tanimoto_similarity_to_reference is not None
        return (-row.tanimoto_similarity_to_reference, tie_compound_id, row.input_index)
    if sort_by == "ad_distance":
        assert row.ad_distance is not None
        return (row.ad_distance, tie_compound_id, row.input_index)
    raise InvalidSortFieldError(f"Unsupported sort_by field: '{sort_by}'.")


class CandidatePredictionService:
    """
    Batch prediction, optional reference-similarity calculation, and deterministic
    ranking service built on top of BioactivityInferenceService.
    """

    def __init__(
        self,
        inference_service: Optional[BioactivityInferenceService] = None,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer.")
        self._inference_service = inference_service or BioactivityInferenceService()
        self._max_batch_size = int(max_batch_size)
        self._cleaner = MolecularCleaner(
            strip_salts=True,
            neutralize_charges=True,
            preserve_stereochemistry=True,
        )
        self._fp_generator = MorganFingerprintGenerator(
            config=FingerprintConfig(
                radius=2,
                n_bits=2048,
                include_chirality=True,
                use_bond_types=True,
                include_ring_membership=True,
            )
        )

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    @property
    def inference_service(self) -> BioactivityInferenceService:
        return self._inference_service

    def _validate_and_fingerprint_reference(
        self,
        reference_smiles: str,
    ) -> DataStructs.ExplicitBitVect:
        cleaned = self._cleaner.clean_smiles(reference_smiles)
        if (
            cleaned.status
            in (
                StandardizationStatus.FAILED_INVALID_SMILES,
                StandardizationStatus.FAILED_VALENCE_ERROR,
            )
            or not cleaned.standardized_smiles
        ):
            raise InvalidReferenceSmilesError(
                cleaned.error_message or "Invalid reference SMILES structure."
            )
        return self._fp_generator.generate_bitvect(cleaned.standardized_smiles)

    def predict_and_rank(
        self,
        candidates: Sequence[Union[Mapping[str, Any], Tuple[Optional[str], str], Any]],
        target_id: str = "egfr",
        reference_smiles: Optional[str] = None,
        sort_by: SortByField = "predicted_pIC50",
    ) -> BatchPredictionResult:
        """
        Evaluate a batch of candidate compounds, optionally compute Tanimoto
        similarity to a reference compound, and rank valid candidates.
        """
        model_status = self._inference_service.get_model_status()
        model_sha = str(model_status["model_artifact_sha256"])
        manifest_sha = str(model_status["manifest_sha256"])

        clean_target = (target_id or "").strip().lower()
        if clean_target != "egfr":
            raise UnsupportedTargetError(
                f"Unsupported target_id '{target_id}'. Only 'egfr' is available."
            )

        if len(candidates) > self._max_batch_size:
            raise BatchSizeLimitExceededError(
                f"Submitted batch size {len(candidates)} exceeds maximum allowed "
                f"batch size of {self._max_batch_size}."
            )

        if sort_by not in SORT_DIRECTIONS:
            raise InvalidSortFieldError(
                f"Unsupported sort_by '{sort_by}'. Expected one of {tuple(SORT_DIRECTIONS.keys())}."
            )
        sort_direction: SortDirection = SORT_DIRECTIONS[sort_by]

        if sort_by == "tanimoto_similarity" and reference_smiles is None:
            raise MissingReferenceForSortError(
                "sort_by='tanimoto_similarity' requires a valid reference_smiles."
            )

        ref_bitvect: Optional[DataStructs.ExplicitBitVect] = None
        if reference_smiles is not None:
            ref_bitvect = self._validate_and_fingerprint_reference(reference_smiles)

        internal_candidates = [
            _coerce_candidate(item, input_index=idx)
            for idx, item in enumerate(candidates)
        ]

        succeeded_rows: list[RankedCandidatePrediction] = []
        failed_rows: list[RankedCandidatePrediction] = []

        for cand in internal_candidates:
            try:
                pred = self._inference_service.predict_smiles(
                    cand.smiles,
                    target_id=clean_target,
                )
            except InvalidSmilesError as exc:
                failed_rows.append(
                    RankedCandidatePrediction(
                        input_index=cand.input_index,
                        rank=None,
                        compound_id=cand.compound_id,
                        original_smiles=cand.smiles,
                        canonical_smiles=None,
                        standardized_smiles=None,
                        standardization_status=None,
                        predicted_pIC50=None,
                        estimated_ic50_nM=None,
                        is_experimental_measurement=False,
                        reference_smiles=None,
                        tanimoto_similarity_to_reference=None,
                        ad_distance=None,
                        ad_status=None,
                        ensemble_disagreement=None,
                        disagreement_interpretation_note=None,
                        target_id=clean_target,
                        model_artifact_sha256=model_sha,
                        manifest_sha256=manifest_sha,
                        status="FAILED",
                        error_message=str(exc),
                    )
                )
                continue

            similarity: Optional[float] = None
            if ref_bitvect is not None:
                cand_bitvect = self._fp_generator.generate_bitvect(pred.standardized_smiles)
                similarity = float(DataStructs.TanimotoSimilarity(ref_bitvect, cand_bitvect))

            succeeded_rows.append(
                RankedCandidatePrediction(
                    input_index=cand.input_index,
                    rank=None,
                    compound_id=cand.compound_id,
                    original_smiles=pred.original_smiles,
                    canonical_smiles=pred.canonical_smiles,
                    standardized_smiles=pred.standardized_smiles,
                    standardization_status=pred.standardization_status,
                    predicted_pIC50=pred.predicted_pIC50,
                    estimated_ic50_nM=pred.estimated_ic50_nM,
                    is_experimental_measurement=False,
                    reference_smiles=reference_smiles if ref_bitvect is not None else None,
                    tanimoto_similarity_to_reference=similarity,
                    ad_distance=pred.ad_distance,
                    ad_status=pred.ad_status,
                    ensemble_disagreement=pred.ensemble_disagreement,
                    disagreement_interpretation_note=pred.disagreement_interpretation_note,
                    target_id=pred.target_id,
                    model_artifact_sha256=pred.model_artifact_sha256,
                    manifest_sha256=pred.manifest_sha256,
                    status="SUCCESS",
                    error_message=None,
                )
            )

        succeeded_rows.sort(key=lambda row: _sort_key(row, sort_by))
        ranked_succeeded = [
            row.model_copy(update={"rank": rank_idx})
            for rank_idx, row in enumerate(succeeded_rows, start=1)
        ]

        failed_rows.sort(key=lambda row: row.input_index)

        in_domain = sum(
            1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.IN_DOMAIN.value
        )
        borderline = sum(
            1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.BORDERLINE.value
        )
        out_of_domain = sum(
            1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.OUT_OF_DOMAIN.value
        )

        summary = BatchPredictionSummary(
            total_submitted=len(internal_candidates),
            succeeded=len(ranked_succeeded),
            failed=len(failed_rows),
            in_domain=in_domain,
            borderline=borderline,
            out_of_domain=out_of_domain,
            sort_by=sort_by,
            sort_direction=sort_direction,
            reference_supplied=ref_bitvect is not None,
            model_artifact_sha256=model_sha,
            manifest_sha256=manifest_sha,
        )

        return BatchPredictionResult(
            summary=summary,
            results=ranked_succeeded + failed_rows,
        )
