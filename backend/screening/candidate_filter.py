"""Applicability-domain routing and threshold sensitivity calculation for Plan 6.2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

from backend.screening.models import ProvisionalCandidate, ThresholdSensitivityEntry

DEFAULT_SENSITIVITY_CUTOFFS: tuple[float, ...] = (5.0, 6.0, 7.0, 8.0)


@dataclass
class FilteredProspectiveCohorts:
    """Partitioned prospective unseen candidates after AD and potency filtering."""

    eligible_for_shortlist: List[ProvisionalCandidate]
    borderline_review: List[ProvisionalCandidate]
    out_of_domain_excluded_count: int
    in_domain_count: int
    borderline_count: int
    out_of_domain_count: int


def filter_prospective_candidates(
    candidates: Iterable[ProvisionalCandidate],
    *,
    min_predicted_pic50: float,
    include_borderline: bool,
) -> FilteredProspectiveCohorts:
    """
    Route unseen prospective candidates using frozen Applicability Domain labels
    and minimum predicted pIC50 cutoff.
    """
    eligible: List[ProvisionalCandidate] = []
    borderline_review: List[ProvisionalCandidate] = []
    out_of_domain_excluded = 0
    in_domain_count = 0
    borderline_count = 0
    out_of_domain_count = 0

    for cand in candidates:
        ad_status = cand.ad_status
        pic50 = cand.predicted_pIC50

        if ad_status == "IN_DOMAIN":
            in_domain_count += 1
            if pic50 is not None and pic50 >= min_predicted_pic50:
                eligible.append(cand)
        elif ad_status == "BORDERLINE":
            borderline_count += 1
            borderline_review.append(cand)
            if include_borderline and pic50 is not None and pic50 >= min_predicted_pic50:
                eligible.append(cand)
        elif ad_status == "OUT_OF_DOMAIN":
            out_of_domain_count += 1
            out_of_domain_excluded += 1

    return FilteredProspectiveCohorts(
        eligible_for_shortlist=eligible,
        borderline_review=borderline_review,
        out_of_domain_excluded_count=out_of_domain_excluded,
        in_domain_count=in_domain_count,
        borderline_count=borderline_count,
        out_of_domain_count=out_of_domain_count,
    )


def compute_sensitivity_report(
    candidates: Iterable[ProvisionalCandidate],
    *,
    cutoffs: Sequence[float] = DEFAULT_SENSITIVITY_CUTOFFS,
) -> List[ThresholdSensitivityEntry]:
    """
    Report how many unique IN_DOMAIN structures qualify at each pIC50 cutoff.
    """
    in_domain_by_hash = {
        c.structure_hash: c.predicted_pIC50
        for c in candidates
        if c.ad_status == "IN_DOMAIN" and c.predicted_pIC50 is not None
    }
    report: List[ThresholdSensitivityEntry] = []
    for cutoff in cutoffs:
        qualifying = sum(1 for val in in_domain_by_hash.values() if val >= cutoff)
        report.append(
            ThresholdSensitivityEntry(
                min_predicted_pic50=float(cutoff),
                estimated_ic50_cutoff_nM=float(10.0 ** (9.0 - cutoff)),
                qualifying_unique_structures=qualifying,
            )
        )
    return report
