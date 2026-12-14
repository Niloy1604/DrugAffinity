"""Deterministic candidate ranking for Plan 6.2."""

from __future__ import annotations

from typing import Dict, Iterable, List

from backend.screening.models import ProvisionalCandidate


def rank_provisional_candidates(
    candidates: Iterable[ProvisionalCandidate],
    *,
    min_input_index_map: Dict[str, int],
    top_n: int,
) -> List[ProvisionalCandidate]:
    """
    Rank eligible prospective candidates deterministically by:
      1. predicted_pIC50 descending
      2. structure_hash ascending
      3. earliest input_index ascending

    Assigns contiguous 1-based provisional_rank and returns up to top_n items.
    """
    ordered = sorted(
        candidates,
        key=lambda c: (
            -(c.predicted_pIC50 if c.predicted_pIC50 is not None else float("-inf")),
            c.structure_hash,
            min_input_index_map.get(c.structure_hash, 0),
        ),
    )

    ranked: List[ProvisionalCandidate] = []
    limit = min(top_n, len(ordered))
    for rank_idx, cand in enumerate(ordered[:limit], start=1):
        ranked.append(cand.model_copy(update={"provisional_rank": rank_idx}))
    return ranked
