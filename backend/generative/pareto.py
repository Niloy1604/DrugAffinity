"""
Multi-Objective Pareto Frontier Prioritization (Phase 1).

Assigns explicit non-dominated Pareto fronts (Pareto_Front_1, Pareto_Front_2, ...)
without inventing an opaque weighted composite score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ParetoObjectiveVector:
    """Explicit multi-objective values for one candidate (missing values stay None)."""

    structure_hash: str
    predicted_pIC50: Optional[float] = None
    aqsoldb_logS: Optional[float] = None
    caco2_logPapp: Optional[float] = None
    herg_risk_probability: Optional[float] = None
    ames_risk_probability: Optional[float] = None
    qed: Optional[float] = None


# (field_name, direction: +1 maximize, -1 minimize)
OBJECTIVE_DIRECTIONS: Tuple[Tuple[str, int], ...] = (
    ("predicted_pIC50", 1),
    ("aqsoldb_logS", 1),
    ("caco2_logPapp", 1),
    ("herg_risk_probability", -1),
    ("ames_risk_probability", -1),
    ("qed", 1),
)


def _coverage_count(v: ParetoObjectiveVector) -> int:
    return sum(1 for field, _ in OBJECTIVE_DIRECTIONS if getattr(v, field) is not None)


def _dominates(a: ParetoObjectiveVector, b: ParetoObjectiveVector) -> bool:
    """
    Return True if candidate `a` Pareto-dominates `b` on shared non-None objectives,
    requiring `a` to have at least as many evaluated objectives as `b` so missing
    endpoints never create an unfair Pareto advantage.
    """
    if _coverage_count(a) < _coverage_count(b):
        return False
    strictly_better = False
    shared_count = 0
    for field, sign in OBJECTIVE_DIRECTIONS:
        va = getattr(a, field)
        vb = getattr(b, field)
        if va is None or vb is None:
            continue
        shared_count += 1
        da = float(va) * sign
        db = float(vb) * sign
        if da < db - 1e-12:
            return False
        if da > db + 1e-12:
            strictly_better = True
    return shared_count > 0 and strictly_better


def assign_pareto_fronts(
    vectors: List[ParetoObjectiveVector],
) -> Dict[str, Tuple[int, str, str]]:
    """
    Perform non-dominated sorting and return mapping:
      structure_hash -> (front_number, "Pareto_Front_{n}", tradeoff_note)
    """
    remaining = list(vectors)
    front_num = 1
    assignments: Dict[str, Tuple[int, str, str]] = {}

    while remaining:
        front: List[ParetoObjectiveVector] = []
        next_remaining: List[ParetoObjectiveVector] = []
        for cand in remaining:
            dominated = any(
                _dominates(other, cand)
                for other in remaining
                if other.structure_hash != cand.structure_hash
            )
            if dominated:
                next_remaining.append(cand)
            else:
                front.append(cand)

        # Fallback if cyclic partial comparison occurs with sparse missing values
        if not front:
            front = remaining
            next_remaining = []

        label = f"Pareto_Front_{front_num}"
        for cand in front:
            available = [
                f for f, _ in OBJECTIVE_DIRECTIONS if getattr(cand, f) is not None
            ]
            missing = [
                f for f, _ in OBJECTIVE_DIRECTIONS if getattr(cand, f) is None
            ]
            note = (
                f"{label} across {len(available)} evaluated objectives "
                f"({', '.join(available)}); missing={len(missing)}."
            )
            assignments[cand.structure_hash] = (front_num, label, note)

        remaining = next_remaining
        front_num += 1

    return assignments
