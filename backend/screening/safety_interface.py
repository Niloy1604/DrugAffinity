"""Future-compatible toxicity, ADMET, and preclinical suitability hooks for Plan 6.2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

from backend.screening.models import AdmetStatus, SuitabilityStatus, ToxicityGateStatus


@dataclass(frozen=True)
class SafetyGateOutcome:
    """Structured outcome returned by a SafetyGateProtocol implementation."""

    toxicity_gate_status: ToxicityGateStatus = "NOT_EVALUATED"
    admet_status: AdmetStatus = "NOT_EVALUATED"
    preclinical_suitability_status: SuitabilityStatus = "NOT_ESTIMABLE"
    preclinical_suitability_probability: Optional[float] = None
    safety_gate_notes: Optional[str] = None


@runtime_checkable
class SafetyGateProtocol(Protocol):
    """Protocol for Plan 6.3+ toxicity/ADMET safety gates without modifying Plan 6.2."""

    def evaluate(
        self,
        *,
        structure_hash: str,
        standardized_smiles: str,
        predicted_pic50: Optional[float],
    ) -> SafetyGateOutcome:
        """Evaluate external toxicity/ADMET evidence and suitability for a structure."""
        ...


class DefaultUnscreenedSafetyGate:
    """Plan 6.2 default safety gate: explicitly marks toxicity/ADME as unscreened."""

    def evaluate(
        self,
        *,
        structure_hash: str,
        standardized_smiles: str,
        predicted_pic50: Optional[float],
    ) -> SafetyGateOutcome:
        """Return honest unscreened defaults without fabricating safety or suitability."""
        return SafetyGateOutcome(
            toxicity_gate_status="NOT_EVALUATED",
            admet_status="NOT_EVALUATED",
            preclinical_suitability_status="NOT_ESTIMABLE",
            preclinical_suitability_probability=None,
            safety_gate_notes=(
                "Provisional biological activity & AD screening only; "
                "external toxicity/ADMET safety gate not yet attached."
            ),
        )
