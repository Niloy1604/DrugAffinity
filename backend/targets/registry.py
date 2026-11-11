"""
Biological Target Registry for DrugAffinity.

Manages target configurations and metadata in a target-agnostic manner,
pre-seeded with human EGFR (UniProt P00533, ChEMBL CHEMBL203).
"""

from typing import Dict, List, Optional
from backend.targets.models import Target


class TargetNotFoundError(KeyError):
    """Raised when a requested biological target ID does not exist in the registry."""
    pass


class DuplicateTargetError(ValueError):
    """Raised when attempting to register a target ID that is already registered."""
    pass


class TargetRegistry:
    """
    Extensible in-memory registry for biological targets.

    Allows adding, querying, and managing protein targets without
    hardcoding any single target into the scientific pipeline.
    """

    def __init__(self, load_defaults: bool = True) -> None:
        """
        Initialize the registry.

        Args:
            load_defaults: If True, automatically registers human EGFR as the baseline target.
        """
        self._targets: Dict[str, Target] = {}

        if load_defaults:
            self._register_default_targets()

    def _register_default_targets(self) -> None:
        """Register default benchmark targets (initially human EGFR)."""
        egfr = Target(
            target_id="egfr",
            name="Epidermal Growth Factor Receptor",
            organism="Homo sapiens",
            uniprot_id="P00533",
            chembl_id="CHEMBL203",
            gene_symbol="EGFR",
            description=(
                "Receptor tyrosine kinase involved in cell growth, survival, and differentiation. "
                "Primary benchmark target for kinase inhibitor screening."
            ),
            is_active=True,
        )
        self.register_target(egfr)

    def register_target(self, target: Target) -> Target:
        """
        Register a new biological target.

        Args:
            target: Validated Target Pydantic model.

        Returns:
            Target: The registered target instance.

        Raises:
            DuplicateTargetError: If target_id already exists.
        """
        tid = target.target_id.lower()
        if tid in self._targets:
            raise DuplicateTargetError(
                f"Target with ID '{tid}' is already registered. "
                f"Existing target: '{self._targets[tid].name}'."
            )
        self._targets[tid] = target
        return target

    def get_target(self, target_id: str) -> Target:
        """
        Retrieve a registered target by identifier.

        Args:
            target_id: Target ID (case-insensitive, e.g. 'egfr', 'EGFR').

        Returns:
            Target: Target metadata model.

        Raises:
            TargetNotFoundError: If target_id is not registered.
        """
        tid = target_id.strip().lower()
        if tid not in self._targets:
            available = ", ".join(sorted(self._targets.keys())) or "none"
            raise TargetNotFoundError(
                f"Target '{target_id}' not found. Available targets: [{available}]."
            )
        return self._targets[tid]

    def target_exists(self, target_id: str) -> bool:
        """Check whether a target ID is registered."""
        return target_id.strip().lower() in self._targets

    def list_targets(self, active_only: bool = True) -> List[Target]:
        """
        List all registered targets.

        Args:
            active_only: If True, returns only targets where is_active is True.

        Returns:
            List[Target]: List of target definitions sorted by target_id.
        """
        targets = [
            t for t in self._targets.values()
            if not active_only or t.is_active
        ]
        return sorted(targets, key=lambda t: t.target_id)

    def unregister_target(self, target_id: str) -> bool:
        """
        Remove a target from the registry (useful for testing or deprecation).

        Args:
            target_id: Target ID to remove.

        Returns:
            bool: True if target was removed, False if it was not found.
        """
        tid = target_id.strip().lower()
        if tid in self._targets:
            del self._targets[tid]
            return True
        return False

    def clear(self) -> None:
        """Remove all targets from the registry (primarily for test isolation)."""
        self._targets.clear()


# Global default registry instance
_default_registry = TargetRegistry(load_defaults=True)


def get_default_target_registry() -> TargetRegistry:
    """Return the application-wide default TargetRegistry instance."""
    return _default_registry
