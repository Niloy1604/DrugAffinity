"""
Target Resolver for Phase 6 Screening (Plan 6.2 v2.2.2).

Resolves supported biological target aliases via the existing TargetRegistry and
fails closed with UnsupportedTargetError for any unsupported target.
"""

from typing import Optional

from backend.ml.inference import UnsupportedTargetError
from backend.screening.models import ResolvedTargetMetadata
from backend.targets.registry import TargetRegistry

EGFR_ALIASES = {"egfr", "chembl203", "p00533"}


class TargetResolver:
    """Resolve user target strings to verified DrugAffinity targets."""

    def __init__(self, registry: Optional[TargetRegistry] = None) -> None:
        self._registry = registry or TargetRegistry()

    def resolve(
        self,
        target_name: str,
        model_artifact_sha256: str,
        manifest_sha256: str,
    ) -> ResolvedTargetMetadata:
        clean = (target_name or "").strip().lower()
        if clean not in EGFR_ALIASES:
            raise UnsupportedTargetError(
                f"Unsupported target '{target_name}'. Currently only human EGFR (CHEMBL203) is supported."
            )

        target = self._registry.get_target("egfr")
        if target is None:
            raise UnsupportedTargetError("Target 'egfr' is not registered in TargetRegistry.")

        return ResolvedTargetMetadata(
            target_id=target.target_id,
            target_name=target.name,
            gene_symbol=target.gene_symbol,
            chembl_id=target.chembl_id,
            uniprot_id=target.uniprot_id,
            organism=target.organism,
            dataset_name="TeachOpenCADD T001 EGFR (data/raw/egfr/EGFR_compounds.csv)",
            model_artifact_sha256=model_artifact_sha256,
            manifest_sha256=manifest_sha256,
        )
