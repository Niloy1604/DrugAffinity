"""
Target management package for DrugAffinity.
"""

from backend.targets.models import Target
from backend.targets.registry import (
    DuplicateTargetError,
    TargetNotFoundError,
    TargetRegistry,
    get_default_target_registry,
)

__all__ = [
    "Target",
    "TargetRegistry",
    "TargetNotFoundError",
    "DuplicateTargetError",
    "get_default_target_registry",
]
