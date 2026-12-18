"""Layer 1 — Modular Docking Package & Legacy Compatibility Exports."""

from backend.physics.docking.adapters import (
    DockingEngineAdapter,
    GninaAdapter,
    SminaAdapter,
    VinaAdapter,
)
from backend.physics.docking.legacy import (
    DockingResult,
    GaMDJobSubmission,
    PhysicsActiveLearningRecord,
    PhysicsDockingService,
)
from backend.physics.docking.runner import (
    MultiTargetDockingProvenance,
    TargetAgnosticDockingRunner,
)

__all__ = [
    "DockingEngineAdapter",
    "VinaAdapter",
    "GninaAdapter",
    "SminaAdapter",
    "TargetAgnosticDockingRunner",
    "MultiTargetDockingProvenance",
    "DockingResult",
    "GaMDJobSubmission",
    "PhysicsActiveLearningRecord",
    "PhysicsDockingService",
]
