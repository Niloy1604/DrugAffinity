"""Pydantic Schemas for Phase 1 Generative Molecular Design API."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class DesignGenerateRequest(BaseModel):
    """Strict request schema for POST /api/design/generate."""

    model_config = ConfigDict(extra="forbid")

    target_name: str = Field(default="egfr", min_length=1, max_length=64)
    n_candidates: int = Field(default=10, ge=1, le=200)
    mode: Literal["auto", "neural_gru", "rdkit_evolutionary"] = "auto"
    seed_smiles: Optional[List[str]] = Field(default=None, max_length=50)
    scaffold_smiles: Optional[str] = Field(default=None, max_length=2000)
    novel_only: bool = True
    temperature: float = Field(default=0.9, ge=0.2, le=2.0)
    seed: int = Field(default=42, ge=0)


class DesignStatusResponse(BaseModel):
    """Accelerator & generative model availability status."""

    accelerator_backend: str
    world_size: int
    neural_model_available: bool
    rdkit_evolutionary_available: bool = True
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
