"""
Pydantic schemas for biological targets in DrugAffinity.
"""

import re
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class Target(BaseModel):
    """
    Biological target model representing a protein receptor or enzyme.

    Standardizes identifiers across UniProt (sequence/structure) and
    ChEMBL (bioactivity database).
    """

    target_id: str = Field(
        ...,
        description="Unique URL-safe target identifier (e.g. 'egfr', 'braf')",
        min_length=2,
        max_length=32,
    )
    name: str = Field(
        ...,
        description="Full formal target name (e.g. 'Epidermal Growth Factor Receptor')",
        min_length=2,
        max_length=128,
    )
    organism: str = Field(
        default="Homo sapiens",
        description="Source organism (e.g. 'Homo sapiens')",
        min_length=2,
        max_length=64,
    )
    uniprot_id: str = Field(
        ...,
        description="UniProt accession number (e.g. 'P00533')",
    )
    chembl_id: str = Field(
        ...,
        description="ChEMBL Target ID (e.g. 'CHEMBL203')",
    )
    gene_symbol: Optional[str] = Field(
        default=None,
        description="Approved gene symbol (e.g. 'EGFR')",
        max_length=16,
    )
    description: Optional[str] = Field(
        default=None,
        description="Biological function and therapeutic relevance",
        max_length=512,
    )
    is_active: bool = Field(
        default=True,
        description="Whether target is enabled for active screening and prediction",
    )

    @field_validator("target_id")
    @classmethod
    def validate_target_id(cls, v: str) -> str:
        clean = v.strip().lower()
        if not re.match(r"^[a-z0-9_-]+$", clean):
            raise ValueError(
                f"target_id '{v}' is invalid. Must only contain lowercase letters, numbers, underscores, or hyphens."
            )
        return clean

    @field_validator("chembl_id")
    @classmethod
    def validate_chembl_id(cls, v: str) -> str:
        clean = v.strip().upper()
        if not re.match(r"^CHEMBL\d+$", clean):
            raise ValueError(
                f"chembl_id '{v}' is invalid. Must match pattern 'CHEMBL<digits>' (e.g. 'CHEMBL203')."
            )
        return clean

    @field_validator("uniprot_id")
    @classmethod
    def validate_uniprot_id(cls, v: str) -> str:
        clean = v.strip().upper()
        # Standard UniProt accession format
        if not re.match(r"^[A-Z0-9]{6,10}$", clean):
            raise ValueError(
                f"uniprot_id '{v}' is invalid. Must be a 6 to 10 alphanumeric character UniProt accession."
            )
        return clean

    @field_validator("name", "organism")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Field cannot be empty or whitespace only.")
        return clean
