"""
2D Molecular Structure Depiction Rendering Engine.

Provides modular, scientifically accurate 2D depictions of chemical structures using
RDKit's rdMolDraw2D drawing engine.

Key capabilities:
- Scalable Vector Graphics (SVG) and PNG (Cairo / Base64) output formats.
- Chemical validation and standardized representation via MolecularCleaner.
- Strict input molecule immutability (defensive copying prevents conformer/atom mutation).
- High-fidelity stereochemical rendering (wedge/dash bonds and (R)/(S)/(E)/(Z) chiral annotations).
- Preservation of defined stereochemistry without synthetic wedge invention for unspecified centers.
- Accurate depiction of aromatic systems, formal charges, isotopes, and disconnected fragments.
- Seamless integration with Tanimoto similarity screening results (RankedStructureResult).
- High-throughput batch rendering with granular error trapping and execution timing.
"""

import base64
import hashlib
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from backend.cheminformatics.models import (
    DepictionFormat,
    MolecularDepiction,
    MolecularDepictionBatch,
    MolecularDrawingConfig,
    MolecularVisualizationError,
    RankedStructureResult,
    SimilarityScreeningResponse,
)
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus

logger = logging.getLogger(__name__)


def _parse_color(color_str: str) -> Tuple[float, float, float, float]:
    """
    Parse a color representation (hex string or named color)
    into an RGBA tuple with float values normalized to [0.0, 1.0].

    Args:
        color_str: Hex color string (e.g. '#FFFFFF', '#F8F9FA') or named color ('white', 'black').

    Returns:
        Tuple[float, float, float, float]: (R, G, B, A) values in [0.0, 1.0].

    Raises:
        MolecularVisualizationError: If color string is malformed or unsupported.
    """
    clean_color = color_str.strip().lower()

    if clean_color.startswith("#"):
        hex_val = clean_color.lstrip("#")
        try:
            if len(hex_val) == 6:
                r = int(hex_val[0:2], 16) / 255.0
                g = int(hex_val[2:4], 16) / 255.0
                b = int(hex_val[4:6], 16) / 255.0
                return (r, g, b, 1.0)
            elif len(hex_val) == 8:
                r = int(hex_val[0:2], 16) / 255.0
                g = int(hex_val[2:4], 16) / 255.0
                b = int(hex_val[4:6], 16) / 255.0
                a = int(hex_val[6:8], 16) / 255.0
                return (r, g, b, a)
            elif len(hex_val) == 3:
                r = int(hex_val[0] * 2, 16) / 255.0
                g = int(hex_val[1] * 2, 16) / 255.0
                b = int(hex_val[2] * 2, 16) / 255.0
                return (r, g, b, 1.0)
        except ValueError as err:
            raise MolecularVisualizationError(
                f"Invalid hexadecimal color value: '{color_str}'"
            ) from err

    elif clean_color == "white":
        return (1.0, 1.0, 1.0, 1.0)
    elif clean_color == "black":
        return (0.0, 0.0, 0.0, 1.0)
    elif clean_color == "transparent":
        return (0.0, 0.0, 0.0, 0.0)

    raise MolecularVisualizationError(
        f"Unsupported background color format: '{color_str}'. "
        "Supported formats include 6-character hex ('#FFFFFF') or named colors ('white', 'black')."
    )


def _apply_drawer_options(
    drawer: rdMolDraw2D.MolDraw2D,
    config: MolecularDrawingConfig,
) -> None:
    """
    Apply configured styling, stereochemistry, and annotation options
    to an RDKit MolDraw2D drawer instance.

    Args:
        drawer: RDKit MolDraw2D instance (SVG or Cairo).
        config: Molecular drawing configuration model.
    """
    opts = drawer.drawOptions()

    opts.bondLineWidth = float(config.bond_line_width)
    opts.addStereoAnnotation = bool(config.add_chiral_annotations and config.show_stereochemistry)
    opts.addAtomIndices = bool(config.atom_indices)

    if config.font_size is not None and config.font_size > 0:
        opts.fixedFontSize = int(config.font_size)

    if config.transparent_background:
        opts.clearBackground = False
    else:
        opts.clearBackground = True
        if config.background_color:
            rgba = _parse_color(config.background_color)
            opts.setBackgroundColour(rgba)


class MolecularVisualizationService:
    """
    Service for rendering 2D molecular structure depictions in SVG and PNG formats.
    """

    def __init__(
        self,
        cleaner: Optional[MolecularCleaner] = None,
        default_config: Optional[MolecularDrawingConfig] = None,
    ) -> None:
        """
        Initialize the MolecularVisualizationService.

        Args:
            cleaner: Molecular cleaning and standardization processor.
            default_config: Baseline drawing configuration applied when not overridden.
        """
        self.cleaner = cleaner or MolecularCleaner()
        self.default_config = default_config or MolecularDrawingConfig()

    def depict_molecule(
        self,
        smiles_or_mol: Union[str, Chem.Mol],
        compound_name: Optional[str] = None,
        structure_hash: Optional[str] = None,
        config: Optional[MolecularDrawingConfig] = None,
        raise_on_error: bool = True,
        clean: bool = True,
        rank: Optional[int] = None,
        similarity_score: Optional[float] = None,
        is_exact_match: Optional[bool] = None,
    ) -> MolecularDepiction:
        """
        Generate a 2D depiction of an individual chemical structure.

        Args:
            smiles_or_mol: Chemical structure as a SMILES string or RDKit Chem.Mol object.
            compound_name: Optional compound identifier or legend label.
            structure_hash: Optional precomputed structure SHA-256 hash.
            config: Optional custom drawing configuration.
            raise_on_error: If True, raises MolecularVisualizationError on failures;
                if False, returns a MolecularDepiction with status='ERROR'.
            clean: If True and input is a SMILES string, runs standardization via MolecularCleaner.
            rank: Optional 1-based ranking index (e.g. from similarity screening).
            similarity_score: Optional Tanimoto similarity score relative to a reference.
            is_exact_match: Optional flag indicating identical chemical structure match.

        Returns:
            MolecularDepiction: Rendered 2D structure depiction containing SVG and/or PNG base64.

        Raises:
            MolecularVisualizationError: If input is invalid, empty, or rendering fails (and raise_on_error is True).
        """
        active_config = config or self.default_config

        # 1. Chemical Input Validation and Resolution
        mol: Optional[Chem.Mol] = None
        raw_smiles = ""
        std_smiles: Optional[str] = None
        computed_hash: Optional[str] = structure_hash

        try:
            if smiles_or_mol is None:
                raise MolecularVisualizationError(
                    "Molecular structure SMILES string is empty or missing. A valid chemical structure string is required."
                )

            elif isinstance(smiles_or_mol, str):
                if pd.isna(smiles_or_mol):
                    raw_smiles = ""
                else:
                    raw_smiles = str(smiles_or_mol).strip()
                    if raw_smiles.lower() in ("nan", "none", "null"):
                        raw_smiles = ""

                if not raw_smiles:
                    raise MolecularVisualizationError(
                        "Molecular structure SMILES string is empty or missing. A valid chemical structure string is required."
                    )

                if clean:
                    cleaned = self.cleaner.clean_smiles(raw_smiles)
                    if cleaned.status not in (
                        StandardizationStatus.SUCCESS,
                        StandardizationStatus.SUCCESS_WITH_CHANGES,
                    ):
                        raise MolecularVisualizationError(
                            f"Molecular structure parsing/standardization failed: {cleaned.error_message} "
                            f"(status: {cleaned.status.value})"
                        )
                    std_smiles = cleaned.canonical_smiles
                    computed_hash = computed_hash or cleaned.structure_hash
                    mol = Chem.MolFromSmiles(std_smiles)
                    if mol is None:
                        raise MolecularVisualizationError(
                            f"RDKit failed to parse standardized SMILES: '{std_smiles}'"
                        )
                else:
                    mol = Chem.MolFromSmiles(raw_smiles)
                    if mol is None:
                        raise MolecularVisualizationError(
                            f"Invalid chemical structure: RDKit failed to parse input SMILES: '{raw_smiles}'"
                        )
                    std_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
                    computed_hash = computed_hash or hashlib.sha256(std_smiles.encode("utf-8")).hexdigest()

            elif isinstance(smiles_or_mol, Chem.Mol):
                # Enforce input immutability: deep copy input mol
                mol = Chem.Mol(smiles_or_mol)
                std_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
                raw_smiles = std_smiles
                computed_hash = computed_hash or hashlib.sha256(std_smiles.encode("utf-8")).hexdigest()

            else:
                raise TypeError(
                    f"Expected str or rdkit.Chem.Mol, got {type(smiles_or_mol).__name__}"
                )

        except Exception as err:
            if raise_on_error:
                if isinstance(err, (MolecularVisualizationError, TypeError)):
                    raise
                raise MolecularVisualizationError(f"Depiction preparation failed: {err}") from err

            return MolecularDepiction(
                structure_hash=computed_hash,
                input_smiles=raw_smiles,
                standardized_smiles=std_smiles,
                compound_name=compound_name,
                format=active_config.format,
                svg_content=None,
                png_base64=None,
                width=active_config.width,
                height=active_config.height,
                status="ERROR",
                error_message=str(err),
                rank=rank,
                similarity_score=similarity_score,
                is_exact_match=is_exact_match,
            )

        # 2. Defensive Copy for Rendering (guarantees caller mol is never modified)
        mol_render = Chem.Mol(mol)

        # 3. 2D Coordinate Preparation & Stereochemistry Handling
        try:
            mol_prep = rdMolDraw2D.PrepareMolForDrawing(
                mol_render,
                kekulize=True,
                addChiralHs=active_config.show_stereochemistry,
                wedgeBonds=active_config.show_stereochemistry,
            )
        except Exception as err:
            if raise_on_error:
                raise MolecularVisualizationError(
                    f"RDKit coordinate calculation / drawing preparation failed: {err}"
                ) from err

            return MolecularDepiction(
                structure_hash=computed_hash,
                input_smiles=raw_smiles,
                standardized_smiles=std_smiles,
                compound_name=compound_name,
                format=active_config.format,
                svg_content=None,
                png_base64=None,
                width=active_config.width,
                height=active_config.height,
                status="ERROR",
                error_message=f"RDKit preparation failed: {err}",
                rank=rank,
                similarity_score=similarity_score,
                is_exact_match=is_exact_match,
            )

        # Determine legend label (legend in config takes precedence, then compound_name)
        legend_text = active_config.legend or compound_name or ""

        svg_content: Optional[str] = None
        png_base64: Optional[str] = None

        # 4. Render Formats
        try:
            # SVG Rendering
            if active_config.format in (DepictionFormat.SVG, DepictionFormat.BOTH):
                drawer_svg = rdMolDraw2D.MolDraw2DSVG(active_config.width, active_config.height)
                _apply_drawer_options(drawer_svg, active_config)
                drawer_svg.DrawMolecule(mol_prep, legend=legend_text)
                drawer_svg.FinishDrawing()
                svg_content = drawer_svg.GetDrawingText()

            # PNG Rendering (via Cairo)
            if active_config.format in (DepictionFormat.PNG, DepictionFormat.BOTH):
                drawer_png = rdMolDraw2D.MolDraw2DCairo(active_config.width, active_config.height)
                _apply_drawer_options(drawer_png, active_config)
                drawer_png.DrawMolecule(mol_prep, legend=legend_text)
                drawer_png.FinishDrawing()
                png_bytes = drawer_png.GetDrawingText()
                png_base64 = base64.b64encode(png_bytes).decode("ascii")

        except Exception as err:
            if raise_on_error:
                raise MolecularVisualizationError(f"Rendering engine failed: {err}") from err

            return MolecularDepiction(
                structure_hash=computed_hash,
                input_smiles=raw_smiles,
                standardized_smiles=std_smiles,
                compound_name=compound_name,
                format=active_config.format,
                svg_content=None,
                png_base64=None,
                width=active_config.width,
                height=active_config.height,
                status="ERROR",
                error_message=f"Rendering failure: {err}",
                rank=rank,
                similarity_score=similarity_score,
                is_exact_match=is_exact_match,
            )

        return MolecularDepiction(
            structure_hash=computed_hash,
            input_smiles=raw_smiles,
            standardized_smiles=std_smiles,
            compound_name=compound_name,
            format=active_config.format,
            svg_content=svg_content,
            png_base64=png_base64,
            width=active_config.width,
            height=active_config.height,
            status="SUCCESS",
            error_message=None,
            rank=rank,
            similarity_score=similarity_score,
            is_exact_match=is_exact_match,
        )

    def depict_molecules(
        self,
        items: List[Union[str, Tuple[str, Optional[str]]]],
        config: Optional[MolecularDrawingConfig] = None,
        clean: bool = True,
    ) -> MolecularDepictionBatch:
        """
        Render a batch of molecular structures preserving order and tracking performance.

        Args:
            items: List of SMILES strings or tuples of (smiles, optional_compound_name).
            config: Optional custom drawing configuration.
            clean: Whether to apply standardization via MolecularCleaner.

        Returns:
            MolecularDepictionBatch: Comprehensive batch depiction result.
        """
        start_time = time.perf_counter()
        active_config = config or self.default_config
        depictions: List[MolecularDepiction] = []
        total_rendered = 0
        total_failed = 0

        for item in items:
            if isinstance(item, tuple):
                smiles = item[0]
                name = item[1] if len(item) > 1 else None
            else:
                smiles = item
                name = None

            depiction = self.depict_molecule(
                smiles_or_mol=smiles,
                compound_name=name,
                config=active_config,
                raise_on_error=False,
                clean=clean,
            )

            depictions.append(depiction)
            if depiction.status == "SUCCESS":
                total_rendered += 1
            else:
                total_failed += 1

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

        return MolecularDepictionBatch(
            total_requested=len(items),
            total_rendered=total_rendered,
            total_failed=total_failed,
            depictions=depictions,
            execution_time_ms=elapsed_ms,
        )

    def depict_ranked_results(
        self,
        results: List[RankedStructureResult],
        config: Optional[MolecularDrawingConfig] = None,
    ) -> MolecularDepictionBatch:
        """
        Render 2D depictions for a ranked list of Tanimoto similarity candidates.

        Preserves ranking positions, similarity scores, exact match indicators, and
        associated ChEMBL identifiers.

        Args:
            results: List of RankedStructureResult models from similarity screening.
            config: Optional custom drawing configuration.

        Returns:
            MolecularDepictionBatch: Batch depiction populated with similarity metrics.
        """
        start_time = time.perf_counter()
        active_config = config or self.default_config
        depictions: List[MolecularDepiction] = []
        total_rendered = 0
        total_failed = 0

        for res in results:
            # Determine compound label from associated ChEMBL IDs or default
            name = res.associated_chembl_ids[0] if res.associated_chembl_ids else res.structure_hash[:12]

            # Structures in RankedStructureResult are already standardized canonical isomeric SMILES
            depiction = self.depict_molecule(
                smiles_or_mol=res.standardized_smiles,
                compound_name=name,
                structure_hash=res.structure_hash,
                config=active_config,
                raise_on_error=False,
                clean=False,  # Already clean and standardized
                rank=res.rank,
                similarity_score=res.similarity_score,
                is_exact_match=res.is_exact_match,
            )

            depictions.append(depiction)
            if depiction.status == "SUCCESS":
                total_rendered += 1
            else:
                total_failed += 1

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

        return MolecularDepictionBatch(
            total_requested=len(results),
            total_rendered=total_rendered,
            total_failed=total_failed,
            depictions=depictions,
            execution_time_ms=elapsed_ms,
        )

    def depict_similarity_response(
        self,
        response: SimilarityScreeningResponse,
        config: Optional[MolecularDrawingConfig] = None,
    ) -> MolecularDepictionBatch:
        """
        Convenience helper to render all ranked candidates from a SimilarityScreeningResponse.

        Args:
            response: SimilarityScreeningResponse model.
            config: Optional custom drawing configuration.

        Returns:
            MolecularDepictionBatch: Batch depiction of the screened results.
        """
        return self.depict_ranked_results(response.results, config=config)
