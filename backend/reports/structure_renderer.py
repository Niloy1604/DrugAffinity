"""RDKit Individual SVG/PNG & Paginated 2D Structure Gallery Renderer (Plan 6.5 v2.1.2)."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from backend.cheminformatics.models import DepictionFormat, MolecularDrawingConfig
from backend.cheminformatics.visualization import MolecularVisualizationService
from backend.reports.models import (
    GalleryPageArtifact,
    GalleryTileRecord,
    IndividualStructureArtifact,
)

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def safe_structure_stem(candidate_index: int, structure_hash: str, used_stems: set[str]) -> str:
    """
    Build a deterministic, filesystem-safe, hash-based filename stem.
    Never uses raw unsanitized compound IDs in filesystem paths.
    """
    clean_hash = _SAFE_TOKEN_RE.sub("", structure_hash or "")[:12] or "unknownhash"
    base = f"{candidate_index:04d}_{clean_hash}"
    stem = base
    suffix = 1
    while stem in used_stems:
        stem = f"{base}_{suffix}"
        suffix += 1
    used_stems.add(stem)
    return stem


def clean_obsolete_gallery_files(output_dir: Path) -> None:
    """Remove obsolete generated gallery pages and structure images without touching unrelated files."""
    structures_dir = output_dir / "structures"
    if structures_dir.exists():
        for ext in ("*.svg", "*.png"):
            for p in structures_dir.glob(ext):
                p.unlink(missing_ok=True)
    for p in output_dir.glob("gallery_page_*.png"):
        p.unlink(missing_ok=True)


class PaginatedStructureGalleryRenderer:
    """
    Renders per-molecule SVG & PNG depictions via MolecularVisualizationService
    and compiles paginated 2D gallery PNG sheets.
    """

    def __init__(self, viz_service: Optional[MolecularVisualizationService] = None) -> None:
        self._viz = viz_service or MolecularVisualizationService()
        self._draw_cfg = MolecularDrawingConfig(
            format=DepictionFormat.BOTH,
            width=360,
            height=260,
            show_stereochemistry=True,
            add_chiral_annotations=True,
        )

    def render_all(
        self,
        tiles: List[GalleryTileRecord],
        output_dir: Path,
        *,
        cols: int = 4,
        rows: int = 5,
        dpi: int = 200,
        export_individual: bool = True,
        export_gallery: bool = True,
    ) -> Tuple[List[IndividualStructureArtifact], List[GalleryPageArtifact], Dict[int, bytes]]:
        """
        Render individual SVG/PNG files and paginated gallery PNG pages.
        Returns (individual_artifacts, gallery_pages, png_bytes_by_candidate_index).
        """
        clean_obsolete_gallery_files(output_dir)
        structures_dir = output_dir / "structures"
        if export_individual:
            structures_dir.mkdir(parents=True, exist_ok=True)

        individual_artifacts: List[IndividualStructureArtifact] = []
        png_bytes_map: Dict[int, bytes] = {}
        used_stems: set[str] = set()

        for tile in tiles:
            dep = self._viz.depict_molecule(
                tile.standardized_smiles,
                compound_name=tile.compound_id,
                structure_hash=tile.structure_hash,
                config=self._draw_cfg,
                raise_on_error=False,
                clean=False,
            )

            if dep.status != "SUCCESS" or not dep.png_base64 or not dep.svg_content:
                tile.depiction_status = "ERROR"
                tile.error_message = dep.error_message or "RDKit 2D depiction failed."
                individual_artifacts.append(
                    IndividualStructureArtifact(
                        candidate_index=tile.candidate_index,
                        compound_id=tile.compound_id,
                        structure_hash=tile.structure_hash,
                        depiction_status="ERROR",
                        error_message=tile.error_message,
                    )
                )
                continue

            png_bytes = base64.b64decode(dep.png_base64)
            svg_bytes = dep.svg_content.encode("utf-8")
            png_bytes_map[tile.candidate_index] = png_bytes

            with Image.open(io.BytesIO(png_bytes)) as im:
                w_px, h_px = im.size

            svg_path_str: Optional[str] = None
            svg_sha: Optional[str] = None
            png_path_str: Optional[str] = None
            png_sha: Optional[str] = None

            if export_individual:
                stem = safe_structure_stem(tile.candidate_index, tile.structure_hash, used_stems)
                svg_file = structures_dir / f"{stem}.svg"
                png_file = structures_dir / f"{stem}.png"
                svg_file.write_bytes(svg_bytes)
                png_file.write_bytes(png_bytes)
                svg_path_str = str(svg_file)
                png_path_str = str(png_file)
                svg_sha = hashlib.sha256(svg_bytes).hexdigest().lower()
                png_sha = hashlib.sha256(png_bytes).hexdigest().lower()

            individual_artifacts.append(
                IndividualStructureArtifact(
                    candidate_index=tile.candidate_index,
                    compound_id=tile.compound_id,
                    structure_hash=tile.structure_hash,
                    depiction_status="SUCCESS",
                    svg_path=svg_path_str,
                    svg_sha256=svg_sha,
                    png_path=png_path_str,
                    png_sha256=png_sha,
                    width_px=w_px,
                    height_px=h_px,
                )
            )

        gallery_pages: List[GalleryPageArtifact] = []
        if export_gallery:
            per_page = cols * rows
            total_pages = max(1, math.ceil(len(tiles) / per_page)) if tiles else 1
            output_dir.mkdir(parents=True, exist_ok=True)

            for page_idx in range(total_pages):
                chunk = tiles[page_idx * per_page : (page_idx + 1) * per_page]
                page_path = output_dir / f"gallery_page_{page_idx + 1:03d}.png"
                fig, axes = plt.subplots(rows, cols, figsize=(11.0, 13.5), constrained_layout=True)
                axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

                failed_cnt = 0
                for slot_idx, ax in enumerate(axes_flat):
                    if slot_idx >= len(chunk):
                        ax.set_axis_off()
                        continue

                    tile = chunk[slot_idx]
                    cid = tile.compound_id or tile.structure_hash[:10]
                    rank_str = f"#{tile.provisional_rank}" if tile.provisional_rank is not None else f"Idx {tile.candidate_index}"
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_edgecolor("#CCCCCC")
                        sp.set_linewidth(0.8)

                    if tile.candidate_index in png_bytes_map:
                        with Image.open(io.BytesIO(png_bytes_map[tile.candidate_index])) as im:
                            ax.imshow(im)
                    else:
                        failed_cnt += 1
                        ax.text(
                            0.5,
                            0.5,
                            f"[INVALID / UNSUPPORTED]\n{(tile.error_message or 'Render error')[:48]}",
                            ha="center",
                            va="center",
                            fontsize=7.2,
                            color="#B00020",
                            transform=ax.transAxes,
                        )

                    p_str = f"{tile.predicted_pIC50:.2f}" if tile.predicted_pIC50 is not None else "N/A"
                    ic50_str = f"{tile.estimated_ic50_nM:.1f} nM" if tile.estimated_ic50_nM is not None else "N/A"
                    tan_str = f"{tile.tanimoto_similarity_to_reference:.2f}" if tile.tanimoto_similarity_to_reference is not None else "UNAVAIL"
                    ax.set_title(f"{rank_str} {cid[:18]}", fontsize=8.0, fontweight="bold", pad=3)
                    ax.set_xlabel(
                        f"pIC50={p_str} ({ic50_str}) | Tan={tan_str}\n"
                        f"AD={tile.ad_status or 'N/A'} | {tile.prediction_context or 'N/A'}",
                        fontsize=6.6,
                        labelpad=3,
                    )

                fig.suptitle(
                    f"EGFR 2D Structure Gallery — Page {page_idx + 1}/{total_pages} "
                    f"(Tiles={len(chunk)} | Suitability=NOT_ESTIMABLE)",
                    fontsize=11.0,
                    fontweight="bold",
                )
                fig.supxlabel(
                    "DrugAffinity Plan 6.5 (v2.1.2) | RDKit 2D Depictions | Missing evidence != safety | preclinical_suitability_status = NOT_ESTIMABLE",
                    fontsize=7.2,
                    color="#444444",
                    style="italic",
                )
                fig.savefig(page_path, dpi=dpi, bbox_inches="tight", pad_inches=0.16)
                plt.close(fig)

                sha = hashlib.sha256(page_path.read_bytes()).hexdigest().lower()
                with Image.open(page_path) as pg_im:
                    pw, ph = pg_im.size

                gallery_pages.append(
                    GalleryPageArtifact(
                        page_index=page_idx + 1,
                        file_path=str(page_path),
                        sha256=sha,
                        width_px=pw,
                        height_px=ph,
                        tile_count=len(chunk),
                        failed_depiction_count=failed_cnt,
                    )
                )

        return individual_artifacts, gallery_pages, png_bytes_map
