"""Headless Matplotlib Styling, Palettes & Export Utilities (Plan 6.4 v2.1.3)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Enforce headless non-GUI backend before pyplot import

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from PIL import Image

# Okabe-Ito colorblind-safe palette
PALETTE: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#1A1A1A",
    "gray": "#8C8C8C",
    "light_gray": "#E5E5E5",
}

AD_COLORS: Dict[str, str] = {
    "IN_DOMAIN": PALETTE["green"],
    "BORDERLINE": PALETTE["orange"],
    "OUT_OF_DOMAIN": PALETTE["vermillion"],
}

CONTEXT_COLORS: Dict[str, str] = {
    "PROSPECTIVE_UNSEEN": PALETTE["blue"],
    "HELD_OUT_RETROSPECTIVE": PALETTE["green"],
    "IN_SAMPLE": PALETTE["orange"],
    "EXCLUDED_RETROSPECTIVE": PALETTE["gray"],
}

STATUS_COLORS: Dict[str, str] = {
    "EXPERIMENTAL_MATCH": PALETTE["blue"],
    "PREDICTED_IN_DOMAIN": PALETTE["green"],
    "INFORMATIONAL_REVIEW_ONLY": PALETTE["sky"],
    "BORDERLINE": PALETTE["orange"],
    "OUT_OF_DOMAIN": PALETTE["vermillion"],
    "EXPERIMENTAL_LOOKUP_ONLY": PALETTE["purple"],
    "NOT_EVALUATED": PALETTE["light_gray"],
}

MANDATORY_SUITABILITY_FOOTER = (
    "DrugAffinity Plan 6.4 (v2.1.3) | Read-Only Scientific Dashboard | "
    "preclinical_suitability_status = NOT_ESTIMABLE | Missing evidence != safety"
)


def configure_matplotlib_defaults() -> None:
    """Apply consistent publication-grade Matplotlib rcParams."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "figure.titlesize": 12,
        }
    )


def add_scientific_footer(fig: Figure, extra: Optional[str] = None) -> None:
    """Attach mandatory scientific limitation and suitability footer via supxlabel."""
    text = MANDATORY_SUITABILITY_FOOTER if not extra else f"{MANDATORY_SUITABILITY_FOOTER} | {extra}"
    fig.supxlabel(
        text,
        fontsize=7.2,
        color="#444444",
        style="italic",
    )


def save_figure(
    fig: Figure,
    output_path: Path,
    *,
    dpi: int = 300,
    export_svg: bool = False,
) -> Tuple[int, int, str, Optional[str]]:
    """Save figure deterministically, compute SHA-256 and pixel dimensions, and close."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)

    svg_path_str: Optional[str] = None
    if export_svg:
        svg_path = output_path.with_suffix(".svg")
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.18)
        svg_path_str = str(svg_path)

    plt.close(fig)

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest().lower()
    with Image.open(output_path) as img:
        width_px, height_px = img.size

    return width_px, height_px, sha256, svg_path_str
