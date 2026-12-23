from __future__ import annotations

from typing import Iterable

import numpy as np


INTERACTION_COLORS = {
    "HBAcceptor": "#16834B",
    "HBDonor": "#16834B",
    "Hydrophobic": "#B98218",
    "VdWContact": "#8296A8",
    "large_overlap": "#C62828",
    "warning": "#E87924",
}


def add_gma_legend(
    plotter,
    window_size,
    surface_mode="surface",
    show_chemical=True,
    show_sterics=True,
):
    width, height = window_size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid window size")

    entries = [
        ("Protein ribbons", "#628DAF"),
        ("Protein carbon", "#8197A8"),
        ("Ligand carbon", "#C89B3C"),
        ("Oxygen", "#D63D45"),
        ("Nitrogen", "#3268BA"),
    ]

    if surface_mode != "atomic":
        entries.append(
            ("Pocket envelope", "#A4C6DC")
        )

    if show_chemical:
        entries.extend([
            ("H-bond candidate", "#16834B"),
            ("Hydrophobic candidate", "#B98218"),
        ])

    if show_sterics:
        entries.extend([
            ("Large overlap", "#C62828"),
            ("Overlap warning", "#E87924"),
        ])

    legend_height = min(
        0.36,
        0.035 * len(entries)
    )

    actor = plotter.add_legend(
        entries,
        bcolor="white",
        border=False,
        size=(0.30, legend_height),
        loc="lower right",
        face="rectangle",
        name="gma_legend",
    )

    return {
        "entries": len(entries),
        "position": "lower right",
        "width_fraction": 0.30,
        "height_fraction": legend_height,
    }


def add_gma_header(
    plotter,
    identifier,
    window_size,
    subtitle="Geometric Molecular Architecture",
):
    width, height = window_size

    scale = width / 1600.0

    plotter.add_text(
        f"{identifier} | MolArch GMA V3",
        position="upper_left",
        font_size=max(12, round(16 * scale)),
        color="#253746",
        name="gma_title",
    )

    plotter.add_text(
        subtitle,
        position=(
            int(width * 0.015),
            int(height * 0.91),
        ),
        font_size=max(10, round(11 * scale)),
        color="#526777",
        name="gma_subtitle",
    )


def add_scientific_footer(
    plotter,
    window_size,
):
    width, height = window_size

    scale = width / 1600.0

    plotter.add_text(
        "Docked pose | Computational candidates\n"
        "Protonation and topology require validation",
        position=(
            int(width * 0.015),
            int(height * 0.015),
        ),
        font_size=max(8, round(9 * scale)),
        color="#526777",
        name="gma_footer",
    )


def validate_label_coordinates(
    points: Iterable,
):
    xyz = np.asarray(
        list(points),
        dtype=float
    )

    if xyz.size == 0:
        return np.empty((0, 3))

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(
            "Label coordinates must have shape (N, 3)"
        )

    if not np.isfinite(xyz).all():
        raise ValueError(
            "Nonfinite label coordinates"
        )

    return xyz