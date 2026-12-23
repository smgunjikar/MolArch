
"""
MolArch V3 chemical interaction rendering.

Consumes the unified interaction dataset without
modifying molecular coordinates or reclassifying
chemical interactions.
"""

import math
from collections import Counter

import numpy as np
import pyvista as pv

from molarch.visualization.interactions import (
    require,
    distance_A,
    select_interactions,
)


RENDER_STYLES = {
    "HBAcceptor": {
        "color": "#32965D",
        "radius": 0.055,
        "dash": 0.22,
        "gap": 0.13,
        "label": "Candidate hydrogen bond",
    },
    "HBDonor": {
        "color": "#32965D",
        "radius": 0.055,
        "dash": 0.22,
        "gap": 0.13,
        "label": "Candidate hydrogen bond",
    },
    "Hydrophobic": {
        "color": "#D39B32",
        "radius": 0.042,
        "dash": 0.16,
        "gap": 0.15,
        "label": "Hydrophobic candidate",
    },
    "VdWContact": {
        "color": "#8197A8",
        "radius": 0.025,
        "dash": 0.10,
        "gap": 0.16,
        "label": "Van der Waals contact",
    },
    "geometric_overlap": {
        "color": "#D94848",
        "radius": 0.060,
        "dash": 0.22,
        "gap": 0.10,
        "label": "Geometric overlap",
    },
}


def validate_xyz(xyz):

    xyz = np.asarray(xyz, dtype=float)

    require(
        xyz.shape == (3,),
        "Expected three-dimensional coordinates"
    )

    require(
        np.isfinite(xyz).all(),
        "Non-finite coordinates"
    )

    return xyz


def dashed_segments(
    start,
    end,
    dash_length=0.22,
    gap_length=0.13,
):

    start = validate_xyz(start)
    end = validate_xyz(end)

    require(
        math.isfinite(dash_length)
        and dash_length > 0,
        "Dash length must be positive"
    )

    require(
        math.isfinite(gap_length)
        and gap_length >= 0,
        "Gap length cannot be negative"
    )

    vector = end - start

    length = float(np.linalg.norm(vector))

    require(
        length > 1e-8,
        "Zero-length interaction"
    )

    direction = vector / length

    segments = []

    position = 0.0

    while position < length:

        stop = min(
            position + dash_length,
            length
        )

        if stop - position > 1e-8:

            segments.append((
                start + direction * position,
                start + direction * stop
            ))

        position += dash_length + gap_length

    return segments


def dashed_tube(
    start,
    end,
    radius=0.05,
    dash_length=0.22,
    gap_length=0.13,
):

    require(
        math.isfinite(radius) and radius > 0,
        "Tube radius must be positive"
    )

    segments = dashed_segments(
        start,
        end,
        dash_length=dash_length,
        gap_length=gap_length
    )

    points = []
    lines = []

    for first, second in segments:

        index = len(points)

        points.extend([first, second])

        lines.extend([
            2, index, index + 1
        ])

    mesh = pv.PolyData()

    mesh.points = np.asarray(
        points, dtype=float
    )

    mesh.lines = np.asarray(
        lines, dtype=np.int64
    )

    tube = mesh.tube(
        radius=radius,
        n_sides=12,
        capping=True
    )

    require(
        tube.n_points > 0
        and tube.n_cells > 0,
        "Interaction tube is empty"
    )

    return tube


def interaction_label(record):

    distance = float(
        record["distance_A"]
    )

    kind = record["interaction_type"]

    if kind == "geometric_overlap":

        overlap = float(
            record["overlap_A"]
        )

        return (
            f"{distance:.2f} A\n"
            f"Overlap {overlap:.2f} A"
        )

    if kind in {
        "HBAcceptor",
        "HBDonor"
    }:

        angle = record.get(
            "DHA_angle_deg"
        )

        if angle is not None:

            return (
                f"{distance:.2f} A\n"
                f"{angle:.1f} deg"
            )

    return f"{distance:.2f} A"


def choose_records(
    dataset,
    mode="primary"
):

    if mode == "primary":

        return select_interactions(
            dataset,
            mode="heavy",
            types={
                "HBAcceptor",
                "HBDonor",
                "Hydrophobic",
            }
        )

    if mode == "heavy":

        return select_interactions(
            dataset,
            mode="heavy"
        )

    if mode == "all":

        return select_interactions(
            dataset,
            mode="all"
        )

    if mode == "steric":

        return select_interactions(
            dataset,
            mode="heavy",
            types={"geometric_overlap"},
            include_geometric=True
        )

    if mode == "combined":

        return select_interactions(
            dataset,
            mode="heavy",
            types={
                "HBAcceptor",
                "HBDonor",
                "Hydrophobic",
                "geometric_overlap",
            },
            include_geometric=True
        )

    raise ValueError(
        f"Unsupported interaction mode: {mode}"
    )


def record_style(record):

    kind = record["interaction_type"]

    require(
        kind in RENDER_STYLES,
        f"Unknown interaction type: {kind}"
    )

    style = dict(RENDER_STYLES[kind])

    if (
        kind == "geometric_overlap"
        and record.get("severity") == "warning"
    ):

        style["color"] = "#E88B32"
        style["radius"] = 0.045

    return style


def label_position(start, end, offset=0.35):

    start = validate_xyz(start)
    end = validate_xyz(end)

    midpoint = (start + end) / 2.0

    direction = end - start

    norm = np.linalg.norm(direction)

    require(
        norm > 1e-8,
        "Cannot label zero-length interaction"
    )

    direction /= norm

    axes = np.eye(3)

    axis = axes[
        np.argmin(
            np.abs(axes @ direction)
        )
    ]

    perpendicular = np.cross(
        direction, axis
    )

    perpendicular /= np.linalg.norm(
        perpendicular
    )

    return midpoint + offset * perpendicular


def render_interactions(
    plotter,
    dataset,
    mode="primary",
    show_labels=True,
    show_anchors=True,
):

    records = choose_records(
        dataset, mode=mode
    )

    labels = []
    label_points = []

    rendered = []
    anchor_keys = set()

    for record in records:

        start = validate_xyz(
            record["ligand"]["xyz"]
        )

        end = validate_xyz(
            record["protein"]["xyz"]
        )

        measured = distance_A(
            start, end
        )

        reported = float(
            record["distance_A"]
        )

        require(
            abs(measured - reported) <= 0.002,
            "Interaction geometry mismatch: "
            f"{record['interaction_id']}"
        )

        style = record_style(record)

        mesh = dashed_tube(
            start,
            end,
            radius=style["radius"],
            dash_length=style["dash"],
            gap_length=style["gap"]
        )

        plotter.add_mesh(
            mesh,
            color=style["color"],
            smooth_shading=True,
            name=(
                "interaction_"
                + record["interaction_id"]
            ),
            pickable=False
        )

        if show_anchors:

            for side, xyz in (
                ("ligand", start),
                ("protein", end)
            ):

                atom = record[side]

                key = (
                    side,
                    tuple(xyz.tolist())
                )

                if key in anchor_keys:
                    continue

                anchor_keys.add(key)

                sphere = pv.Sphere(
                    radius=(
                        0.11
                        if atom["element"] == "H"
                        else 0.15
                    ),
                    center=xyz,
                    theta_resolution=20,
                    phi_resolution=20
                )

                plotter.add_mesh(
                    sphere,
                    color=style["color"],
                    smooth_shading=True,
                    pickable=False
                )

        if show_labels:

            label_points.append(
                label_position(start, end)
            )

            labels.append(
                interaction_label(record)
            )

        rendered.append({
            "interaction_id": (
                record["interaction_id"]
            ),
            "interaction_type": (
                record["interaction_type"]
            ),
            "protein_residue": (
                record["protein_residue"]
            ),
            "distance_A": measured,
            "distance_error_A": abs(
                measured - reported
            ),
            "ligand_xyz": start.tolist(),
            "protein_xyz": end.tolist(),
            "color": style["color"],
        })

    if show_labels and labels:

        plotter.add_point_labels(
            np.asarray(label_points),
            labels,
            font_size=13,
            text_color="#263238",
            shape_color="white",
            shape_opacity=0.85,
            show_points=False,
            always_visible=True,
            margin=3,
            name="interaction_labels"
        )

    counts = dict(Counter(
        row["interaction_type"]
        for row in rendered
    ))

    return {
        "mode": mode,
        "rendered_records": len(rendered),
        "interaction_counts": counts,
        "rendered_anchors": len(anchor_keys),
        "rendered_labels": len(labels),
        "maximum_distance_error_A": max(
            (
                row["distance_error_A"]
                for row in rendered
            ),
            default=0.0
        ),
        "records": rendered,
        "chemical_status": "CANDIDATE",
        "publication_ready": False,
    }


def add_interaction_legend(
    plotter,
    records,
):

    entries = {}

    for record in records:

        kind = record["interaction_type"]

        style = record_style(record)

        label = style["label"]

        if kind == "geometric_overlap":

            label = (
                "Large geometric overlap"
                if record.get("severity")
                == "large_overlap"
                else "Geometric warning"
            )

        entries[label] = style["color"]

    if entries:

        plotter.add_legend(
    [
        [label, color]
        for label, color in entries.items()
    ],
    bcolor="white",
    border=False,
    size=(0.32, 0.15),
    loc="lower right",
    face="line"
)
