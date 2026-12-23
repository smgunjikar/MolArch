"""MolArch V6.6B chemical rendering layers."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pyvista as pv

from molarch.visualization.interaction_rendering import (
    dashed_tube,
)


STYLES = {
    "Hydrophobic": {
        "color": "#D39B32",
        "radius": 0.055,
        "dash": 0.20,
        "gap": 0.12,
        "label": "Hydrophobic candidate",
    },
    "HBAcceptor": {
        "color": "#32965D",
        "radius": 0.065,
        "dash": 0.22,
        "gap": 0.10,
        "label": "H-bond candidate",
    },
    "HBDonor": {
        "color": "#32965D",
        "radius": 0.065,
        "dash": 0.22,
        "gap": 0.10,
        "label": "H-bond candidate",
    },
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def validate_point(value):

    point = np.asarray(
        value,
        dtype=float,
    )

    require(
        point.shape == (3,),
        "Invalid anchor dimensions",
    )

    require(
        np.isfinite(point).all(),
        "Nonfinite anchor coordinates",
    )

    return point


def add_anchor(
    plotter,
    xyz,
    color,
    radius,
    name,
):

    mesh = pv.Sphere(
        radius=radius,
        center=xyz,
        theta_resolution=24,
        phi_resolution=24,
    )

    plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        specular=0.35,
        name=name,
    )


def render_chemical_layer(
    plotter,
    chemistry,
    display_mode="residue",
    show_labels=False,
    show_protein_anchors=True,
):

    require(
        display_mode in {"residue", "all"},
        "Invalid chemical display mode",
    )

    require(
        chemistry.get("anchor_validation")
        == "PASS",
        "Chemistry anchor validation missing",
    )

    all_records = chemistry["records"]

    if display_mode == "residue":
        records = chemistry["display_records"]
    else:
        records = all_records

    source_ids = {
        r["interaction_id"]
        for r in all_records
    }

    require(
        len(source_ids) == len(all_records),
        "Duplicate source interaction IDs",
    )

    represented_ids = []

    rendered = []
    label_points = []
    label_text = []

    anchors = {}

    for record in records:

        interaction_id = record["interaction_id"]

        kind = record["interaction_type"]

        require(
            kind in STYLES,
            f"Unsupported interaction: {kind}",
        )

        style = STYLES[kind]

        start = validate_point(
            record["ligand_xyz"]
        )

        end = validate_point(
            record["protein_xyz"]
        )

        distance = float(
            np.linalg.norm(end - start)
        )

        require(
            distance > 0,
            "Zero-length interaction",
        )

        error = abs(
            distance
            - float(record["distance_A"])
        )

        require(
            error <= 0.004,
            f"Anchor distance mismatch: {interaction_id}",
        )

        ids = record.get(
            "represented_ids",
            [interaction_id],
        )

        require(
            set(ids).issubset(source_ids),
            "Unknown represented interaction",
        )

        require(
            interaction_id in ids,
            "Representative missing from group",
        )

        multiplicity = len(ids)

        require(
            multiplicity
            == record.get(
                "represented_records",
                multiplicity,
            ),
            "Multiplicity mismatch",
        )

        represented_ids.extend(ids)

        # Bounded visual scaling.
        # Multiplicity is not binding strength.

        radius = style["radius"] * min(
            1.6,
            1.0 + 0.15 * np.log2(
                max(1, multiplicity)
            ),
        )

        mesh = dashed_tube(
            start,
            end,
            radius=float(radius),
            dash_length=style["dash"],
            gap_length=style["gap"],
        )

        require(
            mesh is not None
            and mesh.n_points > 0,
            "Empty interaction geometry",
        )

        plotter.add_mesh(
            mesh,
            color=style["color"],
            smooth_shading=True,
            specular=0.2,
            name=f"nma66_edge_{interaction_id}",
        )

        protein_index = record["protein_index"]

        anchor_key = (
            protein_index,
            kind,
        )

        if anchor_key not in anchors:

            anchors[anchor_key] = {
                "xyz": end,
                "color": style["color"],
                "multiplicity": 0,
            }

        anchors[anchor_key][
            "multiplicity"
        ] += multiplicity

        if show_labels:

            midpoint = (start + end) / 2.0

            label_points.append(midpoint)

            label_text.append(
                f"{record['protein_residue']}\n"
                f"{distance:.2f} Å"
                f" | n={multiplicity}"
            )

        rendered.append({
            "interaction_id": interaction_id,
            "interaction_type": kind,
            "protein_residue": (
                record["protein_residue"]
            ),
            "distance_A": distance,
            "distance_error_A": error,
            "multiplicity": multiplicity,
            "represented_ids": ids,
            "color": style["color"],
            "ligand_xyz": start.tolist(),
            "protein_xyz": end.tolist(),
        })

    require(
        len(represented_ids)
        == len(source_ids),
        "Display aggregation count mismatch",
    )

    require(
        set(represented_ids) == source_ids,
        "Interaction records lost or duplicated",
    )

    if show_protein_anchors:

        for index, anchor in enumerate(
            anchors.values()
        ):

            radius = min(
                0.38,
                0.18
                + 0.035 * np.sqrt(
                    anchor["multiplicity"]
                ),
            )

            add_anchor(
                plotter,
                anchor["xyz"],
                anchor["color"],
                float(radius),
                f"nma66_anchor_{index}",
            )

    if label_points:

        plotter.add_point_labels(
            np.asarray(label_points),
            label_text,
            font_size=12,
            text_color="#253746",
            shape_color="white",
            shape_opacity=0.85,
            show_points=False,
            always_visible=True,
            name="nma66_chemical_labels",
        )

    return {
        "status": "PASS_NMA66_CHEMICAL_LAYER",
        "display_mode": display_mode,
        "source_records": len(all_records),
        "rendered_connections": len(rendered),
        "represented_records": len(
            represented_ids
        ),
        "lost_records": 0,
        "protein_anchors": (
            len(anchors)
            if show_protein_anchors
            else 0
        ),
        "interaction_counts": dict(
            Counter(
                r["interaction_type"]
                for r in rendered
            )
        ),
        "maximum_distance_error_A": max(
            (
                r["distance_error_A"]
                for r in rendered
            ),
            default=0.0,
        ),
        "records": rendered,
        "publication_ready": False,
    }


def chemistry_legend_entries(chemistry):

    entries = []

    types = {
        r["interaction_type"]
        for r in chemistry["records"]
    }

    if "Hydrophobic" in types:

        entries.append([
            "Hydrophobic candidate",
            STYLES["Hydrophobic"]["color"],
        ])

    if types.intersection({
        "HBAcceptor",
        "HBDonor",
    }):

        entries.append([
            "H-bond candidate",
            STYLES["HBAcceptor"]["color"],
        ])

    return entries


def chemistry_annotation(chemistry):

    status = chemistry["chemistry_status"]

    coverage = chemistry.get("coverage")

    if coverage is None:

        return (
            "Geometry only | "
            "Chemistry unavailable"
        )

    excluded = chemistry.get(
        "excluded_residues", []
    )

    lines = [
        f"Local chemistry coverage: {coverage:.2%}",
        f"Chemical candidates: {chemistry['record_count']}",
    ]

    if status == "PARTIAL_LOCAL":

        lines.append(
            "Excluded: " + ", ".join(excluded)
        )

    lines.append(
        "Computational candidates; "
        "protonation unvalidated"
    )

    return "\n".join(lines)