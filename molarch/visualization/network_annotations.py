"""
MolArch NMA V3 scientific annotations.
"""

from collections import Counter

import numpy as np


def add_network_labels(
    plotter,
    graph,
    window_size,
):

    positions = []
    labels = []

    scale = window_size[0] / 1600

    for _, data in graph.nodes(data=True):

        if data["node_type"] == "ligand_atom":
            continue

        xyz = np.asarray(
            data["xyz"],
            dtype=float,
        )

        if xyz.shape != (3,):
            raise ValueError(
                "Invalid node coordinates"
            )

        if not np.isfinite(xyz).all():
            raise ValueError(
                "Non-finite node coordinates"
            )

        positions.append(xyz)

        labels.append(
            str(data["label"])
        )

    if not positions:
        return None, []

    actor = plotter.add_point_labels(
        np.asarray(positions),
        labels,
        font_size=max(12, round(14 * scale)),
        text_color="#263746",
        show_points=False,
        shape="rounded_rect",
        shape_color="white",
        shape_opacity=0.90,
        margin=4,
        always_visible=True,
        name="nma_protein_labels",
    )

    return actor, labels


def add_network_legend(
    plotter,
    graph,
):

    entries = [
        ("Ligand carbon", "#C89B3C"),
        ("Ligand oxygen", "#D63D45"),
        ("Protein node", "#648EAF"),
        ("Protein envelope", "#A2BED4"),
        ("Covalent connection", "#A37D30"),
    ]

    seen = set()

    for _, _, _, edge in graph.edges(
        keys=True,
        data=True,
    ):

        if edge["edge_type"] == "covalent":
            continue

        interaction = edge["interaction_type"]

        color = edge["color"]

        if interaction in (
            "HBAcceptor",
            "HBDonor",
        ):
            label = "H-bond candidate"

        elif interaction == "Hydrophobic":
            label = "Hydrophobic candidate"

        elif edge["edge_type"] == "geometric_warning":

            if color.lower() == "#d94848":
                label = "Large overlap warning"
            else:
                label = "Overlap warning"

        else:
            label = f"{interaction} candidate"

        pair = (label, color)

        if pair not in seen:
            entries.append(pair)
            seen.add(pair)

    if graph.graph["resolution"] == "residue":

        entries.append(
            (
                "Residue anchor connector",
                "#8496A4",
            )
        )

    actor = plotter.add_legend(
        entries,
        bcolor="white",
        border=False,
        size=(
            0.30,
            min(0.40, 0.035 * len(entries)),
        ),
        loc="lower right",
        face="rectangle",
        name="nma_scientific_legend",
    )

    return actor, entries


def add_interaction_distance_labels(
    plotter,
    graph,
    window_size,
):

    positions = []
    labels = []

    scale = window_size[0] / 1600

    for _, _, _, edge in graph.edges(
        keys=True,
        data=True,
    ):

        if edge["edge_type"] == "covalent":
            continue

        start = np.asarray(
            edge["ligand_anchor_xyz"],
            dtype=float,
        )

        end = np.asarray(
            edge["protein_anchor_xyz"],
            dtype=float,
        )

        distance = float(
            np.linalg.norm(end - start)
        )

        expected = float(
            edge["distance_A"]
        )

        if not np.isfinite(distance):
            raise ValueError(
                "Invalid interaction distance"
            )

        if abs(distance - expected) > 1e-6:
            raise ValueError(
                "Interaction distance mismatch"
            )

        midpoint = (start + end) / 2

        positions.append(midpoint)

        labels.append(
            f"{distance:.2f} A"
        )

    if not positions:
        return None, []

    actor = plotter.add_point_labels(
        np.asarray(positions),
        labels,
        font_size=max(10, round(11 * scale)),
        text_color="#33485C",
        show_points=False,
        shape="rounded_rect",
        shape_color="white",
        shape_opacity=0.90,
        margin=3,
        always_visible=True,
        name="nma_distance_labels",
    )

    return actor, labels


def add_network_footer(
    plotter,
    graph,
    window_size,
):

    counts = Counter(
        edge["interaction_type"]
        for _, _, _, edge in graph.edges(
            keys=True,
            data=True,
        )
        if edge["edge_type"] != "covalent"
    )

    candidates = sum(
        value
        for key, value in counts.items()
        if key != "geometric_overlap"
    )

    warnings = counts.get(
        "geometric_overlap", 0
    )

    width, height = window_size

    scale = width / 1600

    text = (
        f"Nodes: {graph.number_of_nodes()} | "
        f"Edges: {graph.number_of_edges()}\n"
        f"Candidates: {candidates} | "
        f"Overlap warnings: {warnings}\n"
        "Docked pose; computational evidence only."
    )

    plotter.add_text(
        text,
        position=(
            int(width * 0.02),
            int(height * 0.02),
        ),
        font_size=max(9, round(10 * scale)),
        color="#526678",
        name="nma_scientific_footer",
    )

    return {
        "chemical_candidates": candidates,
        "geometric_warnings": warnings,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
    }
