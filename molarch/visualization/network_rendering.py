"""
MolArch NMA V3 spatial molecular rendering.
"""

from collections import Counter, defaultdict

import numpy as np
import pyvista as pv

from molarch.visualization.structure import (
    select_pocket,
)

from molarch.visualization.surfaces import (
    molecular_surface,
)

from molarch.visualization.scene import (
    configure_camera,
)

from molarch.visualization.network_annotations import (
    add_network_labels,
    add_network_legend,
    add_interaction_distance_labels,
    add_network_footer,
)

ELEMENT_COLORS = {
    "C": "#C89B3C",
    "O": "#D63D45",
    "N": "#3268BA",
    "S": "#E2C33B",
    "P": "#DB8738",
    "H": "#EEEEEE",
}

PROTEIN_COLOR = "#648EAF"
SURFACE_COLOR = "#A2BED4"
COVALENT_COLOR = "#A37D30"

LAYER_NAMES = {
    "surface": "Protein pocket envelope",
    "ligand": "Ligand atoms",
    "protein": "Protein network nodes",
    "covalent": "Ligand covalent bonds",
    "hydrogen": "Hydrogen-bond candidates",
    "hydrophobic": "Hydrophobic candidates",
    "other": "Other chemical candidates",
    "warnings": "Geometric overlap warnings",
    "anchors": "Residue anchor connectors",
    "labels": "Protein labels",
    "distances": "Interaction distances",
}


def sphere_mesh(center, radius):

    return pv.Sphere(
        radius=float(radius),
        center=np.asarray(center, dtype=float),
        theta_resolution=32,
        phi_resolution=32,
    )


def cylinder_mesh(start, end, radius):

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    vector = end - start

    length = float(np.linalg.norm(vector))

    if length <= 1e-8:
        return None

    return pv.Cylinder(
        center=(start + end) / 2.0,
        direction=vector / length,
        radius=float(radius),
        height=length,
        resolution=24,
        capping=True,
    )


def dashed_meshes(
    start,
    end,
    radius,
    dash=0.22,
    gap=0.13,
):

    if radius <= 0 or dash <= 0 or gap < 0:
        raise ValueError("Invalid dash geometry")

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    vector = end - start

    length = float(np.linalg.norm(vector))

    if length <= 1e-8:
        return []

    direction = vector / length

    meshes = []

    position = 0.0

    while position < length:

        stop = min(position + dash, length)

        mesh = cylinder_mesh(
            start + direction * position,
            start + direction * stop,
            radius,
        )

        if mesh is not None:
            meshes.append(mesh)

        position += dash + gap

    return meshes


def edge_layer(edge):

    if edge["edge_type"] == "geometric_warning":
        return "warnings"

    if edge["edge_type"] == "covalent":
        return "covalent"

    interaction = edge["interaction_type"]

    if interaction in ("HBAcceptor", "HBDonor"):
        return "hydrogen"

    if interaction == "Hydrophobic":
        return "hydrophobic"

    return "other"


def add_layer_mesh(
    plotter,
    layers,
    layer,
    mesh,
    color,
    opacity=0.9,
):

    if mesh is None:
        return

    actor = plotter.add_mesh(
        mesh,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        ambient=0.24,
        diffuse=0.76,
        specular=0.25,
        specular_power=20,
    )

    layers[layer].append(actor)


def add_layer_controls(plotter, layers):

    callbacks = []

    active_layers = [
        key for key in LAYER_NAMES
        if layers.get(key)
    ]

    for index, layer in enumerate(active_layers):

        actors = tuple(layers[layer])

        def toggle(state, actors=actors):

            for actor in actors:
                actor.SetVisibility(bool(state))

            plotter.render()

        callbacks.append(toggle)

        x = 14 + (index // 5) * 300
        y = 14 + (index % 5) * 25

        plotter.add_checkbox_button_widget(
            toggle,
            value=True,
            position=(x, y),
            size=20,
            border_size=2,
            color_on="#527B9E",
            color_off="#D5DCE2",
            background_color="white",
        )

        plotter.add_text(
            LAYER_NAMES[layer],
            position=(x + 26, y + 2),
            font_size=9,
            color="#263746",
            name=f"control_{layer}",
        )

    return callbacks


def build_nma_scene(
    graph,
    protein_atoms,
    ligand_xyz,
    window_size=(4800, 3600),
    pocket_cutoff=6.0,
    surface_spacing=0.30,
    interactive=False,
):

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=float,
    )

    pocket = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=pocket_cutoff,
        whole_residues=False,
    )

    if not pocket:
        raise ValueError("Empty protein pocket")

    surface = molecular_surface(
        pocket,
        spacing=surface_spacing,
    )

    plotter = pv.Plotter(
        off_screen=not interactive,
        window_size=window_size,
    )

    plotter.set_background("white")
    plotter.enable_anti_aliasing("fxaa")

    depth_peeling_enabled = bool(
        plotter.enable_depth_peeling(
        number_of_peels=16,
        occlusion_ratio=0.0,
        )
    )

    layers = defaultdict(list)

    counts = Counter()

    label_xyz = []
    label_text = []

    add_layer_mesh(
        plotter,
        layers,
        "surface",
        surface,
        SURFACE_COLOR,
        opacity=0.09,
    )

    # Render graph nodes at original coordinates.

    for node, data in graph.nodes(data=True):

        center = np.asarray(
            data["xyz"],
            dtype=float,
        )

        radius = float(
            data["display_radius"]
        )

        node_type = data["node_type"]

        if node_type == "ligand_atom":

            color = ELEMENT_COLORS.get(
                data["element"],
                "#929292",
            )

            layer = "ligand"

        else:

            color = PROTEIN_COLOR

            layer = "protein"

            label_xyz.append(center)

            label_text.append(data["label"])

        add_layer_mesh(
            plotter,
            layers,
            layer,
            sphere_mesh(center, radius),
            color,
        )

        counts[node_type] += 1

    # Render covalent and interaction edges.

    connector_ids = set()

    for u, v, key, edge in graph.edges(
        keys=True,
        data=True,
    ):

        layer = edge_layer(edge)

        if layer == "covalent":

            start = graph.nodes[u]["xyz"]
            end = graph.nodes[v]["xyz"]

            add_layer_mesh(
                plotter,
                layers,
                layer,
                cylinder_mesh(
                    start,
                    end,
                    radius=0.085,
                ),
                COVALENT_COLOR,
            )

        else:

            # Preserve actual chemical anchor geometry.

            start = np.asarray(
                edge["ligand_anchor_xyz"],
                dtype=float,
            )

            end = np.asarray(
                edge["protein_anchor_xyz"],
                dtype=float,
            )

            for mesh in dashed_meshes(
                start,
                end,
                radius=edge["radius"],
                dash=edge["dash"],
                gap=edge["gap"],
            ):

                add_layer_mesh(
                    plotter,
                    layers,
                    layer,
                    mesh,
                    edge["color"],
                )

            if graph.graph["resolution"] == "residue":

                protein_node = (
                    u
                    if graph.nodes[u]["node_type"]
                    == "protein_residue"
                    else v
                )

                connector_id = (
                    protein_node,
                    edge["protein_index"],
                )

                if connector_id not in connector_ids:

                    connector_ids.add(
                        connector_id
                    )

                    representative = graph.nodes[
                        protein_node
                    ]["xyz"]

                    add_layer_mesh(
                        plotter,
                        layers,
                        "anchors",
                        cylinder_mesh(
                            representative,
                            end,
                            radius=0.035,
                        ),
                        "#8496A4",
                        opacity=0.60,
                    )

                    add_layer_mesh(
                        plotter,
                        layers,
                        "anchors",
                        sphere_mesh(
                            end,
                            radius=0.12,
                        ),
                        PROTEIN_COLOR,
                    )

        counts[f"edge_{layer}"] += 1

    # Scientific protein node annotations.

    label_actor, label_text = add_network_labels(
        plotter,
        graph,
        window_size,
    )

    if label_actor is not None:

        layers["labels"].append(
            label_actor
        )

    # Actual anchor-to-anchor distances.

    distance_actor, distance_labels = (
        add_interaction_distance_labels(
            plotter,
            graph,
            window_size,
        )
    )

    if distance_actor is not None:

        layers["distances"].append(
            distance_actor
        )

    # Static scientific figure annotations.

    legend_entries = []

    footer_report = {}

    if not interactive:

        legend_actor, legend_entries = (
            add_network_legend(
                plotter,
                graph,
            )
        )

        footer_report = add_network_footer(
            plotter,
            graph,
            window_size,
        )

    resolution = graph.graph["resolution"]
    width, height = window_size
    scale = width / 1600
    plotter.add_text(
        f"MolArch NMA V3 | {resolution.title()}",
        position=(int(width * 0.02), int(height * 0.95)),
        font_size=max(12, round(16 * scale)),
        color="#263746", name="nma_title",
    )
    plotter.add_text(
        "Computational interaction candidates",
        position=(int(width * 0.02), int(height * 0.91)),
        font_size=max(10, round(10 * scale)),
        color="#526678", name="nma_subtitle",
    )

    # Fit camera to the actual molecular scene.

    fit_xyz = np.vstack([
        np.asarray(surface.points),
        np.asarray([
            data["xyz"]
            for _, data
            in graph.nodes(data=True)
        ]),
    ])

    configure_camera(
        plotter,
        ligand_xyz,
        fit_xyz,
        window_size,
    )

    plotter.camera.parallel_scale *= 1.12
    plotter.reset_camera_clipping_range()
    plotter.hide_axes()

    # Optional controls for the native VTK viewer.

    if interactive:

        add_layer_controls(
            plotter,
            layers,
        )

    report = {
        "resolution": resolution,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "rendered_node_counts": {
            key: value
            for key, value in counts.items()
            if not key.startswith("edge_")
        },
        "rendered_edge_counts": {
            key: value
            for key, value in counts.items()
            if key.startswith("edge_")
        },
        "layer_actor_counts": {
            key: len(actors)
            for key, actors in layers.items()
        },
        "pocket_heavy_atoms": len(pocket),
        "surface_vertices": surface.n_points,
        "surface_faces": surface.n_cells,
        "surface_spacing_A": surface_spacing,
        "surface_type": (
            "Smoothed protein van der Waals "
            "occupancy envelope"
        ),
        "pocket_cutoff_A": pocket_cutoff,
        "protein_labels": label_text,
        "residue_anchor_connectors": (
            len(connector_ids)
        ),
        "original_anchor_coordinates_used": True,
        "orthographic_projection": bool(
            plotter.camera.parallel_projection
        ),
        "interactive_native_controls": interactive,
        "depth_peeling_enabled": depth_peeling_enabled,
        "surface_opacity": 0.09,
        "protein_label_count": len(label_text),
        "interaction_distance_label_count": len(distance_labels),
        "legend_entries": legend_entries,
        "scientific_footer": footer_report,
        "visual_refinement": "NMA_V3_14.8.5",
        "visual_acceptance": False,
        "chemical_validation": False,
        "publication_ready": False,
    }

    return plotter, surface, layers, report
