from pathlib import Path
import json

import numpy as np
import pyvista as pv
import plotly.graph_objects as go

from PIL import Image

from molarch.network import (
    build_molecular_network
)

from molarch.geometry import (
    ligand_bond_segments
)


DISTANCE_COLORS = {
    "#C44E52": "Distance < 3.0 A",
    "#DD9847": "Distance 3.0-3.5 A",
    "#398C91": "Distance 3.5-4.0 A",
    "#91A3B0": "Distance 4.0-4.5 A"
}


def edge_radius(count):

    return min(
        0.065,
        0.012 + 0.008 * np.sqrt(count)
    )


def get_positions(graph, u, v):

    return (
        np.asarray(
            graph.nodes[u]["position"],
            dtype=float
        ),
        np.asarray(
            graph.nodes[v]["position"],
            dtype=float
        )
    )


def strongest_edges(graph):

    # Select one minimum-distance edge per residue
    # for the default uncluttered visualization.

    selected = {}

    for u, v, d in graph.edges(data=True):

        if d["edge_type"] != "geometric_contact":
            continue

        residue = (
            u if graph.nodes[u]["node_type"]
            == "protein_residue" else v
        )

        if (
            residue not in selected
            or d["minimum_distance"]
            < selected[residue][2]["minimum_distance"]
        ):

            selected[residue] = (u, v, d)

    return list(selected.values())


def render_tiff(
    path,
    stem,
    graph,
    mol,
    show_all=False
):

    plotter = pv.Plotter(
        off_screen=True,
        window_size=(4800, 3600)
    )

    plotter.set_background("white")

    try:

        # ---------------------------------------------
        # Ligand covalent scaffold
        # ---------------------------------------------

        for start, end in ligand_bond_segments(mol):

            plotter.add_mesh(
                pv.Line(start, end).tube(
                    radius=0.085,
                    n_sides=16
                ),
                color="#263D50",
                smooth_shading=True
            )

        # ---------------------------------------------
        # Molecular contact edges
        # ---------------------------------------------

        if show_all:

            edges = [
                (u, v, d)
                for u, v, d in graph.edges(data=True)
                if d["edge_type"]
                == "geometric_contact"
            ]

        else:

            edges = strongest_edges(graph)

        for u, v, d in edges:

            start, end = get_positions(
                graph, u, v
            )

            if np.linalg.norm(end - start) < 1e-8:
                continue

            plotter.add_mesh(
                pv.Line(start, end).tube(
                    radius=edge_radius(
                        d["contact_count"]
                    ),
                    n_sides=12
                ),
                color=d["color"],
                opacity=0.75,
                smooth_shading=True
            )

        # ---------------------------------------------
        # Spatial network nodes
        # ---------------------------------------------

        label_points = []
        labels = []

        for node, data in graph.nodes(data=True):

            position = np.asarray(
                data["position"]
            )

            radius = data["radius"]

            sphere = pv.Sphere(
                radius=radius,
                center=position,
                theta_resolution=40,
                phi_resolution=40
            )

            plotter.add_mesh(
                sphere,
                color=data["color"],
                smooth_shading=True,
                ambient=0.25,
                diffuse=0.75,
                specular=0.20,
                specular_power=20
            )

            if data["node_type"] == "protein_residue":

                # Geometric halo: visual emphasis only.
                halo = pv.Sphere(
                    radius=radius * 1.17,
                    center=position,
                    theta_resolution=20,
                    phi_resolution=20
                )

                plotter.add_mesh(
                    halo,
                    color=data["color"],
                    style="wireframe",
                    opacity=0.25,
                    line_width=1
                )

                label_points.append(position)

                labels.append(
                    f"{data['label']}\n"
                    f"{data['contact_count']} contacts | "
                    f"{data['minimum_distance']:.2f} A"
                )

        if label_points:

            plotter.add_point_labels(
                np.asarray(label_points),
                labels,
                font_size=48,
                text_color="#263D50",
                shape_color="white",
                shape_opacity=0.90,
                show_points=False,
                always_visible=True
            )

        # ---------------------------------------------
        # Camera and publication layout
        # ---------------------------------------------

        plotter.enable_parallel_projection()

        plotter.view_isometric()

        plotter.reset_camera()

        plotter.camera.zoom(1.35)

        plotter.add_text(
            "NETWORK MOLECULAR ARCHITECTURE",
            position="upper_left",
            font_size=42,
            color="#263D50"
        )

        plotter.add_text(
            stem.split("_beta-")[0]
            + " | Beta-sitosterol acetate",
            position="upper_right",
            font_size=32,
            color="#263D50"
        )

        mode = (
            "All aggregated contact edges"
            if show_all
            else "One shortest-distance edge per residue"
        )

        plotter.add_text(
            "Residue nodes: heavy-atom centroids\n"
            "Node size: geometric contact count\n"
            "Edges: aggregated ligand-residue contacts\n"
            + mode,
            position="lower_left",
            font_size=26,
            color="#263D50"
        )

        plotter.add_legend(
            [
                [label, color]
                for color, label
                in DISTANCE_COLORS.items()
            ],
            loc="lower right",
            size=(0.23, 0.14),
            bcolor="white",
            border=False
        )

        image = plotter.screenshot(
            return_img=True
        )

        Image.fromarray(image).convert("RGB").save(
            path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=(600, 600)
        )

    finally:

        plotter.close()


def render_html(
    path,
    stem,
    graph,
    mol
):

    fig = go.Figure()

    # ---------------------------------------------
    # Ligand bonds
    # ---------------------------------------------

    x, y, z = [], [], []

    for start, end in ligand_bond_segments(mol):

        x.extend([start[0], end[0], None])
        y.extend([start[1], end[1], None])
        z.extend([start[2], end[2], None])

    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(
                color="#263D50",
                width=7
            ),
            name="Ligand covalent bonds",
            hoverinfo="skip"
        )
    )

    # ---------------------------------------------
    # Ligand atoms
    # ---------------------------------------------

    ligand_nodes = [
        d for _, d in graph.nodes(data=True)
        if d["node_type"] == "ligand_atom"
    ]

    xyz = np.asarray([
        d["position"] for d in ligand_nodes
    ])

    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            marker=dict(
                size=6,
                color=[
                    d["color"]
                    for d in ligand_nodes
                ]
            ),
            text=[
                f"Atom {d['atom_index'] + 1}"
                f" | {d['element']}"
                for d in ligand_nodes
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Ligand atoms"
        )
    )

    # ---------------------------------------------
    # Residue nodes
    # ---------------------------------------------

    residues = [
        d for _, d in graph.nodes(data=True)
        if d["node_type"] == "protein_residue"
    ]

    rxyz = np.asarray([
        d["position"] for d in residues
    ])

    fig.add_trace(
        go.Scatter3d(
            x=rxyz[:, 0],
            y=rxyz[:, 1],
            z=rxyz[:, 2],
            mode="markers+text",
            marker=dict(
                size=[
                    8 + 15 * d["radius"]
                    for d in residues
                ],
                color=[
                    d["color"]
                    for d in residues
                ],
                opacity=0.95,
                line=dict(
                    color="#FFFFFF",
                    width=1
                )
            ),
            text=[
                d["label"]
                for d in residues
            ],
            textposition="top center",
            textfont=dict(
                size=13,
                color="#263D50"
            ),
            hovertext=[
                f"{d['label']}<br>"
                f"Contacts: {d['contact_count']}<br>"
                f"Minimum: "
                f"{d['minimum_distance']:.3f} Å<br>"
                f"Mean: {d['mean_distance']:.3f} Å"
                for d in residues
            ],
            hovertemplate=(
                "%{hovertext}<extra></extra>"
            ),
            name="Protein residue nodes"
        )
    )

    # ---------------------------------------------
    # Contact edges
    # ---------------------------------------------

    selected = {
        frozenset((u, v))
        for u, v, _ in strongest_edges(graph)
    }

    edge_indices = []
    default_visibility = []

    legend_seen = set()

    for u, v, d in graph.edges(data=True):

        if d["edge_type"] != "geometric_contact":
            continue

        start, end = get_positions(
            graph, u, v
        )

        key = frozenset((u, v))

        visible = key in selected

        color = d["color"]

        group = (
            "primary"
            if visible
            else "additional"
        )

        legend_key = (color, group)

        name = DISTANCE_COLORS[color]

        if not visible:
            name += " (additional)"

        label = (
            f"{u} — {v}<br>"
            f"Atom-pair contacts: "
            f"{d['contact_count']}<br>"
            f"Minimum atom-pair distance: "
            f"{d['minimum_distance']:.3f} Å"
        )

        edge_indices.append(len(fig.data))

        default_visibility.append(
            True if visible else "legendonly"
        )

        fig.add_trace(
            go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode="lines",
                line=dict(
                    color=color,
                    width=min(
                        8,
                        2 + np.sqrt(
                            d["contact_count"]
                        )
                    )
                ),
                opacity=0.70,
                text=[label, label],
                hovertemplate=(
                    "%{text}<extra></extra>"
                ),
                name=name,
                legendgroup=str(legend_key),
                showlegend=(
                    legend_key not in legend_seen
                ),
                visible=(
                    True if visible else "legendonly"
                )
            )
        )

        legend_seen.add(legend_key)

    # ---------------------------------------------
    # Interactive controls
    # ---------------------------------------------

    fig.update_layout(
        title=dict(
            text=(
                "Network Molecular Architecture"
                "<br><sup>"
                f"{stem}"
                "</sup>"
            ),
            x=0.03
        ),
        template="plotly_white",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            camera=dict(
                eye=dict(
                    x=1.5,
                    y=1.5,
                    z=1.5
                ),
                projection=dict(
                    type="orthographic"
                )
            )
        ),
        legend=dict(
            x=0.01,
            y=0.95,
            font=dict(size=11)
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.5,
                xanchor="center",
                y=1.02,
                buttons=[
                    dict(
                        label="Primary contacts",
                        method="restyle",
                        args=[
                            {
                                "visible":
                                default_visibility
                            },
                            edge_indices
                        ]
                    ),
                    dict(
                        label="All contacts",
                        method="restyle",
                        args=[
                            {
                                "visible": [
                                    True
                                ] * len(edge_indices)
                            },
                            edge_indices
                        ]
                    ),
                    dict(
                        label="Nodes only",
                        method="restyle",
                        args=[
                            {
                                "visible": [
                                    False
                                ] * len(edge_indices)
                            },
                            edge_indices
                        ]
                    )
                ]
            )
        ],
        margin=dict(
            l=10,
            r=10,
            t=110,
            b=10
        )
    )

    fig.write_html(
        str(path),
        include_plotlyjs=True,
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False
        }
    )


def render_nma(
    root,
    stem,
    show_all=False
):

    root = Path(root)

    graph, mol, report = (
        build_molecular_network(
            root,
            stem
        )
    )

    variant = "all" if show_all else "primary"

    tiff = (
    root / "outputs" / "figures"
    / "nma" / f"{stem}_NMA_{variant}.tiff"
    )

    html = (
        root / "outputs" / "html"
        / "nma" / f"{stem}_NMA.html"
    )

    network = (
        root / "outputs" / "intermediate"
        / "networks" / f"{stem}_NMA.json"
    )

    for path in (tiff, html, network):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    network_data = {
        "complex": stem,
        "nodes": [
            {"id": n, **d}
            for n, d in graph.nodes(data=True)
        ],
        "edges": [
            {"source": u, "target": v, **d}
            for u, v, d in graph.edges(data=True)
        ],
        "statistics": report
    }

    network.write_text(
        json.dumps(
            network_data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    render_tiff(
        tiff,
        stem,
        graph,
        mol,
        show_all=show_all
    )

    render_html(
        html,
        stem,
        graph,
        mol
    )

    with Image.open(tiff) as image:

        if image.size != (4800, 3600):
            raise ValueError("Invalid TIFF dimensions")

        if not np.allclose(
            image.info.get("dpi", (0, 0)),
            (600, 600)
        ):
            raise ValueError("Invalid TIFF DPI")

        if image.info.get("compression") != "tiff_lzw":
            raise ValueError("Invalid TIFF compression")

    report.update({
        "complex": stem,
        "display_mode": variant,
        "status": "PASS",
        "tiff": str(tiff),
        "html": str(html),
        "network": str(network),
        "tiff_size_bytes": tiff.stat().st_size,
        "html_size_bytes": html.stat().st_size,
        "displayed_contact_edges": (
            report["contact_edges"]
            if show_all
            else len(strongest_edges(graph))
        )
    })

    return report