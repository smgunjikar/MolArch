from pathlib import Path
import json

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    OffsetImage,
    AnnotationBbox
)

import plotly.graph_objects as go

from rdkit.Chem import Draw
from PIL import Image

from molarch.circuit import build_molecular_circuit


INK = "#263D50"

DISTANCE_COLORS = {
    "#C44E52": "< 3.0 Å",
    "#DD9847": "3.0–3.5 Å",
    "#398C91": "3.5–4.0 Å",
    "#91A3B0": "4.0–4.5 Å"
}


def get_node_map(circuit):

    return {
        node["id"]: node
        for node in circuit["nodes"]
    }


def bond_segments(start, end, order):

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    vector = end - start
    length = np.linalg.norm(vector)

    if length < 1e-10:
        return []

    perpendicular = np.array([
        -vector[1],
        vector[0]
    ]) / length

    if order == 1:
        offsets = [0.0]

    elif order == 2:
        offsets = [-0.045, 0.045]

    elif order == 3:
        offsets = [-0.08, 0.0, 0.08]

    elif order == 1.5:
        offsets = [0.0, 0.06]

    else:
        raise ValueError(
            f"Unsupported bond order: {order}"
        )

    return [
        (
            start + offset * perpendicular,
            end + offset * perpendicular,
            order == 1.5 and index == 1
        )
        for index, offset in enumerate(offsets)
    ]


def residue_radius(node):

    return min(
        0.72,
        0.43 + 0.025 * np.sqrt(
            node["contact_count"]
        )
    )


def render_tiff(path, circuit, mol, show_all=False):

    nodes = get_node_map(circuit)

    radius = circuit["statistics"]["layout_radius"]

    fig, ax = plt.subplots(
        figsize=(8, 6),
        dpi=600
    )

    try:

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        ax.set_aspect("equal")
        ax.axis("off")

        limit = radius + 1.1

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)

        fig.subplots_adjust(
            left=0.04,
            right=0.96,
            top=0.87,
            bottom=0.15
        )

        # Radial circuit guides.
        for factor in (0.78, 1.0):

            ax.add_patch(
                Circle(
                    (0, 0),
                    radius * factor,
                    fill=False,
                    edgecolor="#DCE3E8",
                    linestyle=(0, (3, 4)),
                    linewidth=0.7,
                    zorder=0
                )
            )

        # Geometric contact connections.
        for edge in circuit["edges"]:

            if edge["edge_type"] != "geometric_contact":
                continue

            if not show_all and not edge["primary"]:
                continue

            start = nodes[
                edge["source"]
            ]["position_2d"]

            end = nodes[
                edge["target"]
            ]["position_2d"]

            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=edge["color"],
                linewidth=min(
                    2.5,
                    0.8 + 0.25 * np.sqrt(
                        edge["contact_count"]
                    )
                ),
                linestyle=(0, (4, 3)),
                alpha=0.85 if edge["primary"] else 0.4,
                zorder=1
            )

        # Ligand covalent bonds.
        for edge in circuit["edges"]:

            if edge["edge_type"] != "covalent":
                continue

            start = nodes[
                edge["source"]
            ]["position_2d"]

            end = nodes[
                edge["target"]
            ]["position_2d"]

            for a, b, dashed in bond_segments(
                start,
                end,
                edge["bond_order"]
            ):

                ax.plot(
                    [a[0], b[0]],
                    [a[1], b[1]],
                    color=INK,
                    linewidth=1.8,
                    linestyle="--" if dashed else "-",
                    solid_capstyle="round",
                    zorder=3
                )

        # Ligand atoms and contact anchors.
        for node in circuit["nodes"]:

            x, y = node["position_2d"]

            if node["node_type"] != "ligand_atom":
                continue

            element = node["element"]

            if element == "C":

                ax.scatter(
                    x, y,
                    s=8,
                    color=INK,
                    zorder=4
                )

            else:

                charge = node.get("formal_charge", 0)

                label = element

                if charge:
                    label += f"{charge:+d}"

                ax.text(
                    x, y,
                    label,
                    fontsize=9,
                    fontweight="bold",
                    color=node["color"],
                    ha="center",
                    va="center",
                    bbox=dict(
                        facecolor="white",
                        edgecolor="none",
                        pad=0.5
                    ),
                    zorder=5
                )

        # Residue circuit modules.
        for node in circuit["nodes"]:

            if node["node_type"] != "protein_residue":
                continue

            x, y = node["position_2d"]

            r = residue_radius(node)

            color = node["color"]

            ax.add_patch(
                Circle(
                    (x, y),
                    r * 1.15,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.12,
                    zorder=5
                )
            )

            ax.add_patch(
                Circle(
                    (x, y),
                    r,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.8,
                    zorder=6
                )
            )

            ax.text(
                x,
                y + 0.15,
                node["label"],
                fontsize=6.8,
                fontweight="bold",
                color=INK,
                ha="center",
                va="center",
                zorder=7
            )

            ax.text(
                x,
                y - 0.05,
                f"{node['minimum_distance']:.2f} Å",
                fontsize=6.5,
                color=INK,
                ha="center",
                va="center",
                zorder=7
            )

            ax.text(
                x,
                y - 0.24,
                f"n={node['contact_count']}",
                fontsize=6,
                color=INK,
                ha="center",
                va="center",
                zorder=7
            )

        # Figure title.
        fig.text(
            0.04,
            0.95,
            "MOLECULAR INTERACTION CIRCUIT",
            fontsize=13,
            fontweight="bold",
            color=INK
        )

        fig.text(
            0.04,
            0.91,
            circuit["complex"].replace("_", " "),
            fontsize=8,
            color=INK
        )

        stats = circuit["statistics"]

        mode = (
            "All aggregated contacts"
            if show_all
            else "One minimum-distance edge per residue"
        )

        fig.text(
            0.04,
            0.10,
            f"{stats['residue_nodes']} residues | "
            f"{stats['represented_contacts']} atom-pair contacts"
            f" | {mode}",
            fontsize=7,
            color=INK
        )

        handles = [
            Line2D(
                [0], [0],
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=label
            )
            for color, label in DISTANCE_COLORS.items()
        ]

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncol=4,
            frameon=False,
            fontsize=7,
            title="Minimum atom-pair distance",
            title_fontsize=7
        )

        fig.savefig(
            path,
            format="tiff",
            dpi=600,
            facecolor="white",
            pil_kwargs={
                "compression": "tiff_lzw"
            }
        )

    finally:

        plt.close(fig)


def render_html(path, circuit):

    nodes = get_node_map(circuit)

    fig = go.Figure()

    radius = circuit["statistics"]["layout_radius"]

    # Covalent bond traces.
    for edge in circuit["edges"]:

        if edge["edge_type"] != "covalent":
            continue

        start = nodes[
            edge["source"]
        ]["position_2d"]

        end = nodes[
            edge["target"]
        ]["position_2d"]

        for a, b, dashed in bond_segments(
            start,
            end,
            edge["bond_order"]
        ):

            fig.add_trace(
                go.Scatter(
                    x=[a[0], b[0]],
                    y=[a[1], b[1]],
                    mode="lines",
                    line=dict(
                        color=INK,
                        width=3,
                        dash="dash" if dashed else "solid"
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

    edge_indices = []
    primary_visibility = []

    seen = set()

    # Contact edge traces.
    for edge in circuit["edges"]:

        if edge["edge_type"] != "geometric_contact":
            continue

        start = nodes[
            edge["source"]
        ]["position_2d"]

        end = nodes[
            edge["target"]
        ]["position_2d"]

        color = edge["color"]

        label = DISTANCE_COLORS[color]

        visible = (
            True if edge["primary"] else "legendonly"
        )

        hover = (
            f"{edge['source']} — {edge['target']}<br>"
            f"Contacts: {edge['contact_count']}<br>"
            f"Minimum: {edge['minimum_distance']:.3f} Å"
        )

        edge_indices.append(len(fig.data))
        primary_visibility.append(visible)

        fig.add_trace(
            go.Scatter(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                mode="lines",
                line=dict(
                    color=color,
                    width=min(
                        5,
                        1.5 + np.sqrt(
                            edge["contact_count"]
                        )
                    ),
                    dash="dash"
                ),
                opacity=0.75,
                text=[hover, hover],
                hovertemplate="%{text}<extra></extra>",
                name=label,
                legendgroup=color,
                showlegend=color not in seen,
                visible=visible
            )
        )

        seen.add(color)

    # Ligand atom markers.
    ligand = [
        n for n in circuit["nodes"]
        if n["node_type"] == "ligand_atom"
    ]

    fig.add_trace(
        go.Scatter(
            x=[n["position_2d"][0] for n in ligand],
            y=[n["position_2d"][1] for n in ligand],
            mode="markers+text",
            marker=dict(
                size=[
                    5 if n["element"] == "C" else 11
                    for n in ligand
                ],
                color=[n["color"] for n in ligand]
            ),
            text=[
                "" if n["element"] == "C"
                else n["element"]
                for n in ligand
            ],
            textposition="top center",
            hovertext=[
                f"{n['id']} | {n['element']}"
                for n in ligand
            ],
            hovertemplate="%{hovertext}<extra></extra>",
            name="Ligand atoms"
        )
    )

    # Residue modules.
    residues = [
        n for n in circuit["nodes"]
        if n["node_type"] == "protein_residue"
    ]

    for node in residues:

        x, y = node["position_2d"]

        r = residue_radius(node)

        fig.add_shape(
            type="circle",
            x0=x-r,
            x1=x+r,
            y0=y-r,
            y1=y+r,
            fillcolor="white",
            line=dict(
                color=node["color"],
                width=3
            ),
            layer="above"
        )

        fig.add_annotation(
            x=x,
            y=y,
            text=(
                f"<b>{node['label']}</b><br>"
                f"{node['minimum_distance']:.2f} Å<br>"
                f"n={node['contact_count']}"
            ),
            showarrow=False,
            font=dict(
                size=10,
                color=INK
            ),
            hovertext=(
                f"{node['label']}<br>"
                f"Contacts: {node['contact_count']}<br>"
                f"Mean distance: "
                f"{node['mean_distance']:.3f} Å"
            )
        )

    limit = radius + 1.1

    fig.update_layout(
        title=dict(
            text=(
                "Molecular Interaction Circuit"
                "<br><sup>"
                f"{circuit['complex']}"
                "</sup>"
            ),
            x=0.03
        ),
        template="plotly_white",
        xaxis=dict(
            visible=False,
            range=[-limit, limit],
            constrain="domain"
        ),
        yaxis=dict(
            visible=False,
            range=[-limit, limit],
            scaleanchor="x",
            scaleratio=1
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.5,
                xanchor="center",
                y=1.04,
                buttons=[
                    dict(
                        label="Primary contacts",
                        method="restyle",
                        args=[
                            {
                                "visible":
                                primary_visibility
                            },
                            edge_indices
                        ]
                    ),
                    dict(
                        label="All contacts",
                        method="restyle",
                        args=[
                            {
                                "visible":
                                [True] * len(edge_indices)
                            },
                            edge_indices
                        ]
                    ),
                    dict(
                        label="Scaffold and residues",
                        method="restyle",
                        args=[
                            {
                                "visible":
                                [False] * len(edge_indices)
                            },
                            edge_indices
                        ]
                    )
                ]
            )
        ],
        margin=dict(
            l=20,
            r=20,
            t=120,
            b=20
        ),
        height=850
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


def render_mic(root, stem, show_all=False):

    root = Path(root)

    circuit, mol = build_molecular_circuit(
        root, stem
    )

    variant = "all" if show_all else "primary"

    tiff = (
        root / "outputs" / "figures"
        / "mic" / f"{stem}_MIC_{variant}.tiff"
    )

    html = (
        root / "outputs" / "html"
        / "mic" / f"{stem}_MIC.html"
    )

    circuit_path = (
        root / "outputs" / "intermediate"
        / "circuits" / f"{stem}_MIC.json"
    )

    for path in (tiff, html, circuit_path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    circuit_path.write_text(
        json.dumps(
            circuit,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    render_tiff(
        tiff,
        circuit,
        mol,
        show_all=show_all
    )

    render_html(
        html,
        circuit
    )

    with Image.open(tiff) as image:

        if image.size != (4800, 3600):
            raise ValueError(
                f"Unexpected dimensions: {image.size}"
            )

        if not np.allclose(
            image.info.get("dpi", (0, 0)),
            (600, 600)
        ):
            raise ValueError("Invalid TIFF DPI")

        if image.info.get("compression") != "tiff_lzw":
            raise ValueError("Invalid TIFF compression")

    report = dict(circuit["statistics"])

    report.update({
        "complex": stem,
        "status": "PASS",
        "display_mode": variant,
        "tiff": str(tiff),
        "html": str(html),
        "circuit": str(circuit_path),
        "tiff_size_bytes": tiff.stat().st_size,
        "html_size_bytes": html.stat().st_size,
        "displayed_contact_edges": (
            report["contact_edges"]
            if show_all
            else report["primary_contact_edges"]
        )
    })

    return report