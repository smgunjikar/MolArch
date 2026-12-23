
"""
MolArch MIC V2
Molecular Interaction Circuit

A record-preserving circuit representation of
geometric contacts, chemical interaction candidates,
and potential steric overlaps.

Circuit connections are associations, not electrical
currents, binding energies, or biological pathways.

Usage:
    python renderers/mic_v2.py --only 1AAP
    python renderers/mic_v2.py --only 1AAP --html-only
"""

from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
from html import escape

import argparse
import faulthandler
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

import plotly.graph_objects as go

from PIL import Image

from renderers.nma_v2 import (
    load_model,
    build_graph,
    validate_graph,
    require,
    write_json,
    sha256_file
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FIGURE_DIR = ROOT / "outputs/figures/mic_v2"
HTML_DIR = ROOT / "outputs/html/mic_v2"
CIRCUIT_DIR = ROOT / "outputs/intermediate/circuits"
REPORT_DIR = ROOT / "outputs/reports/mic_v2"

DPI = 600
FIGURE_SIZE = (10, 8)
IMAGE_SIZE = (6000, 4800)

COLORS = {
    "GeometricContact": "#9CA3AF",
    "VdWContact": "#7896B5",
    "Hydrophobic": "#D6A044",
    "HBAcceptor": "#168C70",
    "HBDonor": "#168C70",
    "PiStacking": "#8658B5",
    "FaceToFace": "#8658B5",
    "EdgeToFace": "#8658B5",
    "CationPi": "#9257A5",
    "PiCation": "#9257A5",
    "Anionic": "#D16B52",
    "Cationic": "#497FC5",
    "StericOverlap": "#D1495B",
    "Ligand": "#A98039",
    "Residue": "#52697D"
}

LAYER_ORDER = {
    "geometric": 0,
    "chemical": 1,
    "steric": 2
}

LAYER_LABELS = {
    "geometric": "Geometric proximity",
    "chemical": "Chemical candidates",
    "steric": "Steric review"
}


# ============================================================
# UTILITIES
# ============================================================

def load_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def color_for(kind):

    return COLORS.get(
        kind,
        "#8658B5"
    )


def module_label(layer, kind):

    if layer == "steric":
        return "Potential overlap"

    if layer == "geometric":
        return "Geometric contact"

    return kind


# ============================================================
# SOURCE VALIDATION
# ============================================================

def load_verified_source(prefix):

    model, digest = load_model(prefix)

    nma_report_path = (
        ROOT
        / "outputs/reports/nma_v2"
        / f"{prefix}_nma_v2_report.json"
    )

    report = load_json(nma_report_path)

    require(
        report["status"] in {
            "PASS_NETWORK_CANDIDATE",
            "PASS_HTML_CANDIDATE"
        },
        "NMA V2 validation not passed"
    )

    require(
        report["source_unified_sha256"] == digest,
        "NMA and unified model hash mismatch"
    )

    graph = build_graph(model)

    graph_summary = validate_graph(
        graph,
        model
    )

    require(
        graph_summary == report["full_network"],
        "Rebuilt network differs from NMA report"
    )

    return model, digest, graph, graph_summary


# ============================================================
# CIRCUIT CONSTRUCTION
# ============================================================

def build_circuit(graph, digest):

    records = []

    residues = {}

    modules = {}

    for a, b, edge_id, data in graph.edges(
        keys=True,
        data=True
    ):

        layer = data["layer"]

        if layer == "covalent":
            continue

        if graph.nodes[a]["node_type"] == "ligand_atom":

            ligand_id = a
            residue_node = b

        else:

            ligand_id = b
            residue_node = a

        ligand = graph.nodes[ligand_id]

        residue = graph.nodes[residue_node]

        require(
            ligand["node_type"] == "ligand_atom",
            "Invalid ligand endpoint"
        )

        require(
            residue["node_type"] == "protein_residue",
            "Invalid residue endpoint"
        )

        residue_id = residue["residue_id"]

        kind = data["interaction_type"]

        module_id = f"{layer}:{kind}"

        modules[module_id] = {
            "module_id": module_id,
            "layer": layer,
            "interaction_type": kind,
            "label": module_label(layer, kind),
            "color": color_for(kind)
        }

        residues[residue_id] = {
            "residue_id": residue_id,
            "label": residue["label"]
        }

        record = {
            "record_id": str(edge_id),
            "module_id": module_id,
            "layer": layer,
            "interaction_type": kind,
            "ligand_atom_id": ligand_id,
            "ligand_element": ligand["element"],
            "ligand_is_heavy": bool(
                ligand["is_heavy"]
            ),
            "protein_atom_id": data["protein_atom_id"],
            "protein_atom_name": data["protein_atom_name"],
            "protein_residue_id": residue_id,
            "protein_residue_label": residue["label"],
            "distance_A": float(data["distance_A"]),
            "overlap_review": bool(
                data.get("overlap_review", False)
            ),
            "heavy_heavy_pair": bool(
                data.get("heavy_heavy_pair", False)
            ),
            "generated_hydrogen_involved": bool(
                data.get(
                    "generated_hydrogen_involved",
                    False
                )
            ),
            "vdw_overlap_A": data.get(
                "vdw_overlap_A"
            ),
            "severity": data.get("severity"),
            "geometry": json.loads(
                data.get("geometry", "{}")
            )
        }

        records.append(record)

    records.sort(
        key=lambda r: (
            LAYER_ORDER[r["layer"]],
            r["interaction_type"],
            r["protein_residue_id"],
            r["record_id"]
        )
    )

    grouped = defaultdict(list)

    for record in records:

        key = (
            record["module_id"],
            record["protein_residue_id"]
        )

        grouped[key].append(record)

    connections = []

    for (module_id, residue_id), group in sorted(
        grouped.items()
    ):

        distances = [
            record["distance_A"]
            for record in group
        ]

        connections.append({
            "module_id": module_id,
            "residue_id": residue_id,
            "record_count": len(group),
            "record_ids": [
                record["record_id"]
                for record in group
            ],
            "minimum_distance_A": min(distances),
            "maximum_distance_A": max(distances),
            "overlap_review_count": sum(
                record["overlap_review"]
                for record in group
            ),
            "heavy_atom_overlap_count": sum(
                record["layer"] == "steric"
                and record["heavy_heavy_pair"]
                for record in group
            )
        })

    counts = Counter(
        record["module_id"]
        for record in records
    )

    for module_id, module in modules.items():

        module["record_count"] = counts[module_id]

    ordered_modules = sorted(
        modules.values(),
        key=lambda m: (
            LAYER_ORDER[m["layer"]],
            m["interaction_type"]
        )
    )

    ordered_residues = sorted(
        residues.values(),
        key=lambda r: r["residue_id"]
    )

    return {
        "schema_version": "2.0.0",
        "complex": graph.graph["complex"],
        "source_unified_sha256": digest,
        "publication_ready": False,
        "interpretation": (
            "Undirected molecular record associations; "
            "not physical or biological signal flow"
        ),
        "modules": ordered_modules,
        "residues": ordered_residues,
        "records": records,
        "connections": connections
    }


# ============================================================
# CIRCUIT VALIDATION
# ============================================================

def validate_circuit(circuit, graph, summary):

    records = circuit["records"]

    record_ids = [
        record["record_id"]
        for record in records
    ]

    expected_ids = {
        str(key)
        for _, _, key, data in graph.edges(
            keys=True,
            data=True
        )
        if data["layer"] != "covalent"
    }

    require(
        len(record_ids) == len(set(record_ids)),
        "Duplicate circuit record IDs"
    )

    require(
        set(record_ids) == expected_ids,
        "Circuit record identity mismatch"
    )

    layer_counts = Counter(
        record["layer"]
        for record in records
    )

    for layer in (
        "geometric",
        "chemical",
        "steric"
    ):

        require(
            layer_counts[layer]
            == summary["edge_layers"].get(layer, 0),
            f"{layer} record count mismatch"
        )

    chemical_counts = Counter(
        record["interaction_type"]
        for record in records
        if record["layer"] == "chemical"
    )

    require(
        dict(chemical_counts)
        == summary["chemical_counts"],
        "Chemical interaction type mismatch"
    )

    flattened_ids = [
        record_id
        for connection in circuit["connections"]
        for record_id in connection["record_ids"]
    ]

    require(
        Counter(flattened_ids) == Counter(record_ids),
        "Circuit aggregation lost or duplicated records"
    )

    require(
        sum(
            module["record_count"]
            for module in circuit["modules"]
        ) == len(records),
        "Module total mismatch"
    )

    require(
        len(circuit["residues"])
        == summary["protein_residue_nodes"],
        "Residue count mismatch"
    )

    for record in records:

        require(
            np.isfinite(record["distance_A"])
            and record["distance_A"] > 0,
            "Invalid molecular distance"
        )

    return {
        "total_records": len(records),
        "unique_record_ids": len(set(record_ids)),
        "module_count": len(circuit["modules"]),
        "residue_count": len(circuit["residues"]),
        "module_residue_connections": len(
            circuit["connections"]
        ),
        "layer_counts": dict(layer_counts),
        "chemical_counts": dict(chemical_counts),
        "heavy_atom_overlaps": sum(
            record["layer"] == "steric"
            and record["heavy_heavy_pair"]
            for record in records
        ),
        "chemical_overlap_review": sum(
            record["layer"] == "chemical"
            and record["overlap_review"]
            for record in records
        ),
        "record_identity_passed": True,
        "aggregation_passed": True
    }


# ============================================================
# RESIDUE INTERACTION MATRIX
# ============================================================

def build_matrix(circuit):

    residue_ids = [
        residue["residue_id"]
        for residue in circuit["residues"]
    ]

    module_ids = [
        module["module_id"]
        for module in circuit["modules"]
    ]

    matrix = pd.DataFrame(
        0,
        index=residue_ids,
        columns=module_ids,
        dtype=int
    )

    for connection in circuit["connections"]:

        matrix.loc[
            connection["residue_id"],
            connection["module_id"]
        ] = connection["record_count"]

    require(
        int(matrix.to_numpy().sum())
        == len(circuit["records"]),
        "Matrix record count mismatch"
    )

    matrix.index.name = "residue_id"

    return matrix


# ============================================================
# DETERMINISTIC CIRCUIT LAYOUT
# ============================================================

def layout_positions(circuit):

    modules = circuit["modules"]

    residues = circuit["residues"]

    module_y = np.linspace(
        0.86,
        0.14,
        len(modules)
    ) if len(modules) > 1 else [0.5]

    residue_y = np.linspace(
        0.90,
        0.10,
        len(residues)
    ) if len(residues) > 1 else [0.5]

    return {
        "ligand": (0.12, 0.50),
        "modules": {
            module["module_id"]: (
                0.48,
                float(y)
            )
            for module, y in zip(
                modules,
                module_y
            )
        },
        "residues": {
            residue["residue_id"]: (
                0.87,
                float(y)
            )
            for residue, y in zip(
                residues,
                residue_y
            )
        }
    }


def circuit_curve(start, end):

    x1, y1 = start
    x2, y2 = end

    middle = (x1 + x2) / 2

    t = np.linspace(0, 1, 60)

    x = (
        (1 - t) ** 3 * x1
        + 3 * (1 - t) ** 2 * t * middle
        + 3 * (1 - t) * t ** 2 * middle
        + t ** 3 * x2
    )

    y = (
        (1 - t) ** 3 * y1
        + 3 * (1 - t) ** 2 * t * y1
        + 3 * (1 - t) * t ** 2 * y2
        + t ** 3 * y2
    )

    return x, y


def line_width(count):

    return 1.0 + np.log1p(count)


# ============================================================
# EXPORT CIRCUIT DATA
# ============================================================

def export_data(circuit, matrix, stem):

    json_path = (
        CIRCUIT_DIR
        / f"{stem}_MIC_V2.json"
    )

    record_path = (
        CIRCUIT_DIR
        / f"{stem}_MIC_V2_records.csv"
    )

    connection_path = (
        CIRCUIT_DIR
        / f"{stem}_MIC_V2_connections.csv"
    )

    matrix_path = (
        CIRCUIT_DIR
        / f"{stem}_MIC_V2_matrix.csv"
    )

    module_path = (
        CIRCUIT_DIR
        / f"{stem}_MIC_V2_modules.csv"
    )

    write_json(json_path, circuit)

    records = pd.DataFrame(
        circuit["records"]
    )

    records["geometry"] = records[
        "geometry"
    ].map(json.dumps)

    records.to_csv(
        record_path,
        index=False
    )

    connections = pd.DataFrame(
        circuit["connections"]
    )

    connections["record_ids"] = connections[
        "record_ids"
    ].map(json.dumps)

    connections.to_csv(
        connection_path,
        index=False
    )

    pd.DataFrame(
        circuit["modules"]
    ).to_csv(
        module_path,
        index=False
    )

    matrix.to_csv(matrix_path)

    restored = load_json(json_path)

    require(
        restored == circuit,
        "Circuit JSON round-trip mismatch"
    )

    restored_records = pd.read_csv(
        record_path,
        dtype={"record_id": str}
    )

    require(
        Counter(restored_records["record_id"])
        == Counter(records["record_id"]),
        "CSV record identity mismatch"
    )

    restored_matrix = pd.read_csv(
        matrix_path,
        index_col=0
    )

    pd.testing.assert_frame_equal(
        matrix,
        restored_matrix,
        check_dtype=False
    )

    return {
        "circuit_json": str(json_path),
        "records_csv": str(record_path),
        "connections_csv": str(connection_path),
        "matrix_csv": str(matrix_path),
        "modules_csv": str(module_path)
    }


# ============================================================
# INTERACTIVE CIRCUIT
# ============================================================

def render_html(circuit, positions, path):

    fig = go.Figure()

    modules = {
        module["module_id"]: module
        for module in circuit["modules"]
    }

    residues = {
        residue["residue_id"]: residue
        for residue in circuit["residues"]
    }

    records = {
        record["record_id"]: record
        for record in circuit["records"]
    }

    seen = set()

    for module_id, module in modules.items():

        x, y = circuit_curve(
            positions["ligand"],
            positions["modules"][module_id]
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=module["label"],
                legendgroup=module_id,
                showlegend=True,
                line={
                    "color": module["color"],
                    "width": line_width(
                        module["record_count"]
                    )
                },
                text=[
                    f"{module['label']}<br>"
                    f"Records: {module['record_count']}"
                ] * len(x),
                hoverinfo="text"
            )
        )

        seen.add(module_id)

    for connection in circuit["connections"]:

        module_id = connection["module_id"]

        residue_id = connection["residue_id"]

        module = modules[module_id]

        x, y = circuit_curve(
            positions["modules"][module_id],
            positions["residues"][residue_id]
        )

        hover_lines = [
            f"{module['label']}",
            f"Residue: {residues[residue_id]['label']}",
            f"Records: {connection['record_count']}",
            "Minimum distance: "
            f"{connection['minimum_distance_A']:.3f} Å",
            "Overlap-review records: "
            f"{connection['overlap_review_count']}",
            "Heavy-atom overlaps: "
            f"{connection['heavy_atom_overlap_count']}",
            "",
            "Original molecular records:"
        ]

        for record_id in connection["record_ids"]:

            record = records[record_id]

            hover_lines.append(
                f"{record_id}: "
                f"{record['ligand_atom_id']} / "
                f"{record['protein_atom_id']} "
                f"({record['protein_atom_name']}) "
                f"{record['distance_A']:.3f} Å"
            )

        hover = "<br>".join(
            escape(line)
            for line in hover_lines
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=module["label"],
                legendgroup=module_id,
                showlegend=False,
                line={
                    "color": module["color"],
                    "width": line_width(
                        connection["record_count"]
                    ),
                    "dash": (
                        "dot"
                        if module["layer"] == "steric"
                        else "solid"
                    )
                },
                opacity=0.8,
                text=[hover] * len(x),
                hoverinfo="text"
            )
        )

    # Ligand node

    fig.add_trace(
        go.Scatter(
            x=[positions["ligand"][0]],
            y=[positions["ligand"][1]],
            mode="markers+text",
            marker={
                "size": 45,
                "color": COLORS["Ligand"],
                "symbol": "square",
                "line": {
                    "color": "white",
                    "width": 2
                }
            },
            text=["Ligand"],
            textposition="top center",
            hovertext=[
                escape(circuit["complex"])
            ],
            hoverinfo="text",
            showlegend=False
        )
    )

    # Interaction modules

    for module in circuit["modules"]:

        module_id = module["module_id"]

        x, y = positions["modules"][module_id]

        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker={
                    "size": 32,
                    "color": module["color"],
                    "symbol": "square",
                    "line": {
                        "color": "white",
                        "width": 2
                    }
                },
                text=[
                    f"{module['label']} "
                    f"({module['record_count']})"
                ],
                textposition="top center",
                legendgroup=module_id,
                showlegend=False,
                hovertext=[
                    f"Layer: {module['layer']}<br>"
                    f"Records: {module['record_count']}"
                ],
                hoverinfo="text"
            )
        )

    # Protein residue nodes

    for residue in circuit["residues"]:

        residue_id = residue["residue_id"]

        x, y = positions["residues"][residue_id]

        related = [
            record
            for record in circuit["records"]
            if record["protein_residue_id"] == residue_id
        ]

        counts = Counter(
            record["layer"]
            for record in related
        )

        heavy = sum(
            record["layer"] == "steric"
            and record["heavy_heavy_pair"]
            for record in related
        )

        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker={
                    "size": 30,
                    "color": COLORS["Residue"],
                    "symbol": "square",
                    "line": {
                        "color": (
                            COLORS["StericOverlap"]
                            if heavy
                            else "white"
                        ),
                        "width": 3
                    }
                },
                text=[residue["label"]],
                textposition="middle right",
                hovertext=[
                    f"{residue['label']}<br>"
                    f"Geometric: {counts['geometric']}<br>"
                    f"Chemical: {counts['chemical']}<br>"
                    f"Overlap: {counts['steric']}<br>"
                    f"Heavy-atom overlaps: {heavy}"
                ],
                hoverinfo="text",
                showlegend=False
            )
        )

    fig.update_layout(
        title={
            "text": (
                "MolArch MIC V2"
                "<br><sup>"
                + escape(circuit["complex"])
                + " | Candidate interaction circuit"
                "</sup>"
            )
        },
        template="plotly_white",
        height=max(
            700,
            len(residues) * 65,
            len(modules) * 85
        ),
        xaxis={
            "visible": False,
            "range": [0, 1.12]
        },
        yaxis={
            "visible": False,
            "range": [0, 1.04]
        },
        legend={
            "orientation": "h",
            "y": -0.04,
            "groupclick": "togglegroup"
        },
        margin={
            "l": 30,
            "r": 30,
            "t": 100,
            "b": 110
        },
        hovermode="closest",
        dragmode="pan",
        annotations=[
            {
                "x": 0.12,
                "y": 1.0,
                "text": "LIGAND",
                "showarrow": False
            },
            {
                "x": 0.48,
                "y": 1.0,
                "text": "INTERACTION MODULES",
                "showarrow": False
            },
            {
                "x": 0.87,
                "y": 1.0,
                "text": "PROTEIN RESIDUES",
                "showarrow": False
            }
        ]
    )

    fig.write_html(
        str(path),
        include_plotlyjs=True,
        full_html=True,
        config={
            "displaylogo": False,
            "scrollZoom": True
        }
    )

    require(
        path.stat().st_size > 0,
        "Empty circuit HTML"
    )


# ============================================================
# STATIC CIRCUIT
# ============================================================

def draw_box(
    ax,
    center,
    width,
    height,
    label,
    color,
    fontsize=8,
    edgecolor=None
):

    x, y = center

    patch = FancyBboxPatch(
        (
            x - width / 2,
            y - height / 2
        ),
        width,
        height,
        boxstyle="round,pad=0.008",
        facecolor=color,
        edgecolor=edgecolor or color,
        linewidth=1.5,
        zorder=5
    )

    ax.add_patch(patch)

    ax.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="white",
        fontweight="bold",
        zorder=6
    )


def render_static(
    circuit,
    positions,
    tiff_path,
    svg_path
):

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    fig.patch.set_facecolor("white")

    modules = {
        module["module_id"]: module
        for module in circuit["modules"]
    }

    module_height = min(
        0.09,
        0.55 / max(len(modules), 1)
    )

    residue_height = min(
        0.075,
        0.58 / max(len(circuit["residues"]), 1)
    )

    for module_id, module in modules.items():

        x, y = circuit_curve(
            positions["ligand"],
            positions["modules"][module_id]
        )

        ax.plot(
            x,
            y,
            color=module["color"],
            linewidth=line_width(
                module["record_count"]
            ),
            alpha=0.65,
            zorder=1
        )

    for connection in circuit["connections"]:

        module_id = connection["module_id"]

        residue_id = connection["residue_id"]

        module = modules[module_id]

        x, y = circuit_curve(
            positions["modules"][module_id],
            positions["residues"][residue_id]
        )

        ax.plot(
            x,
            y,
            color=module["color"],
            linewidth=line_width(
                connection["record_count"]
            ),
            linestyle=(
                ":"
                if module["layer"] == "steric"
                else "-"
            ),
            alpha=0.75,
            zorder=2
        )

    draw_box(
        ax,
        positions["ligand"],
        0.16,
        0.15,
        "Ligand",
        COLORS["Ligand"],
        fontsize=10
    )

    for module_id, module in modules.items():

        draw_box(
            ax,
            positions["modules"][module_id],
            0.23,
            module_height,
            f"{module['label']}\n"
            f"n = {module['record_count']}",
            module["color"],
            fontsize=8
        )

    for residue in circuit["residues"]:

        residue_id = residue["residue_id"]

        heavy = sum(
            record["layer"] == "steric"
            and record["heavy_heavy_pair"]
            and record["protein_residue_id"] == residue_id
            for record in circuit["records"]
        )

        label = residue["label"]

        if heavy:

            label += f"\nHeavy overlap: {heavy}"

        draw_box(
            ax,
            positions["residues"][residue_id],
            0.19,
            residue_height,
            label,
            COLORS["Residue"],
            fontsize=8,
            edgecolor=(
                COLORS["StericOverlap"]
                if heavy
                else COLORS["Residue"]
            )
        )

    for x, label in (
        (0.12, "LIGAND"),
        (0.48, "INTERACTION MODULES"),
        (0.87, "PROTEIN RESIDUES")
    ):

        ax.text(
            x,
            0.99,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#253746"
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["GeometricContact"],
            lw=2,
            label="Geometric proximity"
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["VdWContact"],
            lw=2,
            label="VdW candidate"
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["Hydrophobic"],
            lw=2,
            label="Hydrophobic candidate"
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["HBAcceptor"],
            lw=2,
            label="H-bond candidate"
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["StericOverlap"],
            lw=2,
            linestyle=":",
            label="Steric review"
        )
    ]

    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        fontsize=8,
        frameon=False
    )

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0.02, 1.04)

    ax.axis("off")

    fig.suptitle(
        "MolArch | Molecular Interaction Circuit V2",
        fontsize=15,
        fontweight="bold",
        color="#253746",
        y=0.96
    )

    fig.text(
        0.5,
        0.92,
        circuit["complex"],
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5,
        0.055,
        "Line width encodes record count, "
        "not interaction strength.",
        ha="center",
        fontsize=8
    )

    fig.text(
        0.5,
        0.025,
        "Candidate model - scientific QC pending",
        ha="center",
        fontsize=8,
        color="#A33D4B"
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=0.87,
        bottom=0.15
    )

    temporary_png = tiff_path.with_suffix(
        ".tmp.png"
    )

    temporary_tiff = tiff_path.with_suffix(
        ".tmp.tiff"
    )

    try:

        with plt.rc_context({
            "svg.fonttype": "none"
        }):

            fig.savefig(
                svg_path,
                format="svg",
                facecolor="white"
            )

        fig.savefig(
            temporary_png,
            dpi=DPI,
            facecolor="white"
        )

        with Image.open(
            temporary_png
        ) as image:

            image.convert("RGB").save(
                temporary_tiff,
                format="TIFF",
                dpi=(DPI, DPI),
                compression="tiff_lzw"
            )

        temporary_tiff.replace(tiff_path)

    finally:

        plt.close(fig)

        temporary_png.unlink(
            missing_ok=True
        )

        temporary_tiff.unlink(
            missing_ok=True
        )

    with Image.open(tiff_path) as image:

        image.load()

        require(
            image.size == IMAGE_SIZE,
            "Incorrect TIFF dimensions"
        )

        resolution = image.info.get("dpi")

        require(
            resolution is not None,
            "Missing TIFF DPI"
        )

        require(
            all(
                abs(float(v) - DPI) < 0.1
                for v in resolution
            ),
            "Incorrect TIFF DPI"
        )

        require(
            image.tag_v2.get(259) == 5,
            "TIFF compression is not LZW"
        )

        return {
            "width_px": image.width,
            "height_px": image.height,
            "dpi": [
                float(v)
                for v in resolution
            ],
            "compression": "LZW",
            "svg_generated": (
                svg_path.stat().st_size > 0
            )
        }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP"
    )

    parser.add_argument(
        "--html-only",
        action="store_true"
    )

    args = parser.parse_args()

    start = perf_counter()

    for directory in (
        FIGURE_DIR,
        HTML_DIR,
        CIRCUIT_DIR,
        REPORT_DIR
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    report_path = (
        REPORT_DIR
        / f"{args.only}_mic_v2_report.json"
    )

    write_json(
        report_path,
        {"status": "RUNNING"}
    )

    print("=" * 75)
    print("MOLARCH MIC V2")
    print("=" * 75)

    print(
        "[RUNNING] Source verification",
        flush=True
    )

    model, digest, graph, graph_summary = (
        load_verified_source(args.only)
    )

    stem = model["complex"]

    print("Complex:", stem)

    print(
        "[PASS] Unified and NMA source consistency"
    )

    print(
        "[RUNNING] Circuit construction",
        flush=True
    )

    circuit = build_circuit(
        graph,
        digest
    )

    summary = validate_circuit(
        circuit,
        graph,
        graph_summary
    )

    print(
        "[PASS] Circuit record identity"
    )

    print(
        "[PASS] Module and residue aggregation"
    )

    matrix = build_matrix(circuit)

    print(
        "[PASS] Residue interaction matrix"
    )

    positions = layout_positions(
        circuit
    )

    outputs = export_data(
        circuit,
        matrix,
        stem
    )

    print(
        "[PASS] JSON and CSV round-trip"
    )

    html_path = (
        HTML_DIR
        / f"{stem}_MIC_V2.html"
    )

    print(
        "[RUNNING] Interactive circuit",
        flush=True
    )

    render_html(
        circuit,
        positions,
        html_path
    )

    outputs["html"] = str(html_path)

    print(
        "[PASS] Interactive circuit"
    )

    tiff_qc = None

    if not args.html_only:

        tiff_path = (
            FIGURE_DIR
            / f"{stem}_MIC_V2.tiff"
        )

        svg_path = (
            FIGURE_DIR
            / f"{stem}_MIC_V2.svg"
        )

        print(
            "[RUNNING] 600 DPI TIFF and SVG",
            flush=True
        )

        tiff_qc = render_static(
            circuit,
            positions,
            tiff_path,
            svg_path
        )

        outputs["tiff"] = str(tiff_path)

        outputs["svg"] = str(svg_path)

        print(
            "[PASS] 600 DPI TIFF and SVG"
        )

    report = {
        "complex": stem,
        "status": (
            "PASS_HTML_CANDIDATE"
            if args.html_only
            else "PASS_CIRCUIT_CANDIDATE"
        ),
        "source_unified_sha256": digest,
        "publication_ready": False,
        "circuit_summary": summary,
        "matrix_shape": list(matrix.shape),
        "matrix_record_total": int(
            matrix.to_numpy().sum()
        ),
        "json_roundtrip_passed": True,
        "csv_record_identity_passed": True,
        "matrix_roundtrip_passed": True,
        "line_width_definition": (
            "1 + natural_log(1 + record_count)"
        ),
        "scientific_interpretation": (
            "Circuit associations do not represent "
            "binding energy, electrical current, "
            "causality, or biological signal flow."
        ),
        "tiff_qc": tiff_qc,
        "outputs": outputs,
        "output_sha256": {
            name: sha256_file(path)
            for name, path in outputs.items()
        },
        "runtime_seconds": round(
            perf_counter() - start,
            4
        )
    }

    write_json(
        report_path,
        report
    )

    print("\n" + "=" * 75)

    print("MIC V2 CIRCUIT SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print("\n[INTERACTION MODULES]")

    print(
        pd.DataFrame(
            circuit["modules"]
        )[
            [
                "layer",
                "interaction_type",
                "record_count"
            ]
        ].to_string(index=False)
    )

    print("\n[RESIDUE INTERACTION MATRIX]")

    print(matrix.to_string())

    print("\nReport:", report_path)

    return 0


if __name__ == "__main__":

    faulthandler.dump_traceback_later(
        180,
        repeat=False,
        exit=True
    )

    try:

        exit_code = main()

    finally:

        faulthandler.cancel_dump_traceback_later()

    raise SystemExit(exit_code)
